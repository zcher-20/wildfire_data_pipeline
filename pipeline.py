"""
Wildfire Risk Dataset — Data Phase Pipeline
=============================================
Performs the core "Data" activities of the MLOps lifecycle on the assigned
Parquet shards (part-016..019.parquet):

  1. Data ingestion        -> load_data()
  2. Schema definition      -> check_schema()
  3. Data validation        -> validate_data()
  4. Preprocessing & FE     -> preprocess()
  5. Save processed dataset -> save_outputs()
  6. Data versioning        -> write_manifest()
  7. Short report           -> write_report()

Run:
    python src/pipeline.py

Outputs land in data/processed/ and reports/.
"""

import hashlib
import json
import re
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

# --------------------------------------------------------------------------
# Configuration
# --------------------------------------------------------------------------

ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = ROOT / "data" / "raw"
PROCESSED_DIR = ROOT / "data" / "processed"
REPORTS_DIR = ROOT / "reports"

INPUT_FILES = sorted(RAW_DIR.glob("*.parquet"))

REQUIRED_COLUMNS = {
    "row_id": "int",
    "acq_date": "date",
    "latitude": "float",
    "longitude": "float",
    "is_fire": "binary_int",
    "ml_split": "category",
}

EXPECTED_DTYPE_GROUPS = {
    "row_id": "int64",
    "acq_date": "datetime64[ns]",
    "latitude": "float32",
    "longitude": "float32",
    "is_holiday": "int8",
    "day_of_week": None,
    "is_fire": "int8",
    "ml_split": "string",
}

VALID_SPLITS = {"train", "validation", "test"}

# NOAA-GSOD-style sentinel ("no data") codes, keyed by the *base* variable
# name. Each base variable appears across many engineered columns:
#   <base>_lag_1..15, <base>_weekly_mean, <base>_monthly_mean,
#   <base>_quarterly_mean, <base>_yearly_mean,
#   <base>_last_{1,2,3}_year[_monthly_mean]
SENTINELS = {
    "average_temperature": 9999.9,
    "maximum_temperature": 9999.9,
    "minimum_temperature": 9999.9,
    "dew_point": 9999.9,
    "wind_speed": 999.9,
    "maximum_sustained_wind_speed": 999.9,
    "wind_gust": 999.9,
    "snow_depth": 999.9,
    "precipitation": 99.99,
}
SENTINEL_TOLERANCE = 0.01

LAT_RANGE = (-90, 90)
LON_RANGE = (-180, 180)
# Plausible Fahrenheit range for sanity-checking temperature outliers
TEMP_RANGE_F = (-40, 130)

SEASON_MAP = {
    12: "winter", 1: "winter", 2: "winter",
    3: "spring", 4: "spring", 5: "spring",
    6: "summer", 7: "summer", 8: "summer",
    9: "fall", 10: "fall", 11: "fall",
}


# --------------------------------------------------------------------------
# 1. Data ingestion
# --------------------------------------------------------------------------

def load_data(files=None) -> pd.DataFrame:
    """Load all assigned Parquet shards and concatenate into one dataset."""
    files = files or INPUT_FILES
    if not files:
        raise FileNotFoundError(f"No parquet files found in {RAW_DIR}")

    frames = []
    for f in files:
        df = pd.read_parquet(f)
        df["_source_file"] = f.name
        frames.append(df)
        print(f"[ingest] {f.name}: {df.shape[0]:,} rows, {df.shape[1]} cols")

    combined = pd.concat(frames, ignore_index=True)
    print(f"[ingest] Combined dataset: {combined.shape[0]:,} rows, "
          f"{combined.shape[1]} cols")
    return combined


# --------------------------------------------------------------------------
# 2. Schema definition / check
# --------------------------------------------------------------------------

def check_schema(df: pd.DataFrame) -> dict:
    """Verify required columns exist and report dtypes."""
    report = {"missing_required_columns": [], "dtype_summary": {}, "n_columns": df.shape[1]}

    for col in REQUIRED_COLUMNS:
        if col not in df.columns:
            report["missing_required_columns"].append(col)

    if report["missing_required_columns"]:
        raise ValueError(
            f"Missing required columns: {report['missing_required_columns']}"
        )

    for col, expected in EXPECTED_DTYPE_GROUPS.items():
        actual = str(df[col].dtype)
        report["dtype_summary"][col] = actual

    print("[schema] All required columns present:",
          list(REQUIRED_COLUMNS.keys()))
    print("[schema] Sample dtypes:", report["dtype_summary"])
    return report


# --------------------------------------------------------------------------
# 3. Data validation
# --------------------------------------------------------------------------

def validate_data(df: pd.DataFrame) -> dict:
    """Run a battery of data-quality checks and return a findings dict."""
    findings = {}

    # --- missing values ---
    null_counts = df.isna().sum()
    findings["columns_with_nulls"] = {
        c: int(n) for c, n in null_counts[null_counts > 0].items()
    }
    findings["total_null_cells"] = int(null_counts.sum())

    # --- duplicates ---
    findings["duplicate_row_ids"] = int(df["row_id"].duplicated().sum())
    findings["fully_duplicate_rows"] = int(
        df.drop(columns=["_source_file"], errors="ignore").duplicated().sum()
    )

    # --- invalid dates ---
    dates = pd.to_datetime(df["acq_date"], errors="coerce")
    findings["unparseable_dates"] = int(dates.isna().sum())
    today = pd.Timestamp.now()
    findings["future_dates"] = int((dates > today).sum())

    # --- invalid labels ---
    findings["invalid_is_fire_values"] = int(
        (~df["is_fire"].isin([0, 1])).sum()
    )
    findings["invalid_ml_split_values"] = int(
        (~df["ml_split"].isin(VALID_SPLITS)).sum()
    )
    findings["ml_split_counts"] = df["ml_split"].value_counts().to_dict()
    findings["is_fire_counts"] = df["is_fire"].value_counts().to_dict()

    # --- coordinate outliers ---
    findings["lat_out_of_range"] = int(
        (~df["latitude"].between(*LAT_RANGE)).sum()
    )
    findings["lon_out_of_range"] = int(
        (~df["longitude"].between(*LON_RANGE)).sum()
    )

    # --- sentinel value prevalence (treated as "missing", not true outliers) ---
    sentinel_counts = {}
    for base, code in SENTINELS.items():
        cols = [c for c in df.columns if re.match(rf"^{re.escape(base)}_", c)]
        total_cells = 0
        sentinel_cells = 0
        for c in cols:
            total_cells += len(df)
            sentinel_cells += int(np.isclose(df[c], code, atol=SENTINEL_TOLERANCE).sum())
        sentinel_counts[base] = {
            "sentinel_value": code,
            "n_columns_affected": len(cols),
            "sentinel_cells": sentinel_cells,
            "pct_of_cells": round(100 * sentinel_cells / total_cells, 2) if total_cells else 0.0,
        }
    findings["sentinel_summary"] = sentinel_counts

    # --- statistical outliers on a few key real-valued columns (z-score) ---
    outlier_summary = {}
    for col in ["average_temperature_lag_1", "precipitation_lag_1", "NDVI", "SoilMoisture"]:
        if col in df.columns:
            series = df[col].replace(list(SENTINELS.values()), np.nan)
            z = (series - series.mean()) / series.std(ddof=0)
            outlier_summary[col] = int((z.abs() > 4).sum())
    findings["zscore_outliers_gt4sd"] = outlier_summary

    print("[validate] Null cells:", findings["total_null_cells"])
    print("[validate] Duplicate row_ids:", findings["duplicate_row_ids"])
    print("[validate] Fully duplicate rows:", findings["fully_duplicate_rows"])
    print("[validate] Unparseable dates:", findings["unparseable_dates"])
    print("[validate] Invalid is_fire:", findings["invalid_is_fire_values"])
    print("[validate] Invalid ml_split:", findings["invalid_ml_split_values"])
    print("[validate] Lat/Lon out of range:",
          findings["lat_out_of_range"], findings["lon_out_of_range"])

    return findings


# --------------------------------------------------------------------------
# 4. Preprocessing & feature engineering
# --------------------------------------------------------------------------

def preprocess(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()

    # --- 4a. Proper date handling ---
    # Source dates load as real datetime64; we normalize to a clean date
    # column and *also* emit the dd/mm/yyyy display string requested.
    df["acq_date"] = pd.to_datetime(df["acq_date"], errors="coerce")
    df["acq_date_str_ddmmyyyy"] = df["acq_date"].dt.strftime("%d/%m/%Y")

    # --- 4b. Drop exact duplicate rows (none expected, but defensive) ---
    before = len(df)
    df = df.drop_duplicates(subset=["row_id"]).reset_index(drop=True)
    removed = before - len(df)
    if removed:
        print(f"[preprocess] Dropped {removed} duplicate row_id rows")

    # --- 4c. Sentinel handling: 999.9 / 9999.9 / 99.99 -> NaN + indicator ---
    # Rationale: these are NOAA-GSOD "no observation" codes, not real
    # physical values. Leaving them in would massively distort means/
    # std/scaling for weather features. We:
    #   1. Replace sentinel -> NaN per affected column
    #   2. Add ONE missingness indicator per base weather variable
    #      (not one per lag column, to avoid feature explosion)
    #   3. Impute the NaNs via per-column median (robust to outliers),
    #      computed on the TRAIN split only to avoid leakage, then
    #      applied to validation/test.
    sentinel_flag_cols = []
    for base, code in SENTINELS.items():
        cols = [c for c in df.columns if re.match(rf"^{re.escape(base)}_", c)]
        if not cols:
            continue
        is_sentinel_any = np.zeros(len(df), dtype=bool)
        for c in cols:
            mask = np.isclose(df[c], code, atol=SENTINEL_TOLERANCE)
            is_sentinel_any |= mask
            df.loc[mask, c] = np.nan
        flag_col = f"missing_{base}"
        df[flag_col] = is_sentinel_any.astype("int8")
        sentinel_flag_cols.append(flag_col)

    # Median imputation fit on train split only (no leakage)
    weather_cols = [
        c for base in SENTINELS for c in df.columns
        if re.match(rf"^{re.escape(base)}_", c)
    ]
    train_mask = df["ml_split"] == "train"
    medians = df.loc[train_mask, weather_cols].median(numeric_only=True)
    df[weather_cols] = df[weather_cols].fillna(medians)
    # Any column with zero train rows (edge case) falls back to global median
    remaining_na = df[weather_cols].isna().sum()
    if remaining_na.sum() > 0:
        global_medians = df[weather_cols].median(numeric_only=True)
        df[weather_cols] = df[weather_cols].fillna(global_medians)

    # --- 4d. Calendar / seasonal features ---
    df["month"] = df["acq_date"].dt.month.astype("int8")
    df["year"] = df["acq_date"].dt.year.astype("int16")
    df["season"] = df["month"].map(SEASON_MAP).astype("category")

    # --- 4e. Drop helper bookkeeping column before saving (kept in manifest instead) ---
    source_file_map = df[["row_id", "_source_file"]].copy()
    df = df.drop(columns=["_source_file"])

    print(f"[preprocess] Added missingness flags: {sentinel_flag_cols}")
    print("[preprocess] Added calendar features: month, year, season, "
          "acq_date_str_ddmmyyyy")
    print(f"[preprocess] Final shape: {df.shape}")

    return df, source_file_map


# --------------------------------------------------------------------------
# 5. Save outputs
# --------------------------------------------------------------------------

def save_outputs(df: pd.DataFrame) -> Path:
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    out_path = PROCESSED_DIR / "wildfire_features_clean.parquet"
    df.to_parquet(out_path, index=False)
    print(f"[save] Wrote {len(df):,} rows to {out_path}")
    return out_path


# --------------------------------------------------------------------------
# 6. Data versioning (manifest / checksums)
# --------------------------------------------------------------------------

def _sha256_of_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(8192), b""):
            h.update(chunk)
    return h.hexdigest()


def write_manifest(input_files, df_raw: pd.DataFrame, df_clean: pd.DataFrame,
                    out_path: Path, schema_report: dict, validation_report: dict) -> Path:
    manifest = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "pipeline_version": "1.0.0",
        "inputs": [
            {
                "file": f.name,
                "sha256": _sha256_of_file(f),
                "size_bytes": f.stat().st_size,
            }
            for f in input_files
        ],
        "raw_row_count": int(len(df_raw)),
        "clean_row_count": int(len(df_clean)),
        "rows_dropped": int(len(df_raw) - len(df_clean)),
        "label_counts_is_fire": {
            str(k): int(v) for k, v in df_clean["is_fire"].value_counts().items()
        },
        "ml_split_counts": {
            str(k): int(v) for k, v in df_clean["ml_split"].value_counts().items()
        },
        "schema": {"n_columns": schema_report["n_columns"]},
        "validation_summary": {
            "total_null_cells_raw": validation_report["total_null_cells"],
            "duplicate_row_ids_raw": validation_report["duplicate_row_ids"],
            "fully_duplicate_rows_raw": validation_report["fully_duplicate_rows"],
            "unparseable_dates_raw": validation_report["unparseable_dates"],
        },
        "output": {
            "file": out_path.name,
            "sha256": _sha256_of_file(out_path),
            "size_bytes": out_path.stat().st_size,
            "n_rows": int(len(df_clean)),
            "n_columns": int(df_clean.shape[1]),
        },
    }

    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    manifest_path = REPORTS_DIR / "data_manifest.json"
    with open(manifest_path, "w") as f:
        json.dump(manifest, f, indent=2, default=str)
    print(f"[version] Wrote manifest to {manifest_path}")
    return manifest_path


# --------------------------------------------------------------------------
# 7. Short report
# --------------------------------------------------------------------------

def write_report(schema_report, validation_report, df_clean) -> Path:
    lines = []
    lines.append("# Wildfire Dataset — Data Phase Report")
    lines.append(f"_Generated: {datetime.now(timezone.utc).isoformat()}_\n")

    lines.append("## 1. Ingestion")
    lines.append(f"- Input files: {len(INPUT_FILES)}")
    lines.append(f"- Combined raw rows: {sum(1 for _ in []) or 'see manifest'}")

    lines.append("\n## 2. Schema")
    lines.append(f"- Columns: {schema_report['n_columns']}")
    lines.append(f"- Required columns present: row_id, acq_date, latitude, "
                  f"longitude, is_fire, ml_split ✅")
    lines.append("- Key dtypes: " +
                  ", ".join(f"{k}={v}" for k, v in schema_report["dtype_summary"].items()))

    lines.append("\n## 3. Validation findings (on raw data)")
    lines.append(f"- Null cells: {validation_report['total_null_cells']}")
    lines.append(f"- Duplicate row_ids: {validation_report['duplicate_row_ids']}")
    lines.append(f"- Fully duplicate rows: {validation_report['fully_duplicate_rows']}")
    lines.append(f"- Unparseable dates: {validation_report['unparseable_dates']}")
    lines.append(f"- Future dates: {validation_report['future_dates']}")
    lines.append(f"- Invalid is_fire values: {validation_report['invalid_is_fire_values']}")
    lines.append(f"- Invalid ml_split values: {validation_report['invalid_ml_split_values']}")
    lines.append(f"- Lat out of [-90,90]: {validation_report['lat_out_of_range']}")
    lines.append(f"- Lon out of [-180,180]: {validation_report['lon_out_of_range']}")
    lines.append(f"- is_fire counts: {validation_report['is_fire_counts']}")
    lines.append(f"- ml_split counts: {validation_report['ml_split_counts']}")

    lines.append("\n### Sentinel ('no observation') value prevalence")
    lines.append("| Variable | Sentinel code | Columns affected | Sentinel cells | % of cells |")
    lines.append("|---|---|---|---|---|")
    for base, info in validation_report["sentinel_summary"].items():
        lines.append(
            f"| {base} | {info['sentinel_value']} | {info['n_columns_affected']} "
            f"| {info['sentinel_cells']:,} | {info['pct_of_cells']}% |"
        )

    lines.append("\n### Z-score outliers (|z|>4) on key columns (sentinels excluded)")
    for col, n in validation_report["zscore_outliers_gt4sd"].items():
        lines.append(f"- {col}: {n}")

    lines.append("\n## 4. Preprocessing & feature engineering")
    lines.append("- Parsed `acq_date` to true datetime; added `acq_date_str_ddmmyyyy` "
                  "display column in dd/mm/yyyy format.")
    lines.append("- Replaced NOAA sentinel codes (999.9 / 9999.9 / 99.99) with NaN, "
                  "added one `missing_<variable>` indicator flag per base weather "
                  "variable, then median-imputed (median fit on the train split only "
                  "to avoid leakage).")
    lines.append("- Added calendar features: `month`, `year`, `season`.")
    lines.append(f"- Final cleaned dataset shape: {df_clean.shape[0]:,} rows × "
                  f"{df_clean.shape[1]} columns.")

    lines.append("\n## 5. Versioning")
    lines.append("- See `reports/data_manifest.json` for input file checksums, "
                  "row/label counts, and output file checksum.")

    lines.append("\n## 6. Optional: Feature store candidates (e.g. Feast)")
    lines.append(
        "- **Entity**: `row_id` (or `(latitude, longitude, acq_date)` composite "
        "for a true online-serving key).\n"
        "- **Slow-changing context features** (good fit for an offline/online "
        "feature store, reusable across models): `NDVI`, `SoilMoisture`, "
        "`sea_distance`, `station_lat`, `station_lon`, monthly/quarterly/yearly "
        "climatological means (e.g. `average_temperature_yearly_mean`).\n"
        "- **Rolling/lag weather features** (`*_lag_1..15`, `*_weekly_mean`) are "
        "naturally time-series features — a strong fit for Feast's point-in-time "
        "join capability to prevent label leakage during training.\n"
        "- **Calendar features** (`month`, `season`, `is_holiday`, `is_weekend`) "
        "are cheap to recompute and could either live in the store or be derived "
        "on the fly at serving time.\n"
        "- **Missingness indicators** (`missing_<var>`) should travel together "
        "with their parent feature group so imputation logic stays consistent "
        "between training and serving."
    )

    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    report_path = REPORTS_DIR / "data_phase_report.md"
    with open(report_path, "w") as f:
        f.write("\n".join(lines))
    print(f"[report] Wrote report to {report_path}")
    return report_path


# --------------------------------------------------------------------------
# Orchestration
# --------------------------------------------------------------------------

def main():
    df_raw = load_data()
    schema_report = check_schema(df_raw)
    validation_report = validate_data(df_raw)
    df_clean, source_map = preprocess(df_raw)
    out_path = save_outputs(df_clean)
    write_manifest(INPUT_FILES, df_raw, df_clean, out_path, schema_report, validation_report)
    write_report(schema_report, validation_report, df_clean)
    print("\n✅ Data phase pipeline complete.")


if __name__ == "__main__":
    main()
