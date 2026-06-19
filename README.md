# Wildfire Risk Dataset — MLOps Data Phase

This repository implements the **data phase** of the MLOps lifecycle for a wildfire-risk
prediction dataset (assigned Parquet shards `part-016.parquet` – `part-019.parquet`).
It covers ingestion, schema validation, data quality checks, preprocessing/feature
engineering, versioning, and reporting — all driven by a single reproducible script.

## Dataset

- **Source**: 4 Parquet shards, ~46.7K rows each (~187K rows combined), 280 raw columns.
- **Content**: daily fire/no-fire observations with associated weather station data —
  lagged daily weather (1–15 days), weekly/monthly/quarterly/yearly rolling means,
  NDVI, soil moisture, distance to sea/station coordinates, and calendar flags.
- **Label**: `is_fire` (binary, ~50/50 balanced: 93,533 fire vs 93,373 non-fire).
- **Split**: `ml_split` ∈ {`train`, `validation`, `test`} (152,070 / 20,364 / 14,472 rows).

## Repository structure

```
.
├── src/
│   └── pipeline.py              # End-to-end data phase pipeline (single entry point)
├── data/
│   ├── raw/                     # Original input shards (DVC-tracked)
│   └── processed/                # Cleaned, feature-engineered output (DVC-tracked)
├── reports/
│   ├── data_phase_report.md      # Human-readable summary of findings & decisions
│   └── data_manifest.json        # Machine-readable version: checksums, row/label counts
├── .dvc/                          # DVC metadata (data versioning)
└── README.md
```

## What the pipeline does (`src/pipeline.py`)

1. **Ingestion** — loads all 4 shards and concatenates into one working dataset.
2. **Schema check** — verifies required columns (`row_id`, `acq_date`, `latitude`,
   `longitude`, `is_fire`, `ml_split`) exist with expected types.
3. **Validation** — checks for missing values, duplicate rows/IDs, invalid/unparseable
   dates, invalid label values, out-of-range coordinates, and statistical outliers.
   Also profiles the prevalence of NOAA-style **sentinel "no observation" codes**
   (`9999.9`, `999.9`, `99.99`) hiding in the weather columns — these were the main
   data quality issue found (e.g. `wind_gust` sentinel in ~87% of rows).
4. **Preprocessing & feature engineering**:
   - Parses `acq_date` to a true datetime and adds a `dd/mm/yyyy` display column.
   - Replaces sentinel codes with `NaN`, adds one `missing_<variable>` indicator flag
     per weather variable, then median-imputes (fit on the **train split only**, to
     avoid leakage into validation/test).
   - Adds calendar features: `month`, `year`, `season`.
5. **Save** — writes the cleaned dataset to `data/processed/wildfire_features_clean.parquet`.
6. **Versioning** — writes `reports/data_manifest.json` with SHA-256 checksums for every
   input and output file, row counts, and label/split distributions. Raw and processed
   files are also tracked with **DVC** (`*.dvc` pointer files committed to git).
7. **Reporting** — writes `reports/data_phase_report.md`, a short human-readable summary
   of all the above plus a proposal for feature-store candidates (e.g. Feast).

## How to run

```bash
pip install pandas pyarrow dvc
python src/pipeline.py
```

This regenerates `data/processed/wildfire_features_clean.parquet`,
`reports/data_manifest.json`, and `reports/data_phase_report.md`.

## Data versioning with DVC

Raw inputs and the processed output are tracked via DVC pointer files
(`data/raw/*.parquet.dvc`, `data/processed/*.parquet.dvc`). To restore the actual
data locally after cloning:

```bash
dvc pull   # if a DVC remote is configured
# or, if working from the original cache/zip:
dvc checkout
```

No DVC remote (e.g. S3, GDrive) is configured yet — for team collaboration, add one with:

```bash
dvc remote add -d storage <remote-url>
dvc push
```

## Key findings (see `reports/data_phase_report.md` for full detail)

- No nulls, no duplicate rows/IDs, no invalid dates or labels in the raw data.
- Labels and splits are well distributed (no major class imbalance).
- Main data quality issue: NOAA sentinel "no observation" codes embedded in
  weather features, addressed via NaN conversion + missingness flags + train-only
  median imputation.

## Optional next step: feature store

`reports/data_phase_report.md` includes a short proposal on which feature groups
(climatological context features, rolling/lag weather features, missingness flags)
would be good candidates for a feature store such as **Feast**, keyed on `row_id`
or `(latitude, longitude, acq_date)`.
