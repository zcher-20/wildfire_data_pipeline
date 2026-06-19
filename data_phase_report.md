# Wildfire Dataset — Data Phase Report
_Generated: 2026-06-19T02:47:58.754166+00:00_

## 1. Ingestion
- Input files: 4
- Combined raw rows: see manifest

## 2. Schema
- Columns: 281
- Required columns present: row_id, acq_date, latitude, longitude, is_fire, ml_split ✅
- Key dtypes: row_id=int64, acq_date=datetime64[ns], latitude=float32, longitude=float32, is_holiday=int8, day_of_week=int8, is_fire=int8, ml_split=string

## 3. Validation findings (on raw data)
- Null cells: 0
- Duplicate row_ids: 0
- Fully duplicate rows: 0
- Unparseable dates: 0
- Future dates: 0
- Invalid is_fire values: 0
- Invalid ml_split values: 0
- Lat out of [-90,90]: 0
- Lon out of [-180,180]: 0
- is_fire counts: {1: 93533, 0: 93373}
- ml_split counts: {'train': 152070, 'validation': 20364, 'test': 14472}

### Sentinel ('no observation') value prevalence
| Variable | Sentinel code | Columns affected | Sentinel cells | % of cells |
|---|---|---|---|---|
| average_temperature | 9999.9 | 25 | 0 | 0.0% |
| maximum_temperature | 9999.9 | 25 | 61 | 0.0% |
| minimum_temperature | 9999.9 | 25 | 1,309 | 0.03% |
| dew_point | 9999.9 | 25 | 23,068 | 0.49% |
| wind_speed | 999.9 | 15 | 1,085 | 0.04% |
| maximum_sustained_wind_speed | 999.9 | 15 | 15,259 | 0.54% |
| wind_gust | 999.9 | 25 | 3,282,601 | 70.25% |
| snow_depth | 999.9 | 25 | 4,668,826 | 99.92% |
| precipitation | 99.99 | 25 | 28,492 | 0.61% |

### Z-score outliers (|z|>4) on key columns (sentinels excluded)
- average_temperature_lag_1: 5
- precipitation_lag_1: 1746
- NDVI: 0
- SoilMoisture: 150

## 4. Preprocessing & feature engineering
- Parsed `acq_date` to true datetime; added `acq_date_str_ddmmyyyy` display column in dd/mm/yyyy format.
- Replaced NOAA sentinel codes (999.9 / 9999.9 / 99.99) with NaN, added one `missing_<variable>` indicator flag per base weather variable, then median-imputed (median fit on the train split only to avoid leakage).
- Added calendar features: `month`, `year`, `season`.
- Final cleaned dataset shape: 186,906 rows × 293 columns.

## 5. Versioning
- See `reports/data_manifest.json` for input file checksums, row/label counts, and output file checksum.

## 6. Optional: Feature store candidates (e.g. Feast)
- **Entity**: `row_id` (or `(latitude, longitude, acq_date)` composite for a true online-serving key).
- **Slow-changing context features** (good fit for an offline/online feature store, reusable across models): `NDVI`, `SoilMoisture`, `sea_distance`, `station_lat`, `station_lon`, monthly/quarterly/yearly climatological means (e.g. `average_temperature_yearly_mean`).
- **Rolling/lag weather features** (`*_lag_1..15`, `*_weekly_mean`) are naturally time-series features — a strong fit for Feast's point-in-time join capability to prevent label leakage during training.
- **Calendar features** (`month`, `season`, `is_holiday`, `is_weekend`) are cheap to recompute and could either live in the store or be derived on the fly at serving time.
- **Missingness indicators** (`missing_<var>`) should travel together with their parent feature group so imputation logic stays consistent between training and serving.