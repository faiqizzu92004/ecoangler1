# EcoAngler binary web model

The website uses the same 20 predictors and binary target as the notebook. The served classifier is Random Forest, selected because it scored better than XGBoost on the chronological 80/20 test block. The final forest is refit on all 643 rows of `final_dataset_api_aligned.csv`; its fixed serving cutoff is the full-data median of `catchPerVisitor` (4.31377551). The evaluation cutoff is computed only from the first 514 training rows (4.619959826), then applied unchanged to the 129 later test rows. The original `final_dataset.csv` remains unchanged.

## Features passed at prediction time

`date` and `catchPerVisitor` are not model inputs. The API assembles these predictors:

- Daily: `waterTemp`, `airTemp`, `windSpeed`, `pressure`, `weather_code_daily`, and `seaLevelRange_m`.
- Exact three-calendar-day lag: `waterTemp_lag3d`, `airTemp_lag3d`, `windSpeed_lag3d`, `pressure_lag3d`, `weather_code_daily_lag3d`, and `seaLevelRange_lag3d_m`.
- Mean across the three preceding calendar days: `waterTemp_prev3d_mean`, `airTemp_prev3d_mean`, `windSpeed_prev3d_mean`, `pressure_prev3d_mean`, and `seaLevelRange_prev3d_mean_m`.
- Calendar: `month`, `season_sin`, and `season_cos`, where seasonal angle is `2π × (day_of_year − 1) / 365.25`.

Daily air temperature, wind speed and pressure are means of 24 hourly Open-Meteo Historical Forecast values in °C, km/h and hPa. The daily weather code is the archived WMO code. Water temperature is the Marine API sea-surface temperature averaged over available samples that day. `seaLevelRange_m` is the daily maximum minus minimum of 24 hourly `sea_level_height_msl` values. Lags and previous-day means are recalculated from these API-aligned daily values. The marine archive omits sea-surface temperature on 10 early dates and complete sea-level ranges on 9. On those gaps, the original values were retained because they matched the API-derived values within 0.01 on 631/633 and 632/634 overlapping dates, respectively; lag and rolling means were then rebuilt from the resulting daily series.

The pipeline mirrors the notebook: numeric median imputation with missing indicators and most-frequent imputation plus one-hot encoding for both weather-code columns. Unknown weather codes are ignored by the encoder, as in the notebook.

## Evaluation on the supplied data

The chronological split is 514 training rows from 2025-02-01 through 2026-07-09 and 129 test rows from 2026-07-10 through 2026-11-26. The split-training median is 4.619959826. The held-out class counts are 84 Poor Day and 45 Good Day; the majority-class baseline accuracy is 65.12%.

| Model | Accuracy | Balanced accuracy | Macro F1 |
|---|---:|---:|---:|
| Random Forest (served) | 68.99% | 64.84% | 0.651 |
| XGBoost (comparison) | 65.12% | 60.32% | 0.605 |

These are notebook-style retrospective metrics. The final forest is refit using all rows after evaluation, so those metrics are not a new evaluation of the all-data model. The later time block has also been examined in prior work and should not be described as a previously untouched test set. Live forecast predictions have not been prospectively evaluated.

## Retrain and export

Install Python with `numpy`, `pandas`, `scikit-learn`, and `xgboost`, then run from the repository root:

```powershell
python training/train_binary_model.py --csv "C:\path\to\final_dataset.csv"
npm run build
```

First align the source CSV with `python training/align_dataset_to_api.py --csv "C:\path\to\final_dataset.csv"`. Then train from the generated `final_dataset_api_aligned.csv`. The aligner writes `training/api_alignment_metadata.json`; the trainer updates `worker/website_model.json`, `training/model_card.json`, and `training/binary_model_evaluation.json`. `npm run build` writes `worker/index.js`.

## Limitations and provenance

- Training targets and records are from the Honmoku fishing pier in Yokohama, Japan. Transfer to Malaysia or other piers is unvalidated.
- “Good Day” means `catchPerVisitor` is strictly greater than the median cutoff; “Poor Day” means it is at or below the cutoff. These are relative labels, not catch guarantees.
- The training dataset's water-temperature provenance may differ from the API's gridded sea-surface temperature. The two should be treated as proxies, not guaranteed identical measurements.
- Open-Meteo's marine `sea_level_height_msl` includes tides and other sea-level effects. Its documentation says coastal accuracy is limited and it is not suitable for navigation. Its daily range may not be measured identically to the original CSV's field.
- The training records use archived forecasts from the same Open-Meteo Forecast API family as serving; the website uses current future forecasts. Accuracy on live future forecast vintages has not been prospectively established.
- Missing required daily or lag source data stops prediction with an explanation. The API will not synthesize those predictors.
- Displayed class scores are not calibrated probabilities.

Sources: [Open-Meteo Weather Forecast API](https://open-meteo.com/en/docs); [Open-Meteo Marine Weather API](https://open-meteo.com/en/docs/marine-weather-api).
