# Indoor hydroponic IoT testbed (Kanazawa, Japan)

Telemetry of the indoor testbed of the article and the live forecasts that
HASHIRA-CF and the baseline estimators issued on its Raspberry Pi 4 gateway.
Collected by the authors; released under CC BY 4.0. Please cite the article
when reusing these data.

## Testbed

An indoor space of 3 m × 1 m in Kanazawa, Ishikawa Prefecture, with one
window along the 3 m wall. A single ESP32 sensor node on the growing rack
beside the window read:

| Sensor | Interface | Variables |
|---|---|---|
| DFRobot SEN0186 weather station | UART | temperature, relative humidity, barometric pressure |
| LTR390 | I²C | UV (uncalibrated raw counts, not a UV index) |
| DFRobot air-quality sensor | I²C | PM1.0, PM2.5, PM10 |

The node published one reading per cycle over MQTT to ThingsBoard on the
Raspberry Pi: about every 5 s until 19 August 2026, every 15 min from then
until September, and once per minute in December. The July–September data
were recorded during commissioning, before planting. From 3 December 2026 the
testbed was operated as a hydroponic system (three containers with six
planting sites each; sown 3 December, nutrient solution added 4 December).

All timestamps are local time (JST, UTC+9).

## Files

### `july_september/`
| File | Content |
|---|---|
| `20260902_telemetry_training.csv` | Raw readings 17 Jul – 2 Sep 2026: training data of the September commissioning model |
| `20260913_telemetry_with_all_predictions.csv` | Raw readings 17 Jul – 11 Sep 2026 with the live forecasts of the September service |
| `live_eval_10sep.csv` | Hourly pairs of forecast and observation, 31 Aug – 10 Sep 2026 (196 hours; the article evaluates the 138 hours from 4 Sep, Supplementary Section S13). `aktual`: observed hourly mean humidity of the target hour; `sebelum`: that of the preceding hour |

### `december/`
| File | Content |
|---|---|
| `20261209_telemetry_training.csv` | Raw readings 17 Jul – 9 Dec 2026: training data of the December model (454 model-ready hours after cleaning and hourly resampling) |
| `history_seed.csv` | Readings 4–9 Dec 2026 loaded into the service buffer at start-up |
| `20261218_telemetry_with_all_predictions.csv` | Raw readings 17 Jul – 18 Dec 2026 with the live forecasts of all fourteen estimators of the December service (started 10 Dec 00:25) |
| `live_eval_december_88h.csv` | The 88 evaluated hours of the live test, 10–15 Dec 2026 (Table 6 and Fig. 6): final forecast of each estimator for the target hour `tt`, observed hourly mean `act` (from `n` readings) and that of the preceding hour `prev` (from `nprev` readings) |

### Columns of the raw telemetry files

| Column | Meaning | Unit |
|---|---|---|
| `timestamp`, `timestamp_ms` | Reading time (local) and Unix time | ms |
| `Temperature` | Air temperature (station reports whole °F, converted on the node) | °C |
| `Humidity` | Relative humidity (whole percent) | % |
| `BarPressure` | Barometric pressure | hPa |
| `UV` | Raw UV counts | — |
| `PM1_0`, `PM2_5`, `PM10` | Particulate matter | µg m⁻³ |
| `hum_pred_*` | Forecast of the mean humidity of the next hourly bin, logged when issued | % |
| `hum_pred` | HASHIRA-CF forecast as written back to the ThingsBoard dashboard under its target time | % |

Forecast columns: `hum_pred_1h` HASHIRA-CF; `hum_pred_naive` persistence;
`hum_pred_drift` drift; `hum_pred_snaive` seasonal persistence;
`hum_pred_arima` seasonal ARIMA; `hum_pred_ets` exponential smoothing;
`hum_pred_lstm` LSTM; `hum_pred_lr` linear regression; `hum_pred_ridge` ridge
regression; `hum_pred_rf` random forest; `hum_pred_gb` gradient boosting;
`hum_pred_lineardml` linear DML; `hum_pred_drlearner` DR-learner;
`hum_pred_tlearner` T-learner. Seasonal persistence, ARIMA, ETS and LSTM
were added for the December service.

## Data quality

Failed reads of the weather station appear with humidity and pressure 0 and
temperature −141.11 °C or 3704.44 °C. The article keeps only records with
0–60 °C, 0–100% humidity, pressure > 0, UV ≥ 0 and PM ≥ 0, then averages to
hourly bins (Section 3.3). Outages on the sensor side leave gaps in the
series. A forecast is evaluated against the hourly mean of the target hour
only when that hour and the preceding one each have at least 30 readings
(December); see `HASHIRA-CF/analysis/december/live_metrics.py`.
