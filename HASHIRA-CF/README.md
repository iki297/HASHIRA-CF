# HASHIRA-CF

Code and data for **"HASHIRA-CF: A Causal-Forest Hybrid for Short-Horizon
Humidity Forecasting in Hydroponic Cultivation, Evaluated on Greenhouse Data
and a Real-Time IoT Testbed"** (*Smart Agricultural Technology*, manuscript
ATECH-D-26-04463, revision 1).

HASHIRA-CF uses a causal forest as a forecasting engine. Ambient temperature is
treated as a binary treatment on the one-hour-ahead change in relative
humidity; a generalized-random-forest final stage (`CausalForestDML`) estimates
its heterogeneous effect, and a gradient-boosting component models the
remaining variation. The forecast is

    H(t+1) = H(t) + g(X) + tau(X) * (T - p)

The revised article evaluates it against thirteen baselines (persistence,
drift, seasonal persistence, seasonal ARIMA, ETS, linear and ridge regression,
random forest, gradient boosting, T-learner, linear DML, DR-learner and LSTM)
on three datasets:

| Dataset | Role | Source |
|---|---|---|
| Autonomous Greenhouse Challenge (AGC), 12 hydroponic lettuce compartment series | Primary benchmark | Public, from its provider (cited in the article) |
| JMA Kanazawa station (47605), Aug 2022 – Aug 2026 | Measured station data | Public, Japan Meteorological Agency (cited in the article) |
| Indoor hydroponic testbed, Kanazawa | Real-time test on a Raspberry Pi 4 | **This repository** |

## Repository layout

| Folder | Content |
|---|---|
| `hashira_cf/` | `CRF_MQTT_Humidity_Forecasting.py`: the service deployed live in December 2026 on the Raspberry Pi 4 (training, live feature construction, HASHIRA-CF and all 13 baselines, ThingsBoard integration; calendar-free features). `download_telemetry_with_pred.py`: telemetry and forecast export from ThingsBoard. `september_commissioning/`: the version run in September 2026. |
| `deploy/raspberry_pi/` | systemd unit and installation notes for the Raspberry Pi 4. |
| `firmware/` | ESP32 telemetry sketches. `esp32_hydro_telemetry_v2.ino` is the December version (1-min publishing, packet validation); the others are the September versions. |
| `data/december/` | December 2026 live test (see below). |
| `data/` | September 2026 commissioning run and the ERA5-based archive of the original submission. |
| `../dataset/` | The three datasets of the article (AGC, JMA, IoT testbed) with their READMEs. |
| `analysis/december/` | Scripts that reproduce the December live results (Table 6 and the testbed columns of Table 4). |
| `analysis/revision/` | Scripts for the AGC greenhouse benchmark and the JMA station data (Tables 3, 4, 5, 7, S7, S9), including the data download. |
| `analysis/` | Scripts of the September commissioning run and the original submission (Supplementary Material S1). |
| `figures/` | Figure scripts. |
| `results/` | Reference outputs; `results/december/` holds the December tables. |

## Data

### December 2026 live test (main deployment result)

| File | Description |
|---|---|
| `data/december/20261209_telemetry_training.csv` | Training telemetry: 17 Jul – 2 Sep (commissioning) and 4 – 9 Dec 2026; 454 model-ready hours (339 + 115) |
| `data/december/history_seed.csv` | Recent readings used only to fill the live buffer at start-up (not used for training) |
| `data/december/20261218_telemetry_with_all_predictions.csv` | Raw 1-min telemetry with the live forecasts of all 14 estimators, exported from ThingsBoard (through 18 Dec 2026) |
| `data/december/live_eval_december_88h.csv` | The 88 evaluated hours of the article (10 Dec 01:00 – 15 Dec 01:00): final live forecast of every estimator, observed hourly mean, and readings per hour |

The crop (hydroponic, three containers with six planting sites each) was sown
on 3 December 2026 and the nutrient solution was added on 4 December 2026; the
test covers the germination and early-seedling stage.

Columns: `Humidity` (% RH), `Temperature` (°C), `UV` (raw counts), `PM1_0`,
`PM2_5`, `PM10` (µg m⁻³), `BarPressure` (hPa). Forecast columns: `hum_pred_1h`
(HASHIRA-CF), `hum_pred_naive` (persistence), `hum_pred_drift`,
`hum_pred_snaive` (seasonal persistence), `hum_pred_arima`, `hum_pred_ets`,
`hum_pred_lr`, `hum_pred_ridge`, `hum_pred_rf`, `hum_pred_gb`,
`hum_pred_tlearner`, `hum_pred_lineardml`, `hum_pred_drlearner`,
`hum_pred_lstm`. Readings of −141.11 °C with zero humidity and pressure are
sensor-side read failures and are removed by the cleaning step.

### September 2026 commissioning run (Supplementary Section S13)

| File | Description |
|---|---|
| `data/20260902_telemetry_training.csv` | Telemetry used to fit the September model |
| `data/20260913_telemetry_with_all_predictions.csv` | Raw telemetry through 11 Sep 2026 with live forecasts |
| `data/live_eval_10sep.csv` | Live forecasts vs observations, 4 – 10 Sep 2026 (138 hours) |

### ERA5-based archive (original submission; Supplementary Section S7)

`data/kanazawa_outdoor_training.csv`, `data/kanazawa_outdoor_full.csv`: hourly
archive for Kanazawa from the Open-Meteo Historical Weather API (ERA5
reanalysis). Please cite Open-Meteo and ERA5 when reusing it.

## Reproducing the December live results

    cd analysis/december
    python live_metrics.py ../../data/december/20261218_telemetry_with_all_predictions.csv "2026-12-10 01:00" "2026-12-15 01:00"
    python live_table.py ../../data/december/live_eval_december_88h.csv

`live_metrics.py` pairs each live forecast with the observed hourly mean,
reproduces the 88 evaluated hours, and reports MAE by humidity regime with
Holm-adjusted Diebold–Mariano tests. `live_table.py` gives Table 6 (MAE, R²,
moving-block-bootstrap 95% interval of the MAE difference, Holm-adjusted
Diebold–Mariano p). Reference outputs are in `results/december/`.

    python fig6_live.py

draws Fig. 6: the live forecasts (a) and the forecast against the observed
one-hour change (b), with the correlation r of each estimator.

a-MAPE (Nuha et al., a = 1), reported in Table 6 and Supplementary Table S11,
is computed by `analysis/revision/amape_tables.py` (live, JMA and, when its
results file is present, AGC); reference output in
`results/revision/amape_tables.csv`.

## Reproducing the AGC and JMA results

See `analysis/revision/README.md`. The JMA observations used in the
article are also in `../dataset/jma_kanazawa/`, and the AGC time series will be
added to `../dataset/agc_greenhouse/`; the scripts in `analysis/revision/` can
download both from their providers.

## Datasets

The top-level folder `dataset/` (next to this folder) gathers the three
datasets of the article, each with a README on source, columns, and terms of
reuse: `agc_greenhouse/` (to be added), `jma_kanazawa/`, and `iot_testbed/`.

Scripts for the September commissioning run and the original submission
(`analysis/*.py`) are described in Supplementary Material S1.

## Running the live service

1. Install ThingsBoard Community Edition on the Raspberry Pi 4 and create the
   device.
2. Set the ThingsBoard host, credentials and device token in
   `hashira_cf/CRF_MQTT_Humidity_Forecasting.py` and
   `hashira_cf/download_telemetry_with_pred.py` (placeholders such as
   `<THINGSBOARD_HOST>`), and the Wi-Fi and MQTT settings in
   `firmware/esp32_hydro_telemetry_v2.ino`.
3. Put the service script, `data/december/20261209_telemetry_training.csv` and
   `data/december/history_seed.csv` in one folder and run
   `python CRF_MQTT_Humidity_Forecasting.py --profile 1h`, or install
   `deploy/raspberry_pi/hashira.service`.

The service polls the ThingsBoard REST API every 30 s, bins readings hourly,
and publishes the next-hour forecast of every estimator back to ThingsBoard
over HTTP. It is fitted once at start-up and not retrained.

## Environment

- Deployment: Raspberry Pi 4, Python 3.9 (EconML built with gcc-14)
- `pip install -r requirements.txt`

Forest fitting uses parallel jobs and is not bit-for-bit reproducible across
machines; the article reports ranges over refits where relevant.

## License

Code: MIT (see `LICENSE`).
