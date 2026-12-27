# Datasets of the HASHIRA-CF study

This folder collects the three datasets used in the article

> R. Rahmatullah, H. Nambo, F. 'A. Majid, R. Muwardi, *HASHIRA-CF: A
> Causal-Forest Hybrid for Short-Horizon Humidity Forecasting in Hydroponic
> Cultivation, Evaluated on Greenhouse Data and a Real-Time IoT Testbed*,
> Smart Agricultural Technology (under review, manuscript ATECH-D-26-04463).

Each dataset has its own folder, with a README that gives the source, the
period, the columns and units, and the licence or terms of reuse.

| Folder | Dataset | Role in the article | Status |
|---|---|---|---|
| `agc_greenhouse/` | 3rd Autonomous Greenhouse Challenge, hydroponic lettuce, 12 compartment series (Bleiswijk, NL, 2022) | Primary benchmark (Tables 3, 4, 7, S7, S9) | To be added: the source repository (4TU.ResearchData) is offline for maintenance; see the folder README |
| `jma_kanazawa/` | JMA Kanazawa station (47605) hourly observations with Open-Meteo UV and particulate matter, Aug 2022 – Aug 2026 | Large-sample measured data (Tables 4, 5, S11) | Included |
| `iot_testbed/` | Indoor hydroponic IoT testbed in Kanazawa: ESP32 telemetry and live forecasts of all estimators, Jul–Sep and Dec 2026 | Real-time deployment (Tables 6, S10; Fig. 6) | Included |

The code that uses these data is in `../HASHIRA-CF/` (see its README). The
analysis scripts there read their own copies under `HASHIRA-CF/data/`; the
files here are the same data, gathered in one place for reuse.

When reusing a dataset, please cite its original source as given in the
folder README, and the article above.
