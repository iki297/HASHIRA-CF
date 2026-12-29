# Changelog

## Revision 2 (December 2026)

Accompanies the second revision of ATECH-D-26-04463 (minor revision).

### Added
- `analysis/december/fig6_live.py`: Fig. 6 with the new panel (b), forecast
  against observed one-hour change on the December testbed.
- `analysis/revision/amape_tables.py`: a-MAPE (a = 1) for the live test
  (Table 6) and the AGC and JMA data (Supplementary Table S11), with reference
  output `results/revision/amape_tables.csv`.
- Top-level `dataset/` folder with the three datasets of the article: the AGC
  greenhouse climate files (12 compartment series, raw and hourly; CC BY 4.0),
  the JMA Kanazawa station data (raw and model-ready), and the IoT testbed
  telemetry and live forecasts.

### Fixed
- `analysis/december/live_metrics.py`: the testbed regimes of Table 4 and
  Supplementary Table S9 are now grouped by the most recent observed change
  |H(t) − H(t−1)|, as stated in the article and as for the AGC and JMA data;
  they had been grouped by the change being forecast, |H(t+1) − H(t)|.
  Reference output `results/december/live_regimes.txt` updated (61 and 26
  hours; one hour lacks an observed H(t−1)). The 88 evaluated hours and
  Table 6 are unchanged.

## Revision 1 (December 2026)

Accompanies the revised manuscript ATECH-D-26-04463 (R1).

### Added
- December 2026 live test on the hydroponic testbed (sown 3 Dec, nutrient
  solution added 4 Dec 2026): raw telemetry with the live forecasts of all 14
  estimators, the training data (454 hours), and the 88 evaluated hours
  (`data/december/`).
- AGC greenhouse benchmark and JMA station analyses with data-download
  scripts (`analysis/revision/`).
- Scripts reproducing Table 6 and the testbed regime results
  (`analysis/december/`) with reference outputs (`results/december/`).
- Deployed service of the December test: calendar-free features, seasonal
  persistence, seasonal ARIMA, ETS and LSTM baselines, Raspberry Pi 4 settings
  (`hashira_cf/CRF_MQTT_Humidity_Forecasting.py`), with systemd unit and notes
  (`deploy/raspberry_pi/`).
- ESP32 firmware v2: 1-min publishing and packet validation
  (`firmware/esp32_hydro_telemetry_v2.ino`).

### Changed
- The September 2026 service is kept as
  `hashira_cf/september_commissioning/` (commissioning run, Supplementary
  Section S13).
- Telemetry export also downloads the new baseline forecasts.
- README updated to the revised article (AGC, JMA, December testbed).

### Security
- ThingsBoard host, credentials, device token and ID, and Wi-Fi settings are
  replaced by placeholders in all code.

## Original submission (September 2026)

- Deployment code, ESP32 firmware, September telemetry and live logs,
  ERA5-based archive, and analysis scripts.
