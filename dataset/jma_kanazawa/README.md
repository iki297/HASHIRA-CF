# JMA Kanazawa station data

Hourly observations of the Kanazawa Local Meteorological Office (Japan
Meteorological Agency, station 47605), 4 August 2022 to 18 August 2026,
combined with hourly UV index and particulate matter from the Open-Meteo
archive for the same location. Used as the large-sample measured dataset of
the article (Tables 4, 5 and S11).

## Files

### `jma_kanazawa_hourly_raw.csv`
As scraped from the JMA historical-data pages, one row per hour
(35,424 rows), by `HASHIRA-CF/analysis/revision/jma_scrape.py`.

| Column | Meaning | Unit |
|---|---|---|
| `date` | Observation date (local time, JST) | YYYY-MM-DD |
| `hour` | Hour label 1–24; JMA labels the hour *ending* at this time | h |
| `p_stn` | Station pressure | hPa |
| `temp` | Air temperature | °C |
| `dew` | Dew-point temperature | °C |
| `rh` | Relative humidity | % |
| `rad` | Global solar radiation; empty in this file (not captured by the scraper) | MJ m⁻² |
| `sun` | Sunshine duration (blank at night) | h |
| `prec` | Precipitation | mm |

Values are copied as published, including the JMA marks: `--` means the
phenomenon did not occur (e.g. no precipitation), `×` a missing value, a
trailing `)` a quasi-normal value (some records missing but within the
allowed limit), and a trailing `]` a value based on insufficient records.
Temperature, humidity, and pressure are missing in 2 of the 35,424 hours.

### `jma_kanazawa_model_ready.csv`
The model-ready table built by `HASHIRA-CF/analysis/revision/jma_build.py`
(35,415 rows), in the column layout of the forecasting pipeline.

| Column | Meaning | Source | Unit |
|---|---|---|---|
| `timestamp` | End of the hour, local time (JST), i.e. `date` + `hour` | — | |
| `Temperature` | Air temperature | JMA `temp` | °C |
| `Humidity` | Relative humidity | JMA `rh` | % |
| `BarPressure` | Station pressure | JMA `p_stn` | hPa |
| `PM2_5`, `PM10` | Particulate matter | Open-Meteo air-quality archive | µg m⁻³ |
| `UV` | UV index | Open-Meteo air-quality archive | — |

Quality marks are removed; values that cannot be parsed are left empty.

## Sources, terms of use, and citation

- Japan Meteorological Agency, *Past weather data: hourly observations,
  Kanazawa Local Meteorological Office (station 47605)*,
  https://www.data.jma.go.jp/stats/etrn/. The data are provided under the
  JMA website terms of use, which are compatible with CC BY 4.0;
  reuse requires attribution of the source, e.g. "Source: Japan
  Meteorological Agency website (出典：気象庁ホームページ)". The model-ready
  file is derived from these data.
- P. Zippenfenig, *Open-Meteo.com Weather API* (2023).
  doi:10.5281/ZENODO.7970649. Open-Meteo data are licensed under CC BY 4.0.

## Reproducing

    cd HASHIRA-CF/analysis/revision
    python jma_scrape.py   # about 1 h, resumable
    python jma_build.py    # needs ../../data/kanazawa_outdoor_training.csv for UV and PM
