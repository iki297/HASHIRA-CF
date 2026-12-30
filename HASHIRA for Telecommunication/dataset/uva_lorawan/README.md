# UVA urban LoRaWAN dataset (Nikseresht et al., 2025)

Original files from the University of Virginia Dataverse, https://doi.org/10.18130/V3/RFTICK, unchanged.
Ten sensors and three gateways (A: rooftop, B: rooftop, C: indoor) in Charlottesville, USA, with a weather
station. The code uses 8 outdoor sensor-gateway links (see `code/UVA_*/config.py`).

| File | Content |
|---|---|
| `lorawan_combined_dataset.parquet` | one row per received packet and gateway: timestamp, frame counter, sensor, gateway, RSSI, SNR, spreading factor |
| `deployment_weather.parquet` | weather station observations |
| `lorawan_summary_by_pair.tab` | summary per sensor-gateway pair |
| `README_original.md` | the dataset's own documentation |

Licence: CC BY 4.0. Please cite the dataset DOI above.
