# Goldoni et al. (2022) LoRaWAN vineyard dataset

Original files from https://github.com/emanueleg/lora-rssi (`vineyard-2021_data/`), unchanged.
Eight LoRaWAN end nodes (tinovi-01 ... tinovi-08) in an Italian vineyard, sending about every 303 s
(received almost entirely by one gateway), with a reference weather station.

| File | Content |
|---|---|
| `sensors_data.csv` | one row per received packet: node, timestamp, gateway, RSSI, SNR, node sensor readings |
| `weather_data.csv` | weather station observations |
| `combined_hourly_data.csv` | hourly averages of RSSI/SNR per node with weather (used by `code/1jam/build.py`) |
| `nodes_coordinates.txt` | node positions |

Licence: CC BY-SA 4.0 (`LICENSE.md`). Please cite:
E. Goldoni, P. Savazzi, L. Favalli, A. Vizziello, Correlation between weather and signal strength in LoRaWAN
networks: An extensive dataset, Computer Networks 202 (2022) 108627, https://doi.org/10.1016/j.comnet.2021.108627
