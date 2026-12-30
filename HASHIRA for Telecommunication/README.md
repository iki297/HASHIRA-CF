# HASHIRA for Telecommunication

Weather-aware forecasting of LoRaWAN signal strength (RSSI) and proactive selection between LoRaWAN and a
cellular backup link. This folder applies the HASHIRA-CF causal-forest hybrid (see `../HASHIRA-CF/`) to
telecommunication data and compares it with SVR, random forest, LSTM, TCN and Transformer forecasters.

Related manuscript:

> R. Rahmatullah, H. Nambo, *HASHIRA-CF: Causal-Forest Forecasting of LoRaWAN Signal Strength for Proactive
> IoT Link Management*, submitted to IEEE NetSoft 2027 (short paper).

## Contents

| Folder | Content |
|---|---|
| `dataset/goldoni_vineyard/` | LoRaWAN vineyard dataset of Goldoni et al. (2022): 8 nodes, one gateway, weather station (original files) |
| `dataset/uva_lorawan/` | UVA urban LoRaWAN dataset of Nikseresht et al. (2025): 10 sensors, 3 gateways, weather (original files) |
| `code/1jam/` | One-hour horizon on the Goldoni data: the version used in the NetSoft paper |
| `code/UVA_20menit/` | 20-minute resolution on the UVA data (8 outdoor sensor-gateway links) |
| `code/UVA_10menit/` | 10-minute resolution on the UVA data (same links) |

Code comments and console output are partly in Indonesian.

## Scripts (in each `code/` folder)

| Script | Purpose |
|---|---|
| `config.py` | resolution, lags, moving averages, gap limit, hysteresis, links, data location |
| `build.py` | step 1: builds `data_<step>.csv` from the raw dataset |
| `core.py` | trains and tests all models for one link and one seed |
| `run_all.py` | step 2: all links x seeds 42-46 in parallel -> `res/` |
| `evalall.py`, `summary.py` | step 3: accuracy, Diebold-Mariano tests, early warning (F1), dual-radio simulation |
| `hashira_asli.py`, `rerun_hashira_asli.py` | original HASHIRA-CF formulation (as in the humidity paper), for the ablation |
| `paket_hilang.py` | packet loss per link (UVA: frame counter; Goldoni: empty 303-s send slots) and its relation to RSSI; network-selection policies (reactive, proactive, with and without hysteresis) on lost packets |
| `ablasi_waktu.py` (`1jam` only) | ablation of the causal-forest term and training/forecast time on the device |
| `core_h.py`, `run_horizon.py`, `proaktif.py` (UVA only) | multi-step forecasts on causal data, packet-loss classifier, and proactive selection with an activation latency of the backup link, compared at equal backup time |

## How to run

```bash
cd "code/1jam"                      # or code/UVA_20menit, code/UVA_10menit
python -m venv venv && source venv/bin/activate
pip install -r requirements.txt
python build.py
python run_all.py --workers 8
python evalall.py && python summary.py
python paket_hilang.py --workers 8  # packet-loss analysis
```

For the UVA folders, the latency study is run after `build.py`:

```bash
python run_horizon.py --workers 16  # forecasts 1, 2, 3 steps ahead (long)
python proaktif.py --workers 8      # results in hasil_proaktif/
```

`run_all.py` and `run_horizon.py` skip runs that already exist, so they can be restarted.
The raw data are read from `../../dataset/`; set the `DATA_RAW` environment variable to use another location.

`code/1jam/hasil_referensi/` holds reference results (predictions of 5 seeds and summary tables) from one run;
numbers from another machine can differ slightly because of library versions and hardware.

## Notes on the data processing

* `build.py` fills gaps of up to 3 h by linear interpolation, as in the NetSoft paper. Interpolation uses values
  after the gap, so for the UVA data (where whole intervals are often lost) `core_h.py` uses causal data
  instead: the last known value, a flag for intervals without any received packet, and measured targets only.
* In the Goldoni data, packet loss is about 0.7% and does not depend on RSSI, because the signal stays far above
  the receiver sensitivity. Packet-loss results are therefore meaningful for the UVA data only.
* The backup link (e.g., NB-IoT, LTE-M, 4G/5G) is assumed to deliver every packet; it is not part of either dataset.

## Data sources and licences

* Goldoni, E., Savazzi, P., Favalli, L., Vizziello, A. Correlation between weather and signal strength in LoRaWAN
  networks: An extensive dataset. *Computer Networks* 202, 108627 (2022). https://doi.org/10.1016/j.comnet.2021.108627.
  Data: https://github.com/emanueleg/lora-rssi, licence CC BY-SA 4.0 (`dataset/goldoni_vineyard/LICENSE.md`).
* Nikseresht, I. et al. Long-term LoRaWAN communication metadata from an urban deployment. University of Virginia
  Dataverse (2025). https://doi.org/10.18130/V3/RFTICK, licence CC BY 4.0 (`dataset/uva_lorawan/README_original.md`).

The data files are redistributed unchanged. The code is under the MIT licence (`LICENSE`).
