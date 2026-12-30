"""Langkah 1 (dataset UVA): susun data per resolusi dari file UVA Dataverse di dataset/ (config.RAW_DIR).
8 link outdoor -> kolom RSSI_01..RSSI_08 (lihat LINKS di config.py)."""
import os, pandas as pd, numpy as np
from config import STEP, GAP_LIMIT, DATA, LINKS

def fill_short_gaps(df, max_len):
    """Interpolasi linear hanya untuk celah yang panjang totalnya <= max_len langkah.
    (pandas interpolate(limit=...) juga mengisi sebagian celah yang lebih panjang, jadi tidak dipakai.)"""
    out = df.copy()
    for c in df.columns:
        s = df[c]; na = s.isna()
        run = (na != na.shift()).cumsum(); size = na.groupby(run).transform('sum')
        filled = s.interpolate(limit_area='inside')
        out[c] = s.where(~(na & (size <= max_len)), filled)
    return out
H = os.path.dirname(os.path.abspath(__file__)); import config; R = config.RAW_DIR
w = pd.read_parquet(os.path.join(R, 'deployment_weather.parquet')).set_index('Timestamp').sort_index()
w = w[~w.index.duplicated()]; w.index = w.index.tz_convert(None)
rain = w['Accumulated Rain ( IN )'].diff().clip(lower=0).fillna(0) * 25.4     # akumulasi harian -> mm per 5 menit
wx = pd.DataFrame({'temp': (w['Temperature ( F )'] - 32) * 5 / 9,             # degC
                   'hum': w['Humidity ( RH )'],                                 # %
                   'bar': w['Barometric Pressure ( INHG )'] * 33.8639,          # hPa
                   'rain': rain})
agg = wx.resample(STEP).agg({'temp': 'mean', 'hum': 'mean', 'bar': 'mean', 'rain': 'sum'})
agg.loc[wx['temp'].resample(STEP).count() == 0] = np.nan                        # interval tanpa data cuaca = kosong
l = pd.read_parquet(os.path.join(R, 'lorawan_combined_dataset.parquet'))
l['t'] = pd.to_datetime(l.Timestamp).dt.tz_convert(None)
cols = {}
for k, (s, g) in enumerate(LINKS, 1):
    x = l[(l['Sensor Alias'] == s) & (l['Gateway Alias'] == g)].set_index('t').sort_index()
    cols[f'RSSI_{k:02d}'] = x['RSSI (dBm)'].resample(STEP).mean()
    cols[f'SNR_{k:02d}'] = x['SNR (dB)'].resample(STEP).mean()
d = pd.concat([agg, pd.DataFrame(cols)], axis=1)
d = d[[c for c in ['temp', 'hum', 'bar', 'rain'] + [f'RSSI_{k:02d}' for k in range(1, 9)] + [f'SNR_{k:02d}' for k in range(1, 9)]]]
d = fill_short_gaps(d.asfreq(STEP), GAP_LIMIT)
d.index.name = 't'; d.to_csv(os.path.join(H, DATA))
print(STEP, d.shape, '->', DATA); print(d.notna().mean().round(3).to_string())
