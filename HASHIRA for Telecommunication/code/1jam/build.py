"""Langkah 1: susun dataset dari file Goldoni et al. (2022) di folder dataset/ (config.RAW_DIR).
Hasil: file CSV per resolusi (lihat config.py)."""
import os, pandas as pd, numpy as np
from config import STEP, GAP_LIMIT, DATA
H = os.path.dirname(os.path.abspath(__file__)); import config; R = config.RAW_DIR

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

END = '2021-02-06 00:00'   # data sesudah 6 Feb 2021 dibuang (sensor kelembapan rusak)
if STEP == '1h':
    # Versi paper: grid per jam, interpolasi hanya untuk celah <= 3 jam (celah 11 jam dibiarkan kosong),
    # kelembapan dibuang mulai 6 Feb 2021. Hampel filter (clean.py) TIDAK dipakai di paper;
    # aktifkan dengan HAMPEL=1 kalau mau mencoba.
    d = pd.read_csv(os.path.join(R, 'combined_hourly_data.csv'), sep=';')
    d = d.drop_duplicates('timestamp').sort_values('timestamp')
    d.index = pd.to_datetime(d.timestamp, unit='s'); d = d.drop(columns='timestamp').asfreq('h')
    for c in ([c for c in d.columns if c.startswith(('RSSI_', 'SNR_'))] if os.environ.get('HAMPEL','0')=='1' else []):
        x = d[c]; med = x.rolling(25, center=True, min_periods=5).median()
        mad = ((x - med).abs().rolling(25, center=True, min_periods=5).median() * 1.4826).clip(lower=0.25 if c.startswith('RSSI') else 0.1)
        d.loc[(x - med).abs() > 5 * mad, c] = np.nan
    fault = d.index >= END
    d.loc[fault, 'hum'] = np.nan
    d = fill_short_gaps(d, GAP_LIMIT)
    d.loc[fault, 'hum'] = np.nan
    d.index.name = 't'; d.to_csv(os.path.join(H, DATA)); print(STEP, d.shape, '->', DATA); raise SystemExit
else:
    s = pd.read_csv(os.path.join(R, 'sensors_data.csv'), sep=';')
    w = pd.read_csv(os.path.join(R, 'weather_data.csv'), sep=';')
    s['t'] = pd.to_datetime(s.timestamp, unit='s'); w['t'] = pd.to_datetime(w.Timestamp, unit='s')
    s['node'] = s.nodeid.str[-2:].astype(int)
    rs = s.set_index('t').groupby('node')[['gtw_rssi', 'gtw_snr']].resample(STEP).mean()
    rssi = rs.gtw_rssi.unstack(0); snr = rs.gtw_snr.unstack(0)
    rssi.columns = [f'RSSI_{c:02d}' for c in rssi.columns]; snr.columns = [f'SNR_{c:02d}' for c in snr.columns]
    wx = w.set_index('t')[['Temp', 'Hum', 'Bar', 'Rain']].resample(STEP).mean(); wx.columns = ['temp', 'hum', 'bar', 'rain']
    start = {'10min': '2020-11-16 10:30', '20min': '2020-11-16 10:40'}.get(STEP, '2020-11-16 10:00')
    d = pd.concat([wx, rssi, snr], axis=1).reindex(pd.date_range(start, END, freq=STEP, inclusive='left'))
d = fill_short_gaps(d[d.index < END], GAP_LIMIT)
d.index.name = 't'; d.to_csv(os.path.join(H, DATA))
print(STEP, d.shape, '->', DATA)
