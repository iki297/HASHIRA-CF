"""Forecast RSSI H langkah ke depan (direct multi-step) dengan data KAUSAL.

Perbedaan dengan core.py / data_XXmin.csv:
  * Fitur memakai nilai terakhir yang diketahui (forward fill, maks GAP_LIMIT langkah), bukan interpolasi
    linear. Interpolasi memakai nilai sesudah celah, jadi bocor informasi masa depan.
  * Fitur tambahan rx_missing = 1 jika gateway tidak menerima paket sama sekali di interval itu.
  * Target y = RSSI terukur pada t+H; interval tanpa paket tidak dipakai sebagai target.
Pemakaian: python core_h.py <H> <node 1-8> <seed> <model1,model2,...>
Hasil: res_h<H>/n<node>_s<seed>_<models>.csv"""
import os, sys
import numpy as np, pandas as pd
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import config, core
R = config.RAW_DIR

def raw_data():
    """Data per interval tanpa pengisian celah (NaN = tidak ada data)."""
    cache = os.path.join(HERE, f'data_{config.STEP}_raw.csv')
    if os.path.exists(cache): return pd.read_csv(cache, index_col=0, parse_dates=True)
    w = pd.read_parquet(os.path.join(R, 'deployment_weather.parquet')).set_index('Timestamp').sort_index()
    w = w[~w.index.duplicated()]; w.index = w.index.tz_convert(None)
    rain = w['Accumulated Rain ( IN )'].diff().clip(lower=0).fillna(0) * 25.4
    wx = pd.DataFrame({'temp': (w['Temperature ( F )'] - 32) * 5 / 9, 'hum': w['Humidity ( RH )'],
                       'bar': w['Barometric Pressure ( INHG )'] * 33.8639, 'rain': rain})
    agg = wx.resample(config.STEP).agg({'temp': 'mean', 'hum': 'mean', 'bar': 'mean', 'rain': 'sum'})
    agg.loc[wx['temp'].resample(config.STEP).count() == 0] = np.nan
    l = pd.read_parquet(os.path.join(R, 'lorawan_combined_dataset.parquet'))
    l['t'] = pd.to_datetime(l.Timestamp).dt.tz_convert(None)
    cols = {}
    for k, (s, g) in enumerate(config.LINKS, 1):
        x = l[(l['Sensor Alias'] == s) & (l['Gateway Alias'] == g)].set_index('t').sort_index()
        cols[f'RSSI_{k:02d}'] = x['RSSI (dBm)'].resample(config.STEP).mean()
        cols[f'SNR_{k:02d}'] = x['SNR (dB)'].resample(config.STEP).mean()
    d = pd.concat([agg, pd.DataFrame(cols)], axis=1).asfreq(config.STEP)
    d.index.name = 't'; d.to_csv(cache); return d

RAW = raw_data()
CAUSAL = RAW.ffill(limit=config.GAP_LIMIT)

def make_frame(H):
    def frame(node):
        D = CAUSAL; r = D[f'RSSI_{node:02d}']; f = pd.DataFrame(index=D.index); f['rssi'] = r
        for L in core.LAGS: f[f'rssi_lag{L}'] = r.shift(L)
        f['rssi_diff1'] = r.diff()
        for k in core.MA: f[f'rssi_ma{k}'] = r.rolling(k).mean()
        f['snr'] = D[f'SNR_{node:02d}']
        f['rx_missing'] = RAW[f'RSSI_{node:02d}'].isna().astype(float)
        h = D.index.hour + D.index.minute / 60
        f['hour_sin'], f['hour_cos'] = np.sin(2*np.pi*h/24), np.cos(2*np.pi*h/24)
        for e in core.ENV: f[e] = D[e]
        f['y_next'] = RAW[f'RSSI_{node:02d}'].shift(-H)              # nilai terukur pada t+H
        seq = f[['rssi', 'snr', 'rx_missing'] + core.ENV + ['hour_sin', 'hour_cos']].ffill()
        xall = [c for c in f.columns if c.startswith('rssi') or c in ('snr', 'rx_missing', 'hour_sin', 'hour_cos')]
        feat = f.dropna(subset=xall + core.ENV)                        # baris dengan fitur lengkap (untuk klasifikasi)
        f = feat.dropna(subset=['y_next'])
        n = len(f); ntv = int(n*0.8); ntr = int(ntv*0.8)
        frame.features = feat
        return f.iloc[:ntr], f.iloc[ntr:ntv], f.iloc[ntv:], seq, xall
    return frame

if __name__ == '__main__':
    H, node, seed = int(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3]); models = sys.argv[4].split(',')
    core.frame = make_frame(H)                                         # core.run memakai frame ini
    RES = os.path.join(HERE, f'res_h{H}'); os.makedirs(RES, exist_ok=True)
    P, info, n = core.run(node, seed, models)
    tag = '_'.join(m.replace('-', '') for m in models)
    P.to_csv(f'{RES}/n{node}_s{seed}_{tag}.csv', index=False)
    pd.Series({**info, 'H': H, 'ntr': n[0], 'nva': n[1], 'nte': n[2]}).to_csv(f'{RES}/n{node}_s{seed}_{tag}_info.csv')
