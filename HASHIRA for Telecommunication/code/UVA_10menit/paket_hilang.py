"""Analisis paket hilang + simulasi pemilihan jaringan (LoRaWAN -> NB-IoT) untuk paper IEEE Access.

Letakkan file ini di folder dataset yang SUDAH selesai run_all.py (folder res/ berisi 5 seed):
    1jam (Goldoni), UVA_20menit, UVA_10menit
Lalu jalankan:  python paket_hilang.py --workers 8
Hasil: folder hasil_paket/ (CSV + ringkasan_paket.txt).

Variabel lingkungan opsional:
    RES_DIR   folder prediksi (default res; mis. res_asli untuk formulasi asli HASHIRA-CF)
    OUT_DIR   folder hasil (default hasil_paket)
    ABS_THR   threshold absolut dBm (default -110, dekat batas sensitivitas LoRa SF7)

Paket hilang:
    UVA     : dari nomor urut paket (Counter). Paket yang diterima gateway lain tetapi tidak oleh
              gateway link ini = hilang di link ini. Celah Counter <= 12 paket yang tidak diterima
              gateway mana pun = hilang di semua gateway. Celah > 12 paket (> 1 jam) = node mati, dibuang.
    Goldoni : tidak ada Counter; node mengirim tiap ~303 s, jadi slot kirim yang kosong = paket hilang
              (celah <= 12 slot). Hampir semua paket diterima satu gateway.
Simulasi: keputusan di langkah t berlaku untuk interval t+1. NB-IoT diasumsikan selalu berhasil,
jadi paket LoRaWAN yang hilang saat node memakai NB-IoT dihitung terselamatkan.
"""
import os, sys, glob, argparse
from multiprocessing import Pool
import numpy as np, pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import config, core
STEP = config.STEP; HYST_DEFAULT = config.HYST
RES = os.path.join(HERE, os.environ.get('RES_DIR', 'res'))
OUT = os.path.join(HERE, os.environ.get('OUT_DIR', 'hasil_paket')); os.makedirs(OUT, exist_ok=True)
ABS_THR = float(os.environ.get('ABS_THR', -110))
MODELS = ['HASHIRA-CF', 'SVR', 'RF', 'LSTM', 'TCN', 'Transformer']
SEEDS = [42, 43, 44, 45, 46]
MAXGAP = 12
HYST_GRID = [(h, m) for h in (1, 2, 3, 6) for m in (0, 1, 2, 3)]   # (langkah, margin dB)
RAW = config.RAW_DIR
UVA = os.path.exists(os.path.join(RAW, 'lorawan_combined_dataset.parquet'))
NAME = ('UVA ' if UVA else 'Goldoni ') + STEP


# ---------------------------------------------------------------- 1. paket terkirim / hilang
def fill_lost(c, t):
    """c = urutan paket (counter atau nomor slot), t = waktu (ns). Isi celah kecil sebagai paket hilang."""
    oc, ot = [c[0]], [t[0]]
    for i in range(1, len(c)):
        gap = c[i] - c[i-1]
        if 1 < gap <= MAXGAP:
            for k in range(1, gap):
                oc.append(c[i-1] + k); ot.append(t[i-1] + (t[i] - t[i-1]) * k // gap)
        oc.append(c[i]); ot.append(t[i])
    return np.array(oc), pd.to_datetime(np.array(ot))

def packets():
    """Kembalikan {link: DataFrame(ts, ok, rssi)} dan tabel paket hilang level jaringan per sensor."""
    links, net = {}, []
    if UVA:
        d = pd.read_parquet(os.path.join(RAW, 'lorawan_combined_dataset.parquet'),
                            columns=['Timestamp', 'Counter (-)', 'Sensor Alias', 'Gateway Alias', 'RSSI (dBm)'])
        d.columns = ['ts', 'cnt', 'sensor', 'gw', 'rssi']; d['ts'] = d.ts.dt.tz_convert(None)
        cache = {}
        for n, (s, g) in enumerate(config.LINKS, 1):
            ds = d[d.sensor == s]
            if s not in cache:
                u = ds.groupby('cnt').ts.min().sort_index()
                c, t = fill_lost(u.index.values.astype(np.int64), u.values.astype('datetime64[ns]').astype(np.int64))
                cache[s] = (c, t)
                heard = set(u.index.astype(np.int64))
                net.append(dict(sensor=s, gateways=ds.gw.nunique(), packets=len(c),
                                lost_all_gateways=int(len(c) - len(heard)),
                                loss_pct_network=100 * (len(c) - len(heard)) / len(c)))
            c, t = cache[s]
            got = ds[ds.gw == g].drop_duplicates('cnt').set_index('cnt').rssi
            got.index = got.index.astype(np.int64)
            links[n] = pd.DataFrame({'ts': t, 'ok': np.isin(c, got.index.values), 'rssi': pd.Series(c).map(got).values})
    else:
        s = pd.read_csv(os.path.join(RAW, 'sensors_data.csv'), sep=';')
        s['node'] = s.nodeid.str[-2:].astype(int)
        for n in range(1, 9):
            x = s[s.node == n].groupby('timestamp').gtw_rssi.max().sort_index()   # satu baris per paket
            ts = x.index.values.astype(np.int64)
            slot = np.r_[0, np.cumsum(np.maximum(1, np.round(np.diff(ts) / 303.0)).astype(np.int64))]
            c, t = fill_lost(slot, ts * 10**9)
            got = pd.Series(x.values, index=slot)
            links[n] = pd.DataFrame({'ts': t, 'ok': np.isin(c, slot), 'rssi': pd.Series(c).map(got).values})
            net.append(dict(sensor=f'tinovi-{n:02d}', gateways=1, packets=len(c),
                            lost_all_gateways=int(len(c) - len(slot)),
                            loss_pct_network=100 * (len(c) - len(slot)) / len(c)))
    bins = {}
    for n, p in links.items():
        p['bin'] = p.ts.dt.floor(STEP)
        b = p.groupby('bin').agg(sent=('ok', 'size'), recv=('ok', 'sum'), rssi=('rssi', 'mean'))
        b['lost'] = b.sent - b.recv
        bins[n] = b
    return bins, pd.DataFrame(net)


# ---------------------------------------------------------------- 2. simulasi kebijakan
def simulate(cur, p, th, mode, hyst=0, margin=1.0):
    """cur, p: array di timeline; keputusan di i-1 menentukan backup[i]. mode: lora/reactive/proactive."""
    T = len(cur); backup = np.zeros(T, bool)
    if mode == 'lora': return backup
    if mode == 'reactive':
        backup[1:] = cur[:-1] < th; return backup
    if hyst == 0:
        backup[1:] = (cur[:-1] < th) | (p[:-1] < th); return backup
    state = False; good = 0
    for i in range(1, T):
        c0, p0 = cur[i-1], p[i-1]
        if state:
            good = good + 1 if (c0 >= th + margin and p0 >= th + margin) else 0
            want = good < hyst
        else:
            want = (c0 < th) or (p0 < th)
            if want: good = 0
        backup[i] = want; state = want
    return backup

def load(n, s):
    P = None
    for f in sorted(glob.glob(f'{RES}/n{n}_s{s}_*.csv')):
        if f.endswith('_info.csv'): continue
        d = pd.read_csv(f, parse_dates=['t'])
        P = d if P is None else P.merge(d[[c for c in d.columns if c not in ('rssi', 'y')]], on='t')
    if P is not None and 'SVR' not in P.columns:
        for f in glob.glob(f'{RES}/n{n}_s42_*.csv'):
            if not f.endswith('_info.csv'):
                q = pd.read_csv(f, parse_dates=['t'])
                if 'SVR' in q.columns: P = P.merge(q[['t', 'SVR']], on='t'); break
    return P

def task(args):
    n, s = args
    P = load(n, s)
    if P is None or not all(m in P.columns for m in MODELS): return [], []
    b = BINS[n]; th_rel = THR[n]
    tl = b.loc[P.t.min(): P.t.max() + pd.Timedelta(STEP)]
    half = np.arange(len(tl)) >= len(tl) // 2                          # False = paruh seleksi, True = paruh evaluasi
    Pi = P.set_index('t')
    cur = Pi.rssi.reindex(tl.index).ffill().values
    pred = {m: Pi[m].reindex(tl.index).ffill().values for m in MODELS}
    lost = tl.lost.values; sent = tl.sent.values
    days = (tl.index[-1] - tl.index[0]).total_seconds() / 86400
    rows, ew = [], []
    for thr_name, th in [('rel_p20', th_rel)] + ([('abs', ABS_THR)] if USE_ABS else []):
        runs = [('Always LoRaWAN', 'none', simulate(cur, None, th, 'lora'), 0, 0),
                ('Reactive', 'none', simulate(cur, None, th, 'reactive'), 0, 0)]
        for h, mg in HYST_GRID:   # reaktif + hysteresis: aturan sama, tanpa forecast (p = RSSI saat ini)
            runs.append(('Reactive+hyst', 'none', simulate(cur, cur, th, 'proactive', h, mg), h, mg))
        for m in MODELS:
            runs.append(('Proactive', m, simulate(cur, pred[m], th, 'proactive'), 0, 0))
            for h, mg in HYST_GRID:
                runs.append(('Proactive+hyst', m, simulate(cur, pred[m], th, 'proactive', h, mg), h, mg))
        for pol, m, bk, h, mg in runs:
            for part, mask in (('all', np.ones(len(tl), bool)), ('A', ~half), ('B', half)):
                bb = bk[mask]
                rows.append(dict(link=n, seed=s, threshold=thr_name, policy=pol, model=m, hyst=h, margin=mg,
                                 part=part, sent=int(sent[mask].sum()), lost=int(lost[mask].sum()),
                                 lost_unprot=int(lost[mask][~bb].sum()), backup_steps=int(bb.sum()),
                                 steps=int(mask.sum()), switches=int((np.diff(bb.astype(int)) != 0).sum()),
                                 days=days * mask.mean()))
        # early warning (onset RSSI di bawah threshold), per paruh, pada baris prediksi asli
        y = P.y.values; c = P.rssi.values; hp = (np.arange(len(P)) >= len(P) // 2)
        ok = c >= th; event = ok & (y < th)
        for m in MODELS:
            alarm = ok & (P[m].values < th)
            for part, mask in (('all', np.ones(len(P), bool)), ('A', ~hp), ('B', hp)):
                ew.append(dict(link=n, seed=s, threshold=thr_name, model=m, part=part,
                               TP=int((alarm & event & mask).sum()), FP=int((alarm & ~event & mask).sum()),
                               FN=int((~alarm & event & mask).sum())))
    return rows, ew


# ---------------------------------------------------------------- 3. ringkasan
def f1(g):
    tp, fp, fn = g.TP.sum(), g.FP.sum(), g.FN.sum()
    return 2 * tp / max(1, 2 * tp + fp + fn)

def pooled(g):
    """Gabungkan semua link dalam satu seed."""
    lost = g.lost.sum()
    return pd.Series({'protected_pct': 100 * (1 - g.lost_unprot.sum() / max(1, lost)),
                      'nbiot_time_pct': 100 * g.backup_steps.sum() / g.steps.sum(),
                      'switches_per_link_day': g.switches.sum() / g.days.sum(),
                      'lost_total': lost})

def main():
    global BINS, THR, USE_ABS
    ap = argparse.ArgumentParser(); ap.add_argument('--workers', type=int, default=4); a = ap.parse_args()
    print(f'[{NAME}] menghitung paket hilang ...', flush=True)
    BINS, NET = packets()
    THR = {n: float(np.percentile(core.frame(n)[0].rssi, 20)) for n in range(1, 9)}
    USE_ABS = any((b.rssi < ABS_THR).any() for b in BINS.values())
    THS = ['rel_p20'] + (['abs'] if USE_ABS else [])
    lines = [f'Dataset: {NAME} | RES_DIR={os.path.basename(RES)} | threshold absolut {ABS_THR} dBm', '']
    if not USE_ABS: lines += [f'Catatan: RSSI tidak pernah di bawah {ABS_THR} dBm, jadi threshold absolut dilewati.', '']

    # --- paket hilang vs RSSI
    rows = []
    for n, b in BINS.items():
        k = b[b.recv > 0]; th = THR[n]
        def lp(x): return 100 * x.lost.sum() / max(1, x.sent.sum())
        rows.append(dict(link=n, theta_dBm=round(th, 1), packets=int(b.sent.sum()), loss_pct=round(lp(b), 2),
                         loss_pct_rssi_above_theta=round(lp(k[k.rssi >= th]), 2),
                         loss_pct_rssi_below_theta=round(lp(k[k.rssi < th]), 2),
                         loss_pct_rssi_below_abs=round(lp(k[k.rssi < ABS_THR]), 2) if (k.rssi < ABS_THR).any() else np.nan,
                         intervals_all_lost=int((b.recv == 0).sum())))
    L = pd.DataFrame(rows); L.to_csv(f'{OUT}/loss_per_link.csv', index=False)
    NET.to_csv(f'{OUT}/loss_network_level.csv', index=False)
    K = pd.concat([b[b.recv > 0].assign(link=n) for n, b in BINS.items()])
    K['band'] = pd.cut(K.rssi, list(range(-130, -39, 5)))
    V = K.groupby('band', observed=True).agg(intervals=('sent', 'size'), sent=('sent', 'sum'), lost=('lost', 'sum'))
    V['loss_pct'] = 100 * V.lost / V.sent; V.to_csv(f'{OUT}/loss_vs_rssi.csv')
    K['rel'] = pd.cut(K.rssi - K.link.map(THR), [-99, -10, -6, -4, -2, 0, 2, 4, 6, 10, 99])
    R = K.groupby('rel', observed=True).agg(intervals=('sent', 'size'), sent=('sent', 'sum'), lost=('lost', 'sum'))
    R['loss_pct'] = 100 * R.lost / R.sent; R.to_csv(f'{OUT}/loss_vs_rssi_relative_theta.csv')
    pd.set_option('display.width', 220); pd.set_option('display.max_columns', 30)
    lines += ['== Paket hilang per link (seluruh periode)', L.to_string(index=False), '',
              '== Paket hilang level jaringan (paket tidak diterima gateway mana pun)', NET.round(2).to_string(index=False), '',
              '== Paket hilang vs RSSI interval (semua link)', V.round(2).to_string(), '',
              '== Paket hilang vs RSSI relatif terhadap theta', R.round(2).to_string(), '']

    # --- simulasi
    print(f'[{NAME}] simulasi kebijakan ({a.workers} worker) ...', flush=True)
    jobs = [(n, s) for n in range(1, 9) for s in SEEDS]
    with Pool(a.workers) as pool: res = pool.map(task, jobs)
    Q = pd.DataFrame([r for x in res for r in x[0]]); E = pd.DataFrame([r for x in res for r in x[1]])
    if Q.empty: raise SystemExit('Tidak ada prediksi lengkap di ' + RES)
    Q.to_csv(f'{OUT}/policy_runs.csv', index=False); E.to_csv(f'{OUT}/ew_runs.csv', index=False)
    print('seed lengkap per link:', Q.groupby('link').seed.nunique().to_dict())

    keys = ['threshold', 'policy', 'model', 'hyst', 'margin']
    S = Q.groupby(keys + ['part', 'seed']).apply(pooled, include_groups=False).reset_index()
    main_ = S[(S.part == 'all') & (~S.policy.str.endswith('+hyst') | ((S.hyst == HYST_DEFAULT) & (S.margin == 1)))]
    T = main_.groupby(['threshold', 'policy', 'model']).agg(
        protected_pct=('protected_pct', 'mean'), protected_sd=('protected_pct', 'std'),
        nbiot_time_pct=('nbiot_time_pct', 'mean'), switches_per_link_day=('switches_per_link_day', 'mean')).reset_index()
    T['protected_per_nbiot'] = T.protected_pct / T.nbiot_time_pct.replace(0, np.nan)
    T.to_csv(f'{OUT}/policy_summary.csv', index=False)
    for th in THS:
        lines += [f'== Kebijakan, threshold {th} (hysteresis {HYST_DEFAULT} langkah, margin 1 dB), rata-rata 5 seed',
                  T[T.threshold == th].drop(columns='threshold').sort_values('protected_pct', ascending=False).round(2).to_string(index=False), '']

    # --- sensitivitas hysteresis (rata-rata semua model)
    H = S[(S.part == 'all') & S.policy.str.endswith('+hyst')].groupby(['threshold', 'policy', 'hyst', 'margin']).agg(
        protected_pct=('protected_pct', 'mean'), nbiot_time_pct=('nbiot_time_pct', 'mean'),
        switches_per_link_day=('switches_per_link_day', 'mean')).reset_index()
    H.to_csv(f'{OUT}/hysteresis_sensitivity.csv', index=False)
    lines += ['== Sensitivitas hysteresis (Proactive: rata-rata 6 model x 5 seed; Reactive: tanpa forecast)', H.round(2).to_string(index=False), '']

    # --- early warning F1
    F = E.groupby(['threshold', 'part', 'seed', 'model']).apply(f1, include_groups=False).rename('F1').reset_index()
    F1t = F[F.part == 'all'].groupby(['threshold', 'model']).F1.agg(['mean', 'std']).reset_index()
    F1t.to_csv(f'{OUT}/ew_f1.csv', index=False)
    lines += ['== F1 early warning (seluruh periode uji, rata-rata 5 seed)', F1t.round(3).to_string(index=False), '']

    # --- seleksi model: pilih di paruh A (awal periode uji), nilai di paruh B
    sel = []
    hyst_main = S[(S.policy == 'Proactive+hyst') & (S.hyst == HYST_DEFAULT) & (S.margin == 1)]
    for th in THS:
        for s in SEEDS:
            fa = F[(F.threshold == th) & (F.part == 'A') & (F.seed == s)].set_index('model').F1
            ha = hyst_main[(hyst_main.threshold == th) & (hyst_main.part == 'A') & (hyst_main.seed == s)].set_index('model')
            hb = hyst_main[(hyst_main.threshold == th) & (hyst_main.part == 'B') & (hyst_main.seed == s)].set_index('model')
            if fa.empty or hb.empty: continue
            net_a = ha.protected_pct - ha.nbiot_time_pct
            net_b = hb.protected_pct - hb.nbiot_time_pct
            for crit, pick in (('F1', fa.idxmax()), ('net_gain', net_a.idxmax())):
                sel.append(dict(threshold=th, seed=s, criterion=crit, selected=pick,
                                selected_protected_B=hb.protected_pct[pick], selected_nbiot_B=hb.nbiot_time_pct[pick],
                                selected_net_B=net_b[pick], best_on_B=net_b.idxmax(), best_net_B=net_b.max(),
                                hashira_net_B=net_b['HASHIRA-CF'], mean_net_B_all_models=net_b.mean()))
    SEL = pd.DataFrame(sel); SEL.to_csv(f'{OUT}/model_selection.csv', index=False)
    lines += ['== Seleksi model (pilih di paruh awal periode uji, evaluasi di paruh akhir; Proactive+hyst)',
              '   net = % paket terselamatkan - % waktu di NB-IoT', SEL.round(2).to_string(index=False), '']
    open(f'{OUT}/ringkasan_paket.txt', 'w').write('\n'.join(lines))
    print('\n'.join(lines)); print('Selesai ->', OUT)

if __name__ == '__main__':
    main()
