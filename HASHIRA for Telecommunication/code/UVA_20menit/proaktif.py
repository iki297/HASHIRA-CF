"""Algoritma pemilihan jaringan proaktif dengan latency aktivasi jaringan cadangan.

Simulasi (per interval STEP):
  * Node memakai LoRaWAN; jaringan cadangan (seluler) diasumsikan selalu berhasil mengirim.
  * Permintaan pindah r(i) diputuskan di akhir interval i. Jaringan cadangan baru aktif di interval j
    kalau permintaan sudah menyala terus selama L interval (r(j-L) ... r(j-1)); kembali ke LoRaWAN langsung.
  * Paket LoRaWAN yang hilang saat jaringan cadangan aktif dihitung terselamatkan.
Varian algoritma (semua dengan hysteresis: kembali hanya setelah kondisi baik selama k interval):
  Reactive       : RSSI terakhir < theta ATAU tidak ada paket diterima di interval ini
  Proactive-<m>  : kondisi Reactive ATAU forecast RSSI L langkah ke depan (model m) < theta
  Proactive-sel  : model + parameter dipilih di paruh awal periode uji (prosedur seleksi per deployment)
  Classifier     : tidak ada paket diterima ATAU peluang paket hilang di t+L (gradient boosting) >= tau
Perbandingan adil: tiap varian disetel dengan grid parameter yang sama (offset theta, hysteresis, tau);
dibandingkan % paket terselamatkan terbaik pada waktu jaringan cadangan yang sama (budget).
Seleksi model: model dipilih di paruh awal periode uji, dinilai di paruh akhir.

Pemakaian (folder UVA_10menit / UVA_20menit, setelah run_horizon.py untuk H = 1, 2, 3):
    python proaktif.py --workers 8
Hasil: hasil_proaktif/ringkasan_proaktif.txt + CSV."""
import os, sys, glob, argparse
from multiprocessing import Pool
import numpy as np, pandas as pd
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import config, core, core_h
from paket_hilang import packets
from sklearn.ensemble import HistGradientBoostingClassifier

STEP = config.STEP; DT = pd.Timedelta(STEP)
LS = [1, 2, 3]
MODELS = os.environ.get('MODELS', 'HASHIRA-CF,RF,TCN,Transformer').split(',')
SEEDS = [int(x) for x in os.environ.get('SEEDS', '42,43,44,45,46').split(',')]
OFFSETS = [-4, -2, 0, 2, 4, 6]                      # dB terhadap theta (persentil ke-20 training)
HYST = [(0, 0), (1, 0), (2, 1), (3, 2), (6, 3)]     # (interval, margin dB); (0,0) = tanpa hysteresis
CLS_FRAC = [0.02, 0.05, 0.1, 0.15, 0.2, 0.25, 0.3, 0.4]   # bagian interval dengan skor tertinggi
BUDGETS = [10, 15, 20, 25, 30, 40]                      # % waktu jaringan cadangan
OUT = os.path.join(HERE, os.environ.get('OUT_DIR', 'hasil_proaktif')); os.makedirs(OUT, exist_ok=True)


def requests(bad, ok, k):
    """bad: kondisi minta pindah; ok: kondisi baik untuk kembali; k: lama hysteresis (0 = langsung)."""
    r = np.zeros(len(bad), bool); state = False; good = 0
    for i in range(len(bad)):
        if state and k > 0:
            good = good + 1 if ok[i] else 0
            state = good < k
        else:
            state = bool(bad[i]); good = 0
        r[i] = state
    return r

def active(r, L):
    """Jaringan cadangan aktif di j jika r menyala terus pada j-L .. j-1."""
    s = pd.Series(r.astype(float)).rolling(L).min().shift(1).fillna(0).values
    return s == 1

def load_pred(dirname, n, s):
    for f in sorted(glob.glob(f'{HERE}/{dirname}/n{n}_s{s}_*.csv')):
        if f.endswith('_info.csv'): continue
        d = pd.read_csv(f, parse_dates=['t'])
        if all(m in d.columns for m in MODELS): return d.set_index('t')
    return None

def classifier_scores(n, L, seed, lostflag):
    fr = core_h.make_frame(L); tr, va, te, _, xall = fr(n); X = xall + core.ENV
    feat = fr.features; t0 = te.index.min()
    trn = feat[feat.index < t0]; tst = feat[feat.index >= t0]
    y = lostflag.reindex(trn.index + L * DT).values; m = ~np.isnan(y)
    clf = HistGradientBoostingClassifier(max_iter=300, learning_rate=0.05, random_state=seed)
    clf.fit(trn[X].values[m], y[m].astype(int))
    return pd.Series(clf.predict_proba(tst[X].values)[:, 1], index=tst.index)

def task(args):
    n, s = args
    b = BINS[n]; th0 = THR[n]
    P1 = load_pred('res_h1', n, s)
    if P1 is None: return []
    tl = b.loc[P1.index.min(): P1.index.max() + DT]
    T = len(tl); half = np.arange(T) >= T // 2
    cur = core_h.CAUSAL[f'RSSI_{n:02d}'].reindex(tl.index).values    # RSSI terakhir yang diketahui (kausal)
    rxmiss = tl.recv.values == 0                                       # tidak ada paket diterima di interval ini
    lost = tl.lost.values
    days = (tl.index[-1] - tl.index[0]).total_seconds() / 86400
    lostflag = (b.lost > 0).astype(float)
    rows = []
    def record(fam, model, L, cfg, act):
        for part, mask in (('A', ~half), ('B', half), ('all', np.ones(T, bool))):
            a = act[mask]
            rows.append(dict(link=n, seed=s, family=fam, model=model, L=L, cfg=cfg, part=part,
                             lost=int(lost[mask].sum()), unprot=int(lost[mask][~a].sum()),
                             backup=int(a.sum()), steps=int(mask.sum()),
                             switches=int((np.diff(a.astype(int)) != 0).sum()), days=days * mask.mean()))
    for L in LS:
        PL = load_pred(f'res_h{L}', n, s)
        for off in OFFSETS:
            th = th0 + off
            for k, mg in HYST:
                cfg = f'off{off}_k{k}_m{mg}'
                if s == SEEDS[0]:                        # reaktif tidak bergantung seed
                    r = requests((cur < th) | rxmiss, (cur >= th + mg) & ~rxmiss, k)
                    record('Reactive', 'none', L, cfg, active(r, L))
                if PL is None: continue
                for m in MODELS:
                    p = PL[m].reindex(tl.index).ffill().values
                    r = requests((cur < th) | rxmiss | (p < th), (cur >= th + mg) & ~rxmiss & (p >= th + mg), k)
                    record('Proactive', m, L, cfg, active(r, L))
        q = classifier_scores(n, L, s, lostflag).reindex(tl.index).ffill().fillna(0).values
        for frac in CLS_FRAC:                            # tau = kuantil skor, supaya kurva mencakup semua budget
            tau = np.quantile(q, 1 - frac)
            for k, _ in HYST:
                r = requests((q >= tau) | rxmiss, (q < tau) & ~rxmiss, k)
                record('Classifier', 'HGB', L, f'q{frac}_k{k}', active(r, L))
    return rows

def pool_links(Q):
    g = Q.groupby(['seed', 'family', 'model', 'L', 'cfg', 'part'])[['lost', 'unprot', 'backup', 'steps', 'switches', 'days']].sum()
    g['protected'] = 100 * (1 - g.unprot / g.lost); g['backup_pct'] = 100 * g.backup / g.steps
    g['sw_day'] = g.switches / g.days
    return g.reset_index()

def frontier(G):
    """Untuk tiap kurva (seed, family, model, L, part): % paket terselamatkan maksimum
    dengan waktu cadangan <= budget (semua varian mendapat penyetelan parameter yang sama)."""
    out = []
    for key, g in G.groupby(['seed', 'family', 'model', 'L', 'part']):
        for bud in BUDGETS:
            c = g[g.backup_pct <= bud]
            out.append(dict(zip(['seed', 'family', 'model', 'L', 'part'], key), budget=bud,
                            protected=c.protected.max() if len(c) else np.nan,
                            cfg=c.loc[c.protected.idxmax(), 'cfg'] if len(c) else ''))
    return pd.DataFrame(out)

def selection(F):
    """Prosedur seleksi model: pilih model dengan rata-rata frontier terbaik di paruh A, nilai di paruh B."""
    P = F[F.family == 'Proactive']; out = []
    for (s, L), g in P.groupby(['seed', 'L']):
        a = g[g.part == 'A'].groupby('model').protected.mean(); b = g[g.part == 'B'].groupby('model').protected.mean()
        if a.dropna().empty or b.dropna().empty: continue
        pick = a.idxmax()
        out.append(dict(seed=s, L=L, selected=pick, sel_B=b[pick], best_B=b.max(), best_model_B=b.idxmax(),
                        hashira_B=b.get('HASHIRA-CF', np.nan), mean_B=b.mean()))
    return pd.DataFrame(out)

def main():
    global BINS, THR
    ap = argparse.ArgumentParser(); ap.add_argument('--workers', type=int, default=4); a = ap.parse_args()
    print('[proaktif] paket hilang ...', flush=True)
    BINS, _ = packets()
    THR = {n: float(np.percentile(core_h.make_frame(1)(n)[0].rssi, 20)) for n in range(1, 9)}
    miss = [L for L in LS if not glob.glob(f'{HERE}/res_h{L}/*.csv')]
    if miss: print('PERINGATAN: belum ada forecast untuk L =', miss, '-> hanya Reactive dan Classifier', flush=True)
    print('[proaktif] simulasi ...', flush=True)
    with Pool(a.workers) as pool: res = pool.map(task, [(n, s) for n in range(1, 9) for s in SEEDS])
    Q = pd.DataFrame([r for x in res for r in x])
    G = pool_links(Q); G.to_csv(f'{OUT}/curve_points.csv', index=False)
    R = G[G.family == 'Reactive']                                   # reaktif dihitung sekali: salin ke semua seed
    G = pd.concat([G[G.family != 'Reactive']] + [R.assign(seed=x) for x in SEEDS])
    F = frontier(G); F.to_csv(f'{OUT}/frontier.csv', index=False)
    M = selection(F); M.to_csv(f'{OUT}/model_selection.csv', index=False)
    pd.set_option('display.width', 220); pd.set_option('display.max_columns', 40)
    lines = [f'Dataset UVA {STEP} | latency aktivasi L = {LS} interval',
             'Nilai = % paket hilang yang terselamatkan dengan waktu jaringan cadangan <= budget (%),',
             'parameter terbaik tiap varian pada seluruh periode uji, rata-rata 5 seed.', '']
    X = F[F.part == 'all']
    for L in LS:
        x = X[X.L == L].groupby(['family', 'model', 'budget']).protected.mean().unstack('budget')
        if x.empty: continue
        lines += [f'== L = {L} ({L} x {STEP})', x.round(1).to_string(), '',
                  f'-- selisih terhadap Reactive (poin), L = {L}', (x - x.loc[('Reactive', 'none')]).round(2).to_string(), '']
    sw = G[(G.part == 'all')].groupby(['family', 'model', 'L']).sw_day.median().unstack('L')
    lines += ['== Median switch per hari (semua link digabung) di seluruh konfigurasi', sw.round(2).to_string(), '']
    if not M.empty:
        lines += ['== Seleksi model: dipilih di paruh A (rata-rata frontier), dinilai di paruh B',
                  M.round(2).to_string(index=False), '']
    open(f'{OUT}/ringkasan_proaktif.txt', 'w').write('\n'.join(lines)); print('\n'.join(lines)); print('Selesai ->', OUT)

if __name__ == '__main__':
    main()
