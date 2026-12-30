"""Ablasi HASHIRA-CF + waktu komputasi di perangkat ini (laptop / Raspberry Pi 4).

Untuk tiap node (dan seed), dihitung MAE test untuk:
  persist  : forecast = RSSI saat ini
  full     : HASHIRA-CF lengkap  (g + suku efek tau)
  g_only   : tanpa suku efek tau (hanya koreksi boosted g)
  tau_only : hanya suku efek tau (tanpa g)
alpha dipilih ulang di data validasi untuk setiap versi, sama seperti di paper.

Waktu yang diukur (1 thread, n_jobs=1):
  fit_s    : waktu melatih causal forest + boosted correction untuk satu node
  inf_ms   : median waktu SATU forecast (satu sampel), setelah model dimuat

Pemakaian:
  python build.py                      # sekali saja, membuat data_1h.csv
  python ablasi_waktu.py               # 8 node, seed 42
  python ablasi_waktu.py --seeds 42,43,44,45,46
  python ablasi_waktu.py --nodes 5     # cepat: satu node saja
Hasil: out_ablasi_<nama-perangkat>.csv dan ringkasan di layar.
"""
import argparse, os, platform, socket, sys, time, warnings
import numpy as np, pandas as pd
warnings.filterwarnings('ignore')
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
from config import DATA
if not os.path.exists(os.path.join(HERE, DATA)):          # data belum dibuat: jalankan build.py otomatis
    import subprocess
    print(f'{DATA} belum ada, menjalankan build.py ...', flush=True)
    subprocess.run([sys.executable, os.path.join(HERE, 'build.py')], cwd=HERE, check=True)
import core
from econml.dml import CausalForestDML
from sklearn.ensemble import RandomForestRegressor, HistGradientBoostingRegressor
from sklearn.model_selection import KFold


def device_info():
    cpu = platform.processor() or platform.machine()
    try:
        with open('/proc/cpuinfo') as f:
            for line in f:
                if line.lower().startswith(('model name', 'model\t', 'hardware')):
                    cpu = line.split(':', 1)[1].strip(); break
        with open('/proc/device-tree/model') as f:
            cpu = f.read().strip('\x00\n') + ' / ' + cpu
    except Exception:
        pass
    ram = ''
    try:
        import psutil; ram = f'{psutil.virtual_memory().total/2**30:.1f} GB'
    except Exception:
        try:
            ram = f"{os.sysconf('SC_PAGE_SIZE')*os.sysconf('SC_PHYS_PAGES')/2**30:.1f} GB"
        except Exception:
            pass
    import sklearn, econml
    return dict(host=socket.gethostname(), os=platform.platform(), cpu=cpu, cores=os.cpu_count(), ram=ram,
                python=platform.python_version(), sklearn=sklearn.__version__, econml=econml.__version__)


def run(node, seed):
    tr, va, te, _, xall = core.frame(node)
    T, _ = core.treatments(tr); xc = xall + [e for e in core.ENV if e not in T]
    med = {t: tr[t].median() for t in T}
    Tb = lambda s: np.column_stack([(s[t] > med[t]).astype(float) for t in T])
    pbar = Tb(tr).mean(0)
    Y = lambda s: (s.y_next - s.rssi).values
    t0 = time.perf_counter()
    cf = CausalForestDML(
        model_y=RandomForestRegressor(300, min_samples_leaf=5, random_state=seed, n_jobs=1),
        model_t=RandomForestRegressor(300, min_samples_leaf=5, random_state=seed, n_jobs=1),
        cv=KFold(5, shuffle=False), n_estimators=800, min_samples_leaf=10, honest=True,
        random_state=seed, n_jobs=1)
    cf.fit(Y(tr), Tb(tr), X=tr[xc].values)
    g = HistGradientBoostingRegressor(max_iter=300, learning_rate=0.05, random_state=seed).fit(tr[xc].values, Y(tr))
    fit_s = time.perf_counter() - t0

    def parts(s):
        tau = cf.const_marginal_effect(s[xc].values).reshape(len(s), len(T))
        return g.predict(s[xc].values), ((Tb(s) - pbar) * tau).sum(1)

    gv, ev = parts(va); gt, et = parts(te)
    x1 = te.iloc[[0]]
    for _ in range(5): parts(x1)                      # pemanasan
    ts = []
    for _ in range(100):
        t1 = time.perf_counter(); parts(x1); ts.append(time.perf_counter() - t1)
    inf_ms = 1000 * float(np.median(ts))

    grid = np.round(np.arange(0, 1.0001, 0.05), 2)
    pers_va = np.abs(va.y_next - va.rssi).mean()

    def score(cv, ct):
        m = [np.abs(va.y_next - (va.rssi + a * cv)).mean() for a in grid]
        a = float(grid[int(np.argmin(m))])
        if min(m) >= pers_va: a = 0.0
        return float(np.abs(te.y_next - (te.rssi + a * ct)).mean()), a

    out = dict(node=node, seed=seed, treat='+'.join(T),
               persist=float(np.abs(te.y_next - te.rssi).mean()))
    for k, (cv, ct) in dict(full=(gv + ev, gt + et), g_only=(gv, gt), tau_only=(ev, et)).items():
        out[k], out['alpha_' + k] = score(cv, ct)
    out['fit_s'] = fit_s; out['inf_ms'] = inf_ms
    return out


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--nodes', default='1,2,3,4,5,6,7,8')
    ap.add_argument('--seeds', default='42')
    a = ap.parse_args()
    info = device_info()
    print('Perangkat:', info)
    rows = []
    for s in [int(x) for x in a.seeds.split(',')]:
        for n in [int(x) for x in a.nodes.split(',')]:
            r = run(n, s); rows.append(r)
            print(f"node {n} seed {s}: persist {r['persist']:.3f} | full {r['full']:.3f} | "
                  f"g_only {r['g_only']:.3f} | tau_only {r['tau_only']:.3f} | "
                  f"fit {r['fit_s']:.1f} s | 1 forecast {r['inf_ms']:.1f} ms", flush=True)
    d = pd.DataFrame(rows)
    for k, v in info.items(): d[k] = v
    name = ''.join(c if c.isalnum() else '_' for c in info['host'])
    fn = os.path.join(HERE, f'out_ablasi_{name}.csv'); d.to_csv(fn, index=False)

    m = d.groupby('node')[['persist', 'full', 'g_only', 'tau_only', 'fit_s', 'inf_ms']].mean()
    print('\nRata-rata per node:\n', m.round(3).to_string())
    diff = (m.full - m.g_only).abs().max()
    gain = 100 * (1 - m.full / m.persist)
    print(f"\nSelisih |full - g_only| maksimum : {diff:.4f} dB")
    print(f"Peningkatan full vs persistence  : {gain.min():.0f}-{gain.max():.0f}%")
    print(f"Waktu latih per node             : {d.fit_s.min():.1f}-{d.fit_s.max():.1f} s (median {d.fit_s.median():.1f} s)")
    print(f"Waktu satu forecast              : {d.inf_ms.min():.1f}-{d.inf_ms.max():.1f} ms (median {d.inf_ms.median():.1f} ms)")
    print(f"\nTersimpan: {fn}")
