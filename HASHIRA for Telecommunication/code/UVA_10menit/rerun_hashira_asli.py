"""Jalankan ulang HANYA HASHIRA-CF dengan formulasi asli (paper kelembapan), lalu gabungkan
dengan hasil baseline yang sudah ada di res/ (SVR, RF, LSTM, TCN, Transformer tidak dilatih ulang).
Hasil disimpan di res_asli/, folder res/ yang lama tidak diubah.

Pemakaian (di dalam folder UVA_10menit atau UVA_20menit):
    python rerun_hashira_asli.py --workers 20
    RES_DIR=res_asli OUT_DIR=hasil_asli python evalall.py
    OUT_DIR=hasil_asli python summary.py > ringkasan_asli.txt
"""
import os, sys, glob, subprocess
from concurrent.futures import ThreadPoolExecutor
HERE = os.path.dirname(os.path.abspath(__file__))
SRC, DST = os.path.join(HERE, 'res'), os.path.join(HERE, 'res_asli')

if '--one' in sys.argv:                                   # mode internal: satu file hasil
    import pandas as pd, numpy as np
    sys.path.insert(0, HERE); import core
    from hashira_asli import hashira_asli
    f = sys.argv[sys.argv.index('--one') + 1]; b = os.path.basename(f)
    n, s = int(b.split('_')[0][1:]), int(b.split('_')[1][1:])
    tr, va, te, _, xall = core.frame(n)
    p, info = hashira_asli(tr, va, te, xall, s)
    d = pd.read_csv(f); assert len(d) == len(p), 'jumlah baris test berbeda'
    d['HASHIRA-CF'] = p; d.to_csv(os.path.join(DST, b), index=False)
    fi = f.replace('.csv', '_info.csv')
    if os.path.exists(fi):
        i = pd.read_csv(fi, index_col=0, dtype=str).iloc[:, 0].to_dict()
        i = {k: v for k, v in i.items() if not k.startswith(('tau_', 'thr_', 'alpha', 'treat'))}
        i.update(info); pd.Series(i, dtype=object).to_csv(os.path.join(DST, b.replace('.csv', '_info.csv')))
    print(n, s, 'HASHIRA-CF asli MAE', round(float(np.abs(d.y - p).mean()), 4), flush=True); sys.exit()

W = int(sys.argv[sys.argv.index('--workers') + 1]) if '--workers' in sys.argv else 4
files = sorted(f for f in glob.glob(os.path.join(SRC, 'n*_s*_*.csv')) if not f.endswith('_info.csv'))
if not files: sys.exit('res/ kosong: jalankan run_all.py dulu')
os.makedirs(DST, exist_ok=True)
todo = [f for f in files if not os.path.exists(os.path.join(DST, os.path.basename(f)))]
print(f'{len(files)} file hasil, {len(todo)} belum diproses, {W} proses paralel', flush=True)
env = dict(os.environ, OMP_NUM_THREADS='1', MKL_NUM_THREADS='1')
def run(f):
    r = subprocess.run([sys.executable, os.path.abspath(__file__), '--one', f], cwd=HERE, env=env, capture_output=True, text=True)
    print(r.stdout.strip() or r.stderr[-800:], flush=True)
with ThreadPoolExecutor(W) as ex: list(ex.map(run, todo))
print('selesai')
