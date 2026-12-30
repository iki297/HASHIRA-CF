"""Langkah 3: jalankan semua kombinasi node (1-8) x seed (42-46).
Pemakaian:  python run_all.py                    (2 proses paralel, seed 42-46)
            python run_all.py --workers 4
            python run_all.py --seeds 42           (hanya seed 42; bisa juga --seeds 42,43)
Hasil yang sudah ada di res/ dilewati, jadi aman dijalankan ulang kalau terhenti."""
import os, sys, subprocess, itertools
from concurrent.futures import ThreadPoolExecutor
HERE = os.path.dirname(os.path.abspath(__file__))
SEEDS = [int(x) for x in sys.argv[sys.argv.index('--seeds') + 1].split(',')] if '--seeds' in sys.argv else [42, 43, 44, 45, 46]
W = int(sys.argv[sys.argv.index('--workers') + 1]) if '--workers' in sys.argv else 2
jobs = []
for s, n in itertools.product(SEEDS, range(1, 9)):
    models = 'HASHIRA-CF,RF,LSTM,TCN,Transformer' + (',SVR' if s == 42 else '')  # SVR deterministik: cukup seed 42
    tag = models.replace('-', '').replace(',', '_')
    if not os.path.exists(os.path.join(HERE, 'res', f'n{n}_s{s}_{tag}.csv')): jobs.append((n, s, models))
print(f'{len(jobs)} job, {W} proses paralel')
env = dict(os.environ, OMP_NUM_THREADS='1', MKL_NUM_THREADS='1')
def run(j):
    n, s, m = j
    r = subprocess.run([sys.executable, os.path.join(HERE, 'core.py'), str(n), str(s), m], cwd=HERE, env=env, capture_output=True, text=True)
    print(r.stdout.strip() or r.stderr[-500:], flush=True)
with ThreadPoolExecutor(W) as ex: list(ex.map(run, jobs))
print('selesai')
