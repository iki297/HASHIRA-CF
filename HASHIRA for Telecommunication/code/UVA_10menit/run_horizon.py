"""Training forecast multi-langkah untuk semua link x seed.
Pemakaian:  python run_horizon.py --workers 16              (H = 1, 2, 3, seed 42-46)
            python run_horizon.py --H 2 --seeds 42 --workers 8
H = 1 juga dijalankan ulang karena memakai data kausal (lihat core_h.py).
Hasil yang sudah ada dilewati, jadi aman dijalankan ulang kalau terhenti."""
import os, sys, subprocess, itertools
from concurrent.futures import ThreadPoolExecutor
HERE = os.path.dirname(os.path.abspath(__file__))
arg = lambda k, d: sys.argv[sys.argv.index(k) + 1] if k in sys.argv else d
HS = [int(x) for x in arg('--H', '1,2,3').split(',')]
SEEDS = [int(x) for x in arg('--seeds', '42,43,44,45,46').split(',')]
W = int(arg('--workers', '4'))
MODELS = 'HASHIRA-CF,RF,TCN,Transformer'
tag = MODELS.replace('-', '').replace(',', '_')
jobs = [(h, n, s) for h, s, n in itertools.product(HS, SEEDS, range(1, 9))
        if not os.path.exists(os.path.join(HERE, f'res_h{h}', f'n{n}_s{s}_{tag}.csv'))]
subprocess.run([sys.executable, '-c', 'import core_h'], cwd=HERE, check=True)   # buat data kausal sekali
print(f'{len(jobs)} job, {W} proses paralel', flush=True)
env = dict(os.environ, OMP_NUM_THREADS='1', MKL_NUM_THREADS='1')
def run(j):
    h, n, s = j
    r = subprocess.run([sys.executable, os.path.join(HERE, 'core_h.py'), str(h), str(n), str(s), MODELS],
                       cwd=HERE, env=env, capture_output=True, text=True)
    print(f'H={h}', r.stdout.strip() or r.stderr[-500:], flush=True)
with ThreadPoolExecutor(W) as ex: list(ex.map(run, jobs))
print('selesai')
