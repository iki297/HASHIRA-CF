"""Langkah 5: ringkasan tabel dari out_*.csv (jalankan sesudah evalall.py)."""
import os, pandas as pd, numpy as np
try:
    from config import EW_NODES
except ImportError:
    EW_NODES = [1, 2, 3, 4]
H = os.path.join(os.path.dirname(os.path.abspath(__file__)), os.environ.get('OUT_DIR', '.')); rd = lambda f: pd.read_csv(os.path.join(H, f))
pd.set_option('display.width', 200)
A, C, E, Q = rd('out_acc.csv'), rd('out_cmp.csv'), rd('out_ew.csv'), rd('out_pol.csv')
M = A.groupby(['node', 'model']).MAE.mean().unstack(); S = A.groupby(['node', 'model']).MAE.std().unstack()
print(f'== MAE (dB), rata-rata {A.seed.nunique()} seed =='); print(M.round(3).to_string())
mm = M.drop(columns='current'); rk = mm.rank(axis=1)
print('\nPeringkat HASHIRA-CF per node:', rk['HASHIRA-CF'].to_dict())
print('Peringkat rata-rata:', rk.mean().round(2).sort_values().to_dict())
print('Model terbaik per node:', mm.idxmin(axis=1).to_dict())
print('Selisih HASHIRA-CF dari terbaik (dB):', (mm['HASHIRA-CF'] - mm.min(axis=1)).round(3).to_dict())
print('Std MAE maks antar seed (dB):', S.drop(columns='current').max().round(3).to_dict())
print('DM test: menang signifikan', int(((C.p < .05) & (C.dm < 0)).sum()), '| kalah signifikan', int(((C.p < .05) & (C.dm > 0)).sum()), 'dari', len(C))
def f1(d):
    e = d.groupby('model')[['events', 'TP', 'FP', 'FN']].sum() / d.seed.nunique()
    e['Precision'] = e.TP / (e.TP + e.FP); e['Recall'] = e.TP / (e.TP + e.FN); e['F1'] = 2 * e.Precision * e.Recall / (e.Precision + e.Recall)
    return e.round(3).sort_values('F1', ascending=False)
print('\n== Kejadian onset per node =='); print(E[E.model == 'HASHIRA-CF'].groupby('node').events.mean().to_dict())
print(f'\n== Early warning, node {EW_NODES} (pooled) =='); print(f1(E[E.node.isin(EW_NODES)]).to_string())
q = Q[Q.node.isin(EW_NODES)]; g = q.groupby(['policy', 'model'])[['weak', 'unprot', 'unnec', 'switches']].sum() / q.seed.nunique()
g['backup_%'] = q.groupby(['policy', 'model']).backup.mean(); g['unprot_%'] = g.unprot / g.weak * 100
print(f'\n== Simulasi dual-radio, node {EW_NODES} =='); print(g.round(1).to_string())
