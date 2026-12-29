# a-MAPE (Nuha et al., a = 1) for the December live test (Table 6), the JMA station data
# and the AGC compartments (Supplementary Table S11); AGC needs agc_results.pkl from agc_run.py.
# a-MAPE = 100/n * sum(|y - yhat| / (|y| + a)). JMA needs fair_jma.py and run_jma_extra.py first.
import os, pickle, numpy as np, pandas as pd
def amape(y, f, a=1.0):
    y, f = np.asarray(y, float), np.asarray(f, float); m = ~np.isnan(f)
    return 100.0 * np.mean(np.abs(y[m] - f[m]) / (np.abs(y[m]) + a))
def mae(y, f):
    y, f = np.asarray(y, float), np.asarray(f, float); m = ~np.isnan(f); return np.mean(np.abs(y[m] - f[m]))
rows = []
L = pd.read_csv('../../data/december/live_eval_december_88h.csv')
for k in ['HASHIRA-CF', 'LSTM', 'ARIMA', 'Ridge', 'Linear regression', 'Persistence', 'ETS', 'LinearDML', 'T-Learner', 'Drift',
          'Random forest', 'Gradient boosting', 'Seasonal persistence', 'DR-Learner']:
    rows.append(('Live (Dec)', k, mae(L.act, L[k]), amape(L.act, L[k])))
if os.path.exists('fair_jma.csv') and os.path.exists('jma_extra.csv'):
    F = pd.read_csv('fair_jma.csv'); E = pd.read_csv('jma_extra.csv'); y = F.actual.values; assert np.allclose(E.actual, y)
    P = {'HASHIRA-CF': F['HASHIRA-CF'], 'Linear DML': F.lineardml, 'T-learner': F.tlearner, 'DR-learner': F.drlearner, 'Drift': F.Drift,
         'Linear regression': F['linear[X+T]'], 'Ridge regression': F['ridge[X+T]'], 'Random forest': F['rf[X+T]'], 'Gradient boosting': F['gb[X+T]'],
         'Persistence': E.Persistence, 'Seasonal persistence': E['Seasonal persistence'], 'ARIMA': E.ARIMA, 'ETS': E.ETS, 'LSTM': E.LSTM}
    for k, v in P.items(): rows.append(('JMA', k, mae(y, v), amape(y, v)))
    print('JMA mean RH %.1f, range %.0f-%.0f' % (y.mean(), y.min(), y.max()))
if os.path.exists('agc_results.pkl'):
    R = pickle.load(open('agc_results.pkl', 'rb')); names = [k for k in next(iter(R.values()))['P'] if not k.endswith('_seeds') and k != 'GRU']
    for k in names:
        rows.append(('AGC', k, np.mean([mae(r['y'], r['P'][k]) for r in R.values()]), np.mean([amape(r['y'], r['P'][k]) for r in R.values()])))
    print('AGC mean RH %.1f' % np.mean([r['y'].mean() for r in R.values()]))
T = pd.DataFrame(rows, columns=['dataset', 'model', 'MAE', 'aMAPE'])
for ds, g in T.groupby('dataset', sort=False):
    g = g.sort_values('MAE'); g['rank_MAE'] = range(1, len(g) + 1); g['rank_aMAPE'] = g.aMAPE.rank().astype(int)
    print(ds); print(g.round(3).to_string(index=False))
T.to_csv('amape_tables.csv', index=False)
