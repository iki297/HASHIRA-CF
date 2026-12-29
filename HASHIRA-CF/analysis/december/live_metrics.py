"""December live test: accuracy by regime and Diebold-Mariano tests.

Usage (from this folder):
  python live_metrics.py ../../data/december/20261218_telemetry_with_all_predictions.csv \
         "2026-12-10 01:00" "2026-12-15 01:00" [out.csv]
Pairs each live forecast (last value issued before the target hour) with the
observed hourly mean; hours with fewer than 30 readings in the target or the
preceding hour are excluded. Reproduces the 88 evaluated hours of the article.
Regimes (Table 4, Table S9) group the hours by the most recent observed change
|H(t)-H(t-1)|, known when the forecast is issued, as for the AGC and JMA data;
hours without an observed H(t-1) are left out of the regimes.
"""
import sys,pandas as pd,numpy as np
from scipy import stats
f,t0,t1=sys.argv[1],pd.Timestamp(sys.argv[2]),pd.Timestamp(sys.argv[3])
names={'hum_pred_1h':'HASHIRA-CF','hum_pred_arima':'ARIMA','hum_pred_naive':'Persistence','hum_pred_ets':'ETS','hum_pred_lstm':'LSTM',
'hum_pred_snaive':'Seasonal persistence','hum_pred_drift':'Drift','hum_pred_lr':'Linear regression','hum_pred_ridge':'Ridge',
'hum_pred_rf':'Random forest','hum_pred_gb':'Gradient boosting','hum_pred_lineardml':'LinearDML','hum_pred_drlearner':'DR-Learner','hum_pred_tlearner':'T-Learner'}
d=pd.read_csv(f); d['ts']=pd.to_datetime(d.timestamp,format='mixed')
r=d[d.Humidity.notna()&(d.BarPressure>0)&d.Temperature.between(0,60)]
h=r.set_index('ts').Humidity.resample('1h').mean(); n=r.set_index('ts').Humidity.resample('1h').count()
p=d[d[list(names)].notna().any(axis=1)].copy(); p['tt']=p.ts.dt.floor('h'); p=p.groupby('tt')[list(names)].last()
df=p.join(h.rename('act')).join(n.rename('n')).join(h.shift(1).rename('prev')).join(n.shift(1).rename('nprev')).join(h.shift(2).rename('prev2'))
df=df[(df.index>=t0)&(df.index<=t1)&(df.n>=30)&(df.nprev>=30)].dropna(subset=['act','prev']+list(names)).rename(columns=names)
dh=(df.prev-df.prev2).abs()  # most recent observed change |H(t)-H(t-1)|
E={k:(df[k]-df.act).abs() for k in names.values()}
def dm(e1,e2,L=4):
    x=(e1-e2).values; N=len(x); m=x.mean(); y=x-m
    g=[np.sum(y[k:]*y[:N-k])/N for k in range(L+1)]; v=g[0]+2*sum((1-k/(L+1))*g[k] for k in range(1,L+1))
    return 2*(1-stats.norm.cdf(abs(m/np.sqrt(v/N))))
regs=[('All',df.act.notna()),('<2 pp',dh<2),('>=2 pp',dh>=2),('>=5 pp',dh>=5)]
T=pd.DataFrame({k:[E[k][m].mean() for _,m in regs] for k in E},index=[a for a,_ in regs]).T.sort_values('All')
T['RMSE']=[np.sqrt((E[k]**2).mean()) for k in T.index]
for reg,m in [('All',df.act.notna()),('<2 pp',dh<2),('>=2 pp',dh>=2)]:
    ps={k:dm(E['HASHIRA-CF'][m],E[k][m]) for k in E if k!='HASHIRA-CF'}; ks=sorted(ps,key=ps.get); run=0; adj={}
    for i,k in enumerate(ks): run=max(run,min(1,(len(ks)-i)*ps[k])); adj[k]=run
    sign={k:('+' if E[k][m].mean()<E['HASHIRA-CF'][m].mean() else '-') for k in ks}
    T['p_'+reg]=pd.Series({k:f"{adj[k]:.3f}{sign[k]}" for k in ks})
print(f'window {df.index.min()} -> {df.index.max()} n={len(df)}; regimes by |H(t)-H(t-1)|: <2:{(dh<2).sum()} >=2:{(dh>=2).sum()} >=5:{(dh>=5).sum()} (no H(t-1): {dh.isna().sum()})')
print(T.round(3).to_string())
df.drop(columns='prev2').to_csv(sys.argv[4] if len(sys.argv)>4 else 'live_eval_hourly.csv')
