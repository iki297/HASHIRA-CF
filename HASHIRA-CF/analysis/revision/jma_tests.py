# JMA results (Table 5 and the JMA columns of Table 4): MAE, RMSE, MASE, R2,
# Holm-adjusted Diebold-Mariano (Newey-West, 4 lags), Wilcoxon, block-bootstrap
# intervals, and MAE by regime of the most recent observed change.
import numpy as np, pandas as pd
from scipy import stats
from boot import boot_ci
def dm(e1,e2,L=4):
    d=np.abs(e1)-np.abs(e2); n=len(d); m=d.mean(); dc=d-m; v=(dc**2).mean()
    for k in range(1,L+1): v+=2*(1-k/(L+1))*(dc[k:]*dc[:-k]).mean()
    return 2*stats.t.sf(abs(m/np.sqrt(v/n)),n-1), m
def holm(p):
    p=np.asarray(p); o=np.argsort(p); m=len(p); a=np.empty(m); r=0
    for i,j in enumerate(o): r=max(r,(m-i)*p[j]); a[j]=min(1,r)
    return a
F=pd.read_csv('fair_jma.csv',parse_dates=['timestamp']); E=pd.read_csv('jma_extra.csv'); y=F.actual.values; assert np.allclose(E.actual,y)
s=float(open('s_jma.txt').read())
P={'HASHIRA-CF':F['HASHIRA-CF'],'Linear DML':F.lineardml,'T-learner':F.tlearner,'DR-learner':F.drlearner,'Drift':F.Drift,
   'Linear regression':F['linear[X+T]'],'Ridge regression':F['ridge[X+T]'],'Random forest':F['rf[X+T]'],'Gradient boosting':F['gb[X+T]'],
   'Persistence':E.Persistence,'Seasonal persistence':E['Seasonal persistence'],'ARIMA':E.ARIMA,'ETS':E.ETS,'LSTM':E.LSTM}
P={k:np.asarray(v,float) for k,v in P.items()}
eH=P['HASHIRA-CF']-y; ks=[k for k in P if k!='HASHIRA-CF']
res={k:dm(eH,P[k]-y) for k in ks}; ph=dict(zip(ks,holm([res[k][0] for k in ks])))
for k in sorted(P,key=lambda k:np.abs(P[k]-y).mean()):
    e=P[k]-y; mae=np.abs(e).mean()
    w='' if k=='HASHIRA-CF' else f" W {stats.wilcoxon(np.abs(eH),np.abs(e)).pvalue:.3g}"
    print(f"  {k:20s} MAE {mae:6.3f} RMSE {np.sqrt((e**2).mean()):6.3f} MASE {mae/s:6.3f} R2 {1-(e**2).sum()/((y-y.mean())**2).sum():6.3f} pHolm {ph.get(k,np.nan):.3g}{w}")
print('LSTM per-seed',np.round([np.abs(E[f'LSTM_s{i}']-y).mean() for i in range(3)],3))
B=boot_ci({k:P[k]-y for k in P},L=int(round(len(y)**(1/3))))
print(B.round(3).to_string(index=False))
# regimes by the most recent observed change |H(t)-H(t-1)|
Ht=pd.Series(F.H_t.values,index=F.timestamp); prev=np.abs(Ht.values-Ht.reindex(F.timestamp-pd.Timedelta(hours=1)).values)
for g,m in [('<2',prev<2),('>=2',prev>=2),('>=5',prev>=5)]:
    ps={k:dm(eH[m],(P[k]-y)[m])[0] for k in ks}; hh=dict(zip(ks,holm(list(ps.values()))))
    print(f'== regime {g} pp, n={int(m.sum())}')
    for k in sorted(P,key=lambda k:np.abs(P[k]-y)[m].mean()):
        print(f"  {k:20s} MAE {np.abs(P[k]-y)[m].mean():6.3f}  pHolm {hh.get(k,np.nan):.3g}")
