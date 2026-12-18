"""Table 6 of the article: MAE, R2, block-bootstrap CI of the MAE difference
and Holm-adjusted Diebold-Mariano p-values for the December live test.
Usage: python live_table.py [../../data/december/live_eval_december_88h.csv]
"""
import sys
import pandas as pd,numpy as np
from scipy import stats
df=pd.read_csv(sys.argv[1] if len(sys.argv)>1 else '../../data/december/live_eval_december_88h.csv',index_col=0,parse_dates=True)
models=['HASHIRA-CF','ARIMA','Persistence','ETS','LSTM','Seasonal persistence','Drift','Linear regression','Ridge','Random forest','Gradient boosting','LinearDML','DR-Learner','T-Learner']
y=df.act.values; E={k:np.abs(df[k].values-y) for k in models}
def dm(a,b,L=4):
    x=a-b;N=len(x);m=x.mean();z=x-m;g=[np.sum(z[k:]*z[:N-k])/N for k in range(L+1)];v=g[0]+2*sum((1-k/(L+1))*g[k] for k in range(1,L+1))
    t=m/np.sqrt(v/N); return 2*(1-stats.t.cdf(abs(t),N-1))
ps={k:dm(E['HASHIRA-CF'],E[k]) for k in models[1:]}; ks=sorted(ps,key=ps.get); run=0; adj={}
for i,k in enumerate(ks): run=max(run,min(1,(len(ks)-i)*ps[k])); adj[k]=run
rng=np.random.default_rng(0); n=len(y); L=int(round(n**(1/3))); nb=int(np.ceil(n/L))
def boot(d):
    out=[]
    for _ in range(5000):
        st=rng.integers(0,n-L+1,nb); idx=np.concatenate([np.arange(s,s+L) for s in st])[:n]; out.append(d[idx].mean())
    return np.percentile(out,[2.5,97.5])
rows=[]
for k in models:
    mae=E[k].mean(); r2=1-np.sum((df[k].values-y)**2)/np.sum((y-y.mean())**2)
    if k=='HASHIRA-CF': rows.append((k,mae,r2,None,None,None)); continue
    d=E[k]-E['HASHIRA-CF']; lo,hi=boot(d); rows.append((k,mae,r2,d.mean(),(lo,hi),adj[k]))
for r in sorted(rows,key=lambda r:r[1]):
    print(f"{r[0]:22s} {r[1]:.3f} {r[2]:.3f}", '' if r[3] is None else f"{r[3]:+.3f} [{r[4][0]:+.3f},{r[4][1]:+.3f}] p={r[5]:.3f}")
print('L',L,'n',n,'MSE signed HASHIRA',(df['HASHIRA-CF']-df.act).mean())
for k in models: 
    c=((df[k]<=0.0)|(df[k]>=100.0)).sum()
    if c: print('clipped',k,c)
