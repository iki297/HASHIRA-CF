# Moving-block bootstrap 95% intervals for MAE and for the MAE difference from HASHIRA-CF.
import numpy as np, pandas as pd
def mbb_idx(n,L,B,rng):
    k=int(np.ceil(n/L)); st=rng.integers(0,n-L+1,size=(B,k))
    return (st[:,:,None]+np.arange(L)).reshape(B,-1)[:,:n]
def boot_ci(errs, ref='HASHIRA-CF', L=None, B=5000, seed=0):
    n=len(next(iter(errs.values()))); L=L or max(1,int(round(n**(1/3)))); rng=np.random.default_rng(seed)
    I=mbb_idx(n,L,B,rng); rows=[]
    a_ref=np.abs(errs[ref])
    for k,e in errs.items():
        a=np.abs(e); m=a[I].mean(1); d=(a-a_ref)[I].mean(1)
        rows.append(dict(model=k,MAE=a.mean(),lo=np.percentile(m,2.5),hi=np.percentile(m,97.5),
                         dMAE=(a-a_ref).mean(),dlo=np.percentile(d,2.5),dhi=np.percentile(d,97.5)))
    return pd.DataFrame(rows).sort_values('MAE')
