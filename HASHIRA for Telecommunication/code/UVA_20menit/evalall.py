"""Langkah 4: evaluasi semua hasil di res/ -> out_acc, out_cmp (Diebold-Mariano),
out_ew (early warning), out_pol (simulasi dual-radio), out_thr (threshold per node)."""
import pandas as pd, numpy as np, glob, os, sys
from scipy import stats
import core
from config import HYST
HERE=os.path.dirname(os.path.abspath(__file__)); RES=os.path.join(HERE,os.environ.get('RES_DIR','res'))
OUT=os.path.join(HERE,os.environ.get('OUT_DIR','.')); os.makedirs(OUT,exist_ok=True)
MODELS=['HASHIRA-CF','SVR','RF','LSTM','TCN','Transformer']; SEEDS=[42,43,44,45,46]
HYST_STEPS=int(os.environ.get('HYST',HYST))
def load(n,s):
    P=None
    for f in sorted(glob.glob(f'{RES}/n{n}_s{s}_*.csv')):
        if f.endswith('_info.csv'): continue
        d=pd.read_csv(f)
        P=d if P is None else P.merge(d[[c for c in d.columns if c not in('rssi','y')]],on='t')
    if P is not None and 'SVR' not in P.columns:
        q=load_svr(n)
        if q is not None: P=P.merge(q,on='t')
    return P
def load_svr(n):
    for f in glob.glob(f'{RES}/n{n}_s42_*.csv'):
        if f.endswith('_info.csv'): continue
        d=pd.read_csv(f)
        if 'SVR' in d.columns: return d[['t','SVR']]
def dm(e1,e2):
    d=e1**2-e2**2; n=len(d); dbar=d.mean(); g0=np.var(d)
    s=dbar/np.sqrt(g0/n); s*=np.sqrt((n+1-2+0)/n)   # HLN h=1
    return s, 2*stats.t.sf(abs(s),n-1)
acc=[];cmp=[];ew=[];pol=[]
THR={}
for n in range(1,9):
    tr,va,te,_,_=core.frame(n); th=np.percentile(tr.rssi,20); THR[n]=th
    for s in SEEDS:
        P=load(n,s)
        if P is None or not all(m in P.columns for m in MODELS): continue
        y=P.y.values; cur=P.rssi.values
        for m in MODELS+['current']:
            p=cur if m=='current' else P[m].values
            e=y-p
            acc.append(dict(node=n,seed=s,model=m,MAE=np.abs(e).mean(),RMSE=np.sqrt((e**2).mean()),
                R2=1-(e**2).sum()/((y-y.mean())**2).sum(),MAPE=np.mean(np.abs(e/y))*100))
        eh=y-P['HASHIRA-CF'].values
        for m in MODELS[1:]:
            st,pv=dm(eh,y-P[m].values); cmp.append(dict(node=n,seed=s,model=m,dm=st,p=pv))
        # early warning
        ok=cur>=th; event=ok&(y<th)
        for m in MODELS:
            p=P[m].values; alarm=ok&(p<th)
            tp=(alarm&event).sum(); fp=(alarm&~event).sum(); fn=(~alarm&event).sum()
            ew.append(dict(node=n,seed=s,model=m,events=event.sum(),alarms=alarm.sum(),TP=tp,FP=fp,FN=fn))
        # policy simulation: decision at t for t+1
        for m in ['reactive']+MODELS:
            for hyst in ([False] if m=='reactive' else [False,True]):
                p=None if m=='reactive' else P[m].values
                backup=False; good=0; used=[]
                for i in range(len(y)):
                    if m=='reactive': want=cur[i]<th
                    else:
                        if not hyst: want=(cur[i]<th) or (p[i]<th)
                        else:
                            if backup:
                                good=good+1 if (cur[i]>=th+1 and p[i]>=th+1) else 0
                                want=good<HYST_STEPS
                            else: want=(cur[i]<th) or (p[i]<th)
                            if want and not backup: good=0
                    used.append(want); backup=want
                used=np.array(used); weak=y<th
                sw=int((np.diff(np.r_[False,used].astype(int))!=0).sum())
                pol.append(dict(node=n,seed=s,policy=('Reactive' if m=='reactive' else ('Hyst' if hyst else 'Proactive')),
                    model=m,weak=weak.sum(),unprot=(weak&~used).sum(),unnec=(~weak&used).sum(),backup=used.mean()*100,switches=sw,N=len(y)))
A=pd.DataFrame(acc);C=pd.DataFrame(cmp);E=pd.DataFrame(ew);Q=pd.DataFrame(pol)
for X,f in [(A,'acc'),(C,'cmp'),(E,'ew'),(Q,'pol')]: X.to_csv(os.path.join(OUT,f'out_{f}.csv'),index=False)
pd.Series(THR).to_csv(os.path.join(OUT,'out_thr.csv'))
print('runs',A.groupby('node').seed.nunique().to_dict())
