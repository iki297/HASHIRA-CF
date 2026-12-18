# AGC treatment-threshold sensitivity (Table 7): binary thresholds at the 30th-70th
# training percentiles and a continuous-treatment variant, per compartment.
import glob, numpy as np, pandas as pd
from agc_run import load, features, hcf, FILES, comp_key
VARS=[('binary',30),('binary',40),('binary',50),('binary',60),('binary',70),('continuous',None)]
rows=[]
for f in FILES:
    key=comp_key(f); h=load(f); D=features(h)
    T=h.Tair; Hh=h.Rhair; Y=Hh.shift(-1)-Hh
    m=(D.notna().all(axis=1)&T.notna()&Y.notna()).to_numpy()
    idx=np.where(m)[0]; n=len(idx); sp=int(0.8*n); sv=int(0.8*sp)
    Xall=D.to_numpy(float); Tall=T.to_numpy(float); Hall=Hh.to_numpy(float); Yall=Y.to_numpy(float)
    tr=idx[:sv]; te=idx[sp:]
    r=np.array([abs(np.corrcoef(Xall[tr,j],Tall[tr])[0,1]) if np.std(Xall[tr,j])>0 else 0 for j in range(Xall.shape[1])])
    X=Xall[:,np.where(r<0.93)[0]]; y=Hall[te]+Yall[te]
    for mode,pct in VARS:
        p,thr,ate,sh=hcf(X[tr],Tall[tr],Yall[tr],X[te],Tall[te],Hall[te],mode,pct or 50)
        rows.append(dict(comp=key,variant=f'{mode}{pct or ""}',thr=thr,ate=ate,share=sh,MAE=np.mean(np.abs(p-y))))
        print(rows[-1],flush=True)
    pd.DataFrame(rows).to_csv('agc_sens.csv',index=False)
