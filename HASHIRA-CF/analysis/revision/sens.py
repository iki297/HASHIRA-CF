# HASHIRA-CF as a function (binary treatment at a training percentile, or continuous
# treatment), used by the AGC runs and the treatment-threshold sensitivity (R1.1).
import sys, warnings, pickle, numpy as np, pandas as pd, importlib
warnings.filterwarnings('ignore'); sys.argv=['x']; sys.path.insert(0,'.'); sys.path.insert(0,'..')
from econml.dml import CausalForestDML
from sklearn.ensemble import RandomForestRegressor, RandomForestClassifier, HistGradientBoostingRegressor
from sklearn.model_selection import TimeSeriesSplit
import crfmod as M
SEED=42
def hp(n):
    if n<500: return 10,800,600,12,min(5,max(2,n//40))
    if n<3000: return 20,1500,600,12,min(5,max(2,n//40))
    return max(30,n//300),300,200,10,min(3,min(5,max(2,n//40)))
def hcf(Xtr,Ttr,Ytr,Xte,Tte,Hte,mode,pct=50,seed=SEED):
    ml,ncf,nb,md,ns=hp(len(Xtr))
    if mode=='binary':
        thr=np.percentile(Ttr,pct); Ttr_=(Ttr>=thr).astype(int); Tte_=(Tte>=thr).astype(int)
        cv=M.build_treatment_cv(Ttr_,max_splits=ns); mt=RandomForestClassifier(n_estimators=nb,min_samples_leaf=ml,random_state=seed+1,n_jobs=-1,max_depth=md)
        ref=Ttr_.mean(); disc=True
    else:
        thr=np.nan; Ttr_=Ttr; Tte_=Tte; cv=TimeSeriesSplit(n_splits=ns)
        mt=RandomForestRegressor(n_estimators=nb,min_samples_leaf=ml,random_state=seed+1,n_jobs=-1,max_depth=md); ref=Ttr.mean(); disc=False
    cf=CausalForestDML(model_y=RandomForestRegressor(n_estimators=nb,min_samples_leaf=ml,random_state=seed,n_jobs=-1,max_depth=md),
        model_t=mt,n_estimators=ncf,min_samples_leaf=ml,cv=cv,random_state=seed,n_jobs=-1,honest=True,discrete_treatment=disc)
    cf.fit(Ytr,Ttr_,X=Xtr,W=Xtr)
    ttr=cf.effect(Xtr); g=HistGradientBoostingRegressor(max_iter=1200,learning_rate=0.04,l2_regularization=1e-3,early_stopping=True,validation_fraction=0.1,random_state=seed)
    g.fit(Xtr,Ytr-ttr*(Ttr_-ref))
    tte=cf.effect(Xte)
    pred=np.clip(Hte+g.predict(Xte)+tte*(Tte_-ref),0,100)
    ate=float(np.mean(ttr)); share=float(np.mean(Tte_)) if mode=='binary' else np.nan
    return pred,thr,ate,share
