# AGC benchmark (Tables 3, 4, S7 and S9): HASHIRA-CF and all baselines on the
# 12 hydroponic lettuce compartment series of the 3rd Autonomous Greenhouse Challenge.
# Paper-matched configuration: treatment = air temperature (binary, training median),
# outcome = one-hour-ahead change in RH, confounders = hour/day-of-week encodings and
# current value, lags 1-3 and 2-/3-bin rolling means of RH, temperature and PAR
# (the radiation proxy, analogue of UV); month and day-of-year are not used.
# Split per compartment: 80/20 chronological; the last 20% of the fitting part is validation.
import sys, os, glob, warnings, pickle, numpy as np, pandas as pd
warnings.filterwarnings('ignore'); sys.argv=['x']; sys.path.insert(0,'.'); sys.path.insert(0,'..')
from sens import hcf, hp, M, SEED, RandomForestRegressor, RandomForestClassifier, HistGradientBoostingRegressor
from econml.dml import LinearDML
from econml.dr import DRLearner
from econml.metalearners import TLearner
from sklearn.linear_model import LinearRegression, RidgeCV
from statsmodels.tsa.statespace.sarimax import SARIMAX
from statsmodels.tsa.statespace.exponential_smoothing import ExponentialSmoothing
import torch, torch.nn as nn
STATE=['PARin']   # PAR is the radiation proxy (analogue of the indoor UV sensor)
def load(f):
    d=pd.read_excel(f).iloc[1:]; d['ts']=pd.to_datetime(d.Date,errors='coerce').dt.round('5min')
    cols=['Tair','Rhair']+STATE
    for c in cols: d[c]=pd.to_numeric(d[c],errors='coerce')
    h=d.set_index('ts')[cols].resample('1h').mean().interpolate(limit=3)
    return h
def features(h):
    D=pd.DataFrame(index=h.index); t=h.index
    D['hour']=t.hour; D['dayofweek']=t.dayofweek   # month/day-of-year removed: span < 2 months, unseen in test
    D['hour_sin']=np.sin(2*np.pi*t.hour/24); D['hour_cos']=np.cos(2*np.pi*t.hour/24)
    src={'Temperature':h.Tair,'UV':h.PARin,'Humidity':h.Rhair}
    for k,v in src.items(): D[k]=v
    for k,v in src.items():
        for L in (1,2,3): D[f'{k}_lag{L}']=v.shift(L)
    for k,v in src.items():
        for w in (2,3): D[f'{k}_roll{w}']=v.rolling(w,min_periods=1).mean()
    return D
def rnn(cell,A,H,tr_idx,te_idx,W=12,seeds=(0,1,2)):
    class R(nn.Module):
        def __init__(s,n): super().__init__(); s.r=(nn.LSTM if cell=='LSTM' else nn.GRU)(n,32,batch_first=True); s.o=nn.Linear(32,1)
        def forward(s,x): y,_=s.r(x); return s.o(y[:,-1]).squeeze(-1)
    def mk(idx):
        X=[];Y=[];ok=[]
        for i in idx:
            w=A[i-W+1:i+1] if i-W+1>=0 else None
            g=w is not None and not np.isnan(w).any() and not np.isnan(H[i+1]) if i+1<len(H) else False
            ok.append(g); X.append(w if g else np.zeros((W,A.shape[1]))); Y.append(H[i+1]-H[i] if g else 0)
        return np.array(X),np.array(Y),np.array(ok)
    Xa,Ya,oa=mk(tr_idx); Xa,Ya=Xa[oa],Ya[oa]; n=len(Xa); nv=int(0.2*n)
    mu=Xa[:n-nv].reshape(-1,A.shape[1]).mean(0); sd=Xa[:n-nv].reshape(-1,A.shape[1]).std(0)+1e-6; ys=Ya[:n-nv].std()+1e-6
    Xt,_,ot=mk(te_idx); P=[]
    for s_ in seeds:
        torch.manual_seed(s_); m=R(A.shape[1]); opt=torch.optim.Adam(m.parameters(),1e-3); lf=nn.L1Loss()
        tX=torch.tensor((Xa[:n-nv]-mu)/sd,dtype=torch.float32); tY=torch.tensor(Ya[:n-nv]/ys,dtype=torch.float32)
        vX=torch.tensor((Xa[n-nv:]-mu)/sd,dtype=torch.float32); vY=torch.tensor(Ya[n-nv:]/ys,dtype=torch.float32)
        best=(1e9,None); bad=0
        for ep in range(150):
            m.train(); p=torch.randperm(len(tX))
            for b in range(0,len(tX),64):
                j=p[b:b+64]; opt.zero_grad(); l=lf(m(tX[j]),tY[j]); l.backward(); opt.step()
            m.eval()
            with torch.no_grad(): v=lf(m(vX),vY).item()
            if v<best[0]-1e-5: best=(v,{k:x.clone() for k,x in m.state_dict().items()}); bad=0
            else:
                bad+=1
                if bad>=10: break
        m.load_state_dict(best[1]); m.eval()
        with torch.no_grad(): d=m(torch.tensor((Xt-mu)/sd,dtype=torch.float32)).numpy()*ys
        P.append(np.where(ot,np.clip(H[te_idx]+d,0,100),np.nan))
    return np.array(P)
def stat_one_step(fn,Hs,sp_time):
    tr=Hs[Hs.index<sp_time]; res=fn(tr.values).fit(disp=False,maxiter=200); full=res.apply(Hs.values)
    return pd.Series(np.asarray(full.get_prediction(start=1).predicted_mean),index=Hs.index[1:]),res.aic
def comp_key(f):
    parts=f.replace('\\','/').split('/'); return [p for p in parts if p in ('e1','e2')][0]+'_'+parts[-2]
FILES=sorted(glob.glob('../../data/agc/e*/*/*/*/GreenhouseClimate.xlsx'))
if __name__=='__main__':
  OUT={}
  for f in FILES:
    key=comp_key(f); h=load(f); D=features(h)
    T=h.Tair; Hh=h.Rhair; Y=Hh.shift(-1)-Hh
    m=(D.notna().all(axis=1)&T.notna()&Y.notna()).to_numpy()
    idx=np.where(m)[0]; n=len(idx); sp=int(0.8*n); sv=int(0.8*sp)
    Xall=D.to_numpy(float); Tall=T.to_numpy(float); Hall=Hh.to_numpy(float); Yall=Y.to_numpy(float)
    tr=idx[:sv]; te=idx[sp:]
    # overlap screening as in the article: drop |r| >= 0.93 with the continuous treatment (training rows)
    r=np.array([abs(np.corrcoef(Xall[tr,j],Tall[tr])[0,1]) if np.std(Xall[tr,j])>0 else 0 for j in range(Xall.shape[1])])
    keep=np.where(r<0.93)[0]; dropped=[D.columns[j] for j in range(len(r)) if r[j]>=0.93]
    X=Xall[:,keep]; y=Hall[te]+Yall[te]
    P={}
    p,thr,ate,sh=hcf(X[tr],Tall[tr],Yall[tr],X[te],Tall[te],Hall[te],'binary',50); P['HASHIRA-CF']=p
    Tb=(Tall>=thr).astype(float); pr=Tb[tr].mean(); ml,ncf,nb,md,ns=hp(len(tr)); cv=M.build_treatment_cv(Tb[tr].astype(int),max_splits=ns)
    for nm,est in [('T-learner',TLearner(models=RandomForestRegressor(n_estimators=nb,min_samples_leaf=ml,random_state=SEED+4,n_jobs=-1,max_depth=md))),
                   ('Linear DML',LinearDML(model_y=RandomForestRegressor(n_estimators=nb,min_samples_leaf=ml,random_state=SEED,n_jobs=-1,max_depth=md),
                        model_t=RandomForestClassifier(n_estimators=nb,min_samples_leaf=ml,random_state=SEED+1,n_jobs=-1,max_depth=md),discrete_treatment=True,cv=cv,random_state=SEED)),
                   ('DR-learner',DRLearner(model_propensity=RandomForestClassifier(n_estimators=nb,min_samples_leaf=ml,random_state=SEED+2,n_jobs=-1,max_depth=md),
                        model_regression=RandomForestRegressor(n_estimators=nb,min_samples_leaf=ml,random_state=SEED+3,n_jobs=-1,max_depth=md),cv=cv,random_state=SEED))]:
        try:
            est.fit(Yall[tr],Tb[tr].astype(int),X=X[tr]); tc=est.effect(X[tr])
            g=HistGradientBoostingRegressor(max_iter=600,learning_rate=0.05,random_state=SEED).fit(X[tr],Yall[tr]-tc*(Tb[tr]-pr))
            P[nm]=np.clip(Hall[te]+g.predict(X[te])+est.effect(X[te])*(Tb[te]-pr),0,100)
        except Exception as e: print(key,nm,'failed',e)
    P['Persistence']=Hall[te]; P['Drift']=np.clip(Hall[te]+(Hall[te]-Hall[te-1]),0,100)
    Xa=np.column_stack([X,Tb])
    for nm,mdl in [('Linear regression',LinearRegression()),('Ridge regression',RidgeCV(alphas=np.logspace(-3,3,13))),
                   ('Random forest',RandomForestRegressor(n_estimators=500,min_samples_leaf=3,random_state=42,n_jobs=-1)),
                   ('Gradient boosting',HistGradientBoostingRegressor(max_iter=500,learning_rate=0.05,random_state=42))]:
        mdl.fit(Xa[tr],Hall[tr]+Yall[tr]); P[nm]=np.clip(mdl.predict(Xa[te]),0,100)
    Hs=Hh.copy(); sp_time=Hh.index[idx[sp]]
    for nm,fn in {'ARIMA':lambda v:SARIMAX(v,order=(1,0,1),seasonal_order=(1,0,1,24),trend='c'),
                  'ETS':lambda v:ExponentialSmoothing(v,trend=False,seasonal=24)}.items():
        try: s_,a=stat_one_step(fn,Hs,sp_time); P[nm]=np.clip(s_.reindex(Hh.index[te+1]).to_numpy(),0,100)
        except Exception as e: print(key,nm,'failed',e)
    A=np.column_stack([h[['Rhair','Tair']+STATE].to_numpy(float),D[['hour_sin','hour_cos']].to_numpy()])
    for c in ['LSTM','GRU']:   # GRU was run as well but is not reported in the article
        R_=rnn(c,A,Hall,idx[:sp],te); P[c]=np.nanmean(R_,0); P[c+'_seeds']=R_
    OUT[key]=dict(P=P,y=y,thr=thr,ate=ate,treated_share=sh,n=n,n_test=len(te),n_fit=len(tr),dropped=dropped,s=np.abs(Yall[tr]).mean(),
                  t_test=Hh.index[te])
    maes={k:np.nanmean(np.abs(v-y)) for k,v in P.items() if not k.endswith('_seeds')}
    print(key,'n',n,'test',len(te),'thr %.1f'%thr,'dropped',dropped,' '.join(f'{k}={v:.2f}' for k,v in sorted(maes.items(),key=lambda x:x[1])),flush=True)
    pickle.dump(OUT,open('agc_results.pkl','wb'))
