# Additional baselines: persistence, seasonal persistence, (S)ARIMA, ETS, LSTM, GRU.
# Recovered from the revision session; includes the later fixes (carried-forward
# RNN windows, 12-h window, aligned initial states for the state-space models).
import sys, warnings, time, numpy as np, pandas as pd
warnings.filterwarnings('ignore'); sys.argv=['x']; sys.path.insert(0,'.'); sys.path.insert(0,'..')
from statsmodels.tsa.statespace.sarimax import SARIMAX
from statsmodels.tsa.statespace.exponential_smoothing import ExponentialSmoothing
import torch, torch.nn as nn
FEAT=['Humidity','Temperature','UV','PM2_5','PM10','BarPressure']

def hourly(mod, raw):
    import importlib; M=importlib.import_module(mod)
    c=M.clean_iot_data(raw[['timestamp']+FEAT].copy(),'timestamp')
    return M.resample_iot_data(c,'timestamp','1h').set_index('timestamp')

def one_step(model_fn, H, fit_end, fit_len):
    """Fit on the last fit_len hours before fit_end, then filter the series with
    fixed parameters; returns one-step-ahead predictions indexed by target time."""
    tr=H[H.index<fit_end].iloc[-fit_len:]
    res=model_fn(tr).fit(disp=False, maxiter=200)
    Hs=H[H.index>=tr.index[0]]           # start at the fit window so estimated initial (seasonal) states stay aligned
    full=res.apply(Hs.values)
    pred=full.get_prediction(start=1, dynamic=False).predicted_mean
    return pd.Series(np.asarray(pred), index=Hs.index[1:]), res.aic

def sarima_cands(y):
    return {'ARIMA(2,0,1)':lambda d:SARIMAX(d.values,order=(2,0,1),trend='c'),
            'ARIMA(1,1,1)':lambda d:SARIMAX(d.values,order=(1,1,1)),
            'SARIMA(1,0,1)(1,0,1)24':lambda d:SARIMAX(d.values,order=(1,0,1),seasonal_order=(1,0,1,24),trend='c'),
            'SARIMA(1,1,1)(1,0,1)24':lambda d:SARIMAX(d.values,order=(1,1,1),seasonal_order=(1,0,1,24))}
def ets_cands():
    return {'ETS(A,N,N)':lambda d:ExponentialSmoothing(d.values,trend=False),
            'ETS(A,Ad,N)':lambda d:ExponentialSmoothing(d.values,trend=True,damped_trend=True),
            'ETS(A,N,A24)':lambda d:ExponentialSmoothing(d.values,trend=False,seasonal=24),
            'ETS(A,Ad,A24)':lambda d:ExponentialSmoothing(d.values,trend=True,damped_trend=True,seasonal=24)}

def best_of(cands, H, fit_end, fit_len):
    out={}
    for nm,fn in cands.items():
        try:
            p,aic=one_step(fn,H,fit_end,fit_len); out[nm]=(aic,p); print('  ',nm,'AIC %.1f'%aic,flush=True)
        except Exception as e: print('  ',nm,'failed',e)
    nm=min([k for k in out if np.isfinite(out[k][0])],key=lambda k:out[k][0]); return nm,out[nm][1]

class RNN(nn.Module):
    def __init__(s,cell,nin,h=32):
        super().__init__(); s.r=(nn.LSTM if cell=='LSTM' else nn.GRU)(nin,h,batch_first=True); s.o=nn.Linear(h,1)
    def forward(s,x): y,_=s.r(x); return s.o(y[:,-1]).squeeze(-1)

def rnn_preds(cell, Hdf, targets, fit_end, val_frac=0.2, W=12, seeds=(0,1,2), FFL=24):
    """Train on windows whose target time < fit_end; predict H(target) for each target time."""
    D=Hdf[FEAT].copy(); hr=D.index.hour
    D['hs']=np.sin(2*np.pi*hr/24); D['hc']=np.cos(2*np.pi*hr/24)
    A=D.to_numpy(float); idx={t:i for i,t in enumerate(D.index)}
    H=D['Humidity'].to_numpy(float)
    Af=pd.DataFrame(A).ffill(limit=FFL).to_numpy()   # carry last observation forward (like the deployed imputation)
    def win(i):  # window ending at row i-1 (information up to target-1h)
        if i-W<0: return None
        w=Af[i-W:i]
        return None if np.isnan(w).any() else w
    tr_t=[t for t in D.index if t<fit_end]
    Xs,ys=[],[]
    for t in tr_t:
        i=idx[t]; w=win(i)
        if w is None or np.isnan(H[i]): continue
        Xs.append(w); ys.append(H[i]-Af[i-1,0])
    Xs=np.array(Xs); ys=np.array(ys); n=len(Xs); nv=max(1,int(val_frac*n))
    mu=Xs[:n-nv].reshape(-1,A.shape[1]).mean(0); sd=Xs[:n-nv].reshape(-1,A.shape[1]).std(0)+1e-6
    ysd=ys[:n-nv].std()+1e-6
    Xt=[];ok=[]
    for t in targets:
        i=idx.get(t); w=None if i is None else win(i)
        ok.append(w is not None); Xt.append(w if w is not None else np.zeros((W,A.shape[1])))
    Xt=np.array(Xt); last=Xt[:,-1,0]
    P=[]
    for sd_ in seeds:
        torch.manual_seed(sd_); np.random.seed(sd_)
        m=RNN(cell,A.shape[1]); opt=torch.optim.Adam(m.parameters(),1e-3); lossf=nn.L1Loss()
        Xtr=torch.tensor((Xs[:n-nv]-mu)/sd,dtype=torch.float32); ytr=torch.tensor(ys[:n-nv]/ysd,dtype=torch.float32)
        Xva=torch.tensor((Xs[n-nv:]-mu)/sd,dtype=torch.float32); yva=torch.tensor(ys[n-nv:]/ysd,dtype=torch.float32)
        best=(1e9,None); bad=0
        for ep in range(150):
            m.train(); perm=torch.randperm(len(Xtr))
            for b in range(0,len(Xtr),64):
                j=perm[b:b+64]; opt.zero_grad(); l=lossf(m(Xtr[j]),ytr[j]); l.backward(); opt.step()
            m.eval()
            with torch.no_grad(): v=lossf(m(Xva),yva).item()
            if v<best[0]-1e-5: best=(v,{k:x.clone() for k,x in m.state_dict().items()}); bad=0
            else:
                bad+=1
                if bad>=10: break
        m.load_state_dict(best[1]); m.eval()
        with torch.no_grad(): d=m(torch.tensor((Xt-mu)/sd,dtype=torch.float32)).numpy()*ysd
        P.append(np.clip(last+d,0,100))
    P=np.array(P); P[:,~np.array(ok)]=np.nan
    return P, n
