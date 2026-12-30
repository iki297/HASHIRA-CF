"""Langkah 2: forecasting satu langkah ke depan (resolusi di config.py).
Model: HASHIRA-CF, SVR, Random Forest, LSTM, TCN, Transformer.
Split kronologis 64/16/20. Outcome = RSSI(t+1) - RSSI(t).
Pemakaian: python core.py <node 1-8> <seed> <model1,model2,...>"""
import pandas as pd, numpy as np, random, time, sys, os, warnings
from sklearn.ensemble import RandomForestRegressor, HistGradientBoostingRegressor
from sklearn.model_selection import KFold
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVR
import torch, torch.nn as nn
warnings.filterwarnings('ignore'); torch.set_num_threads(1)
from config import LAGS, MA, WIN, DATA
ENV=['temp','hum','bar','rain']
SVR_MAX=10000
HERE=os.path.dirname(os.path.abspath(__file__))
D=pd.read_csv(os.path.join(HERE,DATA),index_col=0,parse_dates=True)
CORR=None

def frame(node):
    r=D[f'RSSI_{node:02d}']; f=pd.DataFrame(index=D.index); f['rssi']=r
    for L in LAGS: f[f'rssi_lag{L}']=r.shift(L)
    f['rssi_diff1']=r.diff()
    for k in MA: f[f'rssi_ma{k}']=r.rolling(k).mean()
    f['snr']=D[f'SNR_{node:02d}']
    h=D.index.hour+D.index.minute/60
    f['hour_sin'],f['hour_cos']=np.sin(2*np.pi*h/24),np.cos(2*np.pi*h/24)
    for e in ENV: f[e]=D[e]
    f['y_next']=r.shift(-1)
    seq=f[['rssi','snr']+ENV+['hour_sin','hour_cos']].ffill()
    xall=[c for c in f.columns if c.startswith('rssi') or c in('snr','hour_sin','hour_cos')]
    f=f.dropna(subset=xall+ENV+['y_next'])
    n=len(f); ntv=int(n*0.8); ntr=int(ntv*0.8)
    return f.iloc[:ntr],f.iloc[ntr:ntv],f.iloc[ntv:],seq,xall

def treatments(tr):
    r={e:np.corrcoef(tr.rssi,tr[e])[0,1] for e in ENV}
    return sorted(ENV,key=lambda e:-abs(r[e]))[:2],r

def seed_all(s): random.seed(s); np.random.seed(s); torch.manual_seed(s)

def hashira(tr,va,te,xall,seed):
    from econml.dml import CausalForestDML
    T,r=treatments(tr); xc=xall+[e for e in ENV if e not in T]
    med={t:tr[t].median() for t in T}
    Tb=lambda s:np.column_stack([(s[t]>med[t]).astype(float) for t in T]); pbar=Tb(tr).mean(0)
    Y=lambda s:(s.y_next-s.rssi).values
    cf=CausalForestDML(model_y=RandomForestRegressor(300,min_samples_leaf=5,random_state=seed,n_jobs=1),
        model_t=RandomForestRegressor(300,min_samples_leaf=5,random_state=seed,n_jobs=1),
        cv=KFold(5,shuffle=False),n_estimators=800,min_samples_leaf=10,honest=True,random_state=seed,n_jobs=1)
    cf.fit(Y(tr),Tb(tr),X=tr[xc].values)
    g=HistGradientBoostingRegressor(max_iter=300,learning_rate=0.05,random_state=seed).fit(tr[xc].values,Y(tr))
    def corr(s):
        tau=cf.const_marginal_effect(s[xc].values).reshape(len(s),len(T))
        return g.predict(s[xc].values)+((Tb(s)-pbar)*tau).sum(1),tau
    cv_,_=corr(va); pers=np.abs(va.y_next-va.rssi).mean()
    grid=np.round(np.arange(0,1.0001,0.05),2)
    m=[np.abs(va.y_next-(va.rssi+a*cv_)).mean() for a in grid]
    a=float(grid[int(np.argmin(m))]); 
    if min(m)>=pers: a=0.0
    ct,tau=corr(te)
    info=dict(treat='+'.join(T),alpha=a,**{f'tau_{t}_mean':tau[:,k].mean() for k,t in enumerate(T)},
              **{f'tau_{t}_p2.5':np.percentile(tau[:,k],2.5) for k,t in enumerate(T)},
              **{f'tau_{t}_p97.5':np.percentile(tau[:,k],97.5) for k,t in enumerate(T)},
              **{f'thr_{t}':med[t] for t in T})
    return te.rssi.values+a*ct, info

class LSTMNet(nn.Module):
    def __init__(s,k): super().__init__(); s.l=nn.LSTM(k,32,batch_first=True); s.o=nn.Linear(32,1)
    def forward(s,x): return s.o(s.l(x)[0][:,-1]).squeeze(-1)
class TCNNet(nn.Module):
    def __init__(s,k,ch=32):
        super().__init__(); s.convs=nn.ModuleList(); s.dil=[1,2,4,8]
        for i,dl in enumerate(s.dil): s.convs.append(nn.Conv1d(k if i==0 else ch,ch,2,dilation=dl))
        s.o=nn.Linear(ch,1)
    def forward(s,x):
        x=x.transpose(1,2)
        for c,dl in zip(s.convs,s.dil):
            y=torch.relu(c(nn.functional.pad(x,(dl,0)))); x=y+x if y.shape==x.shape else y
        return s.o(x[:,:,-1]).squeeze(-1)
class TransNet(nn.Module):
    def __init__(s,k,d=32):
        super().__init__(); s.inp=nn.Linear(k,d); s.pos=nn.Parameter(torch.randn(1,WIN,d)*0.02)
        L=nn.TransformerEncoderLayer(d,nhead=4,dim_feedforward=64,dropout=0.1,batch_first=True)
        s.enc=nn.TransformerEncoder(L,num_layers=2); s.o=nn.Linear(d,1)
    def forward(s,x): return s.o(s.enc(s.inp(x)+s.pos)[:,-1]).squeeze(-1)

def train_nn(net,Xtr,ytr,Xva,yva,seed,bs=64):
    seed_all(seed); opt=torch.optim.Adam(net.parameters(),lr=1e-3); lf=nn.MSELoss()
    Xtr,ytr,Xva=[torch.tensor(a,dtype=torch.float32) for a in(Xtr,ytr,Xva)]
    best,bst,wait=np.inf,None,0; g=torch.Generator().manual_seed(seed)
    for ep in range(300):
        net.train()
        for idx in torch.randperm(len(Xtr),generator=g).split(bs):
            opt.zero_grad(); lf(net(Xtr[idx]),ytr[idx]).backward(); opt.step()
        net.eval()
        with torch.no_grad(): v=np.abs(net(Xva).numpy()-yva).mean()
        if v<best-1e-5: best,bst,wait=v,{k:t.clone() for k,t in net.state_dict().items()},0
        else:
            wait+=1
            if wait>=20: break
    net.load_state_dict(bst); net.eval(); return net,ep+1

def run(node,seed,models):
    tr,va,te,seq,xall=frame(node); out={}; info={}
    dY=lambda s:(s.y_next-s.rssi).values; last=te.rssi.values
    xb=xall+ENV; sc=StandardScaler().fit(tr[xb]); Xs=lambda s:sc.transform(s[xb])
    for m in models:
        t0=time.time()
        if m=='HASHIRA-CF': p,inf=hashira(tr,va,te,xall,seed); info.update(inf)
        elif m=='SVR':
            best=None; trs=tr.iloc[-SVR_MAX:]   # SVR O(n^2): pakai SVR_MAX sampel training terakhir
            for C in [0.1,0.3,1,3,10]:
                mm=SVR(C=C,epsilon=0.05,cache_size=1000).fit(Xs(trs),dY(trs)); v=np.abs(mm.predict(Xs(va))-dY(va)).mean()
                if best is None or v<best[0]: best=(v,mm)
            p=last+best[1].predict(Xs(te))
        elif m=='RF':
            p=last+RandomForestRegressor(500,min_samples_leaf=5,random_state=seed,n_jobs=1).fit(Xs(tr),dY(tr)).predict(Xs(te))
        else:
            ss=StandardScaler().fit(seq.loc[:tr.index[-1]]); S=ss.transform(seq); pos={t:i for i,t in enumerate(seq.index)}
            W=lambda s:np.stack([S[pos[t]-WIN+1:pos[t]+1] for t in s.index]); ysd=dY(tr).std()
            Net={'LSTM':LSTMNet,'TCN':TCNNet,'Transformer':TransNet}[m]; seed_all(seed)
            net,ep=train_nn(Net(S.shape[1]),W(tr),dY(tr)/ysd,W(va),dY(va)/ysd,seed)
            with torch.no_grad(): p=last+net(torch.tensor(W(te),dtype=torch.float32)).numpy()*ysd
            info[f'ep_{m}']=ep
        out[m]=p; info[f'sec_{m}']=round(time.time()-t0,1)
        print(node,seed,m,round(time.time()-t0,1),'s MAE',round(np.abs(te.y_next.values-p).mean(),4),flush=True)
    P=pd.DataFrame({'t':te.index,'rssi':last,'y':te.y_next.values,**out})
    return P,info,(len(tr),len(va),len(te))

if __name__=='__main__':
    node,seed=int(sys.argv[1]),int(sys.argv[2]); models=sys.argv[3].split(',')
    RES=os.path.join(HERE,'res'); os.makedirs(RES,exist_ok=True)
    P,info,n=run(node,seed,models)
    tag='_'.join(m.replace('-','') for m in models)
    P.to_csv(f'{RES}/n{node}_s{seed}_{tag}.csv',index=False)
    pd.Series({**info,'ntr':n[0],'nva':n[1],'nte':n[2]}).to_csv(f'{RES}/n{node}_s{seed}_{tag}_info.csv')
