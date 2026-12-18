# Statistical and recurrent baselines on the JMA test partition (Table 5):
# persistence, seasonal persistence, (S)ARIMA and ETS chosen by AIC, LSTM and GRU.
# Output: jma_extra.csv
import sys; sys.argv=['x']; sys.path.insert(0,'.'); sys.path.insert(0,'..')
from base_extra import *
raw=pd.read_csv('../../data/jma/jma_kanazawa_training.csv'); Hdf=hourly('crfmod_neg',raw)
F=pd.read_csv('fair_jma.csv',parse_dates=['timestamp'])
t=F.timestamp; T=t+pd.Timedelta(hours=1); y=F.actual.to_numpy()
chk=Hdf.Humidity.reindex(T).to_numpy(); print('target match', np.nanmax(np.abs(chk-y)), np.isnan(chk).sum())
assert np.allclose(Hdf.Humidity.reindex(t).to_numpy(),F.H_t)
fit_end=t.min()+pd.Timedelta(hours=1)   # first target time; everything before is training
H=Hdf.Humidity
R={'timestamp':t,'actual':y,'HASHIRA-CF':F['HASHIRA-CF'].to_numpy(),'Persistence':F.H_t.to_numpy(),
   'Seasonal persistence':H.reindex(T-pd.Timedelta(hours=24)).to_numpy()}
t0=time.time(); nm,p=best_of(sarima_cands(H),H,fit_end,3000); R['ARIMA']=np.clip(p.reindex(T).to_numpy(),0,100); print('ARIMA pick',nm,time.time()-t0,flush=True)
nm2,p=best_of(ets_cands(),H,fit_end,3000); R['ETS']=np.clip(p.reindex(T).to_numpy(),0,100); print('ETS pick',nm2,flush=True)
for cell in ['LSTM','GRU']:
    t0=time.time(); P,n=rnn_preds(cell,Hdf,list(T),fit_end); print(cell,'train windows',n,'%.0fs'%(time.time()-t0),flush=True)
    for k in range(P.shape[0]): R[f'{cell}_s{k}']=P[k]
    R[cell]=P.mean(0)
R=pd.DataFrame(R); R.to_csv('jma_extra.csv',index=False)
for c in R.columns[2:]:
    e=np.abs(R[c]-R.actual); print(f'{c:22s} MAE {e.mean():.3f}  nan {R[c].isna().sum()}')
open('jma_extra_picks.txt','w').write(f'{nm}\n{nm2}\n')
