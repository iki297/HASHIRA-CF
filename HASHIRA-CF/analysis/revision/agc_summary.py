# AGC summary: per-compartment MAE (Table S7), mean MAE/MASE/rank and wins (Table 3),
# Wilcoxon across compartments and per-compartment Diebold-Mariano with Holm,
# and the regime analysis grouped by the most recent observed change (Table 4, Table S9).
import pickle, numpy as np, pandas as pd
from scipy.stats import wilcoxon, norm
from statsmodels.stats.multitest import multipletests
r=pickle.load(open('agc_results.pkl','rb'))
def dm(e1,e2,L=4):
    d=np.abs(e1)-np.abs(e2); d=d[~np.isnan(d)]; n=len(d); m=d.mean(); u=d-m
    v=u@u/n+2*sum((1-l/(L+1))*(u[l:]@u[:-l])/n for l in range(1,L+1)); z=m/np.sqrt(v/n); return 2*norm.sf(abs(z)),m
MODELS=lambda v:{c:np.asarray(a) for c,a in v['P'].items() if np.ndim(a)==1 and c!='GRU'}
d={};DM={};MS={}
for k,v in r.items():
    y=np.asarray(v['y']); P=MODELS(v)
    d[k]={c:np.nanmean(np.abs(a-y)) for c,a in P.items()}; MS[k]={c:d[k][c]/v['s'] for c in P}
    ps={c:dm(P['HASHIRA-CF']-y,a-y) for c,a in P.items() if c!='HASHIRA-CF'}
    h=multipletests([p for p,_ in ps.values()],method='holm')[1]
    DM[k]={c:('better' if m<0 else 'worse') if hp<0.05 else 'tie' for (c,(p,m)),hp in zip(ps.items(),h)}
d=pd.DataFrame(d).T; DM=pd.DataFrame(DM).T; MS=pd.DataFrame(MS).T
pd.set_option('display.width',250)
print('== MAE per compartment'); print(d.round(3).to_string())
ks=[c for c in d if c!='HASHIRA-CF']; pw=dict(zip(ks,multipletests([wilcoxon(d['HASHIRA-CF'],d[c]).pvalue for c in ks],method='holm')[1]))
T=pd.DataFrame({'MAE':d.mean(),'MASE':MS.mean(),'rank':d.rank(axis=1).mean(),
                'HCF_wins':{c:int((d['HASHIRA-CF']<d[c]).sum()) for c in ks},'p_Wilcoxon_Holm':pw,
                'DM better/tie/worse (HCF vs model)':{c:'/'.join(str((DM[c]==s).sum()) for s in ('better','tie','worse')) for c in ks}}).sort_values('MAE')
print('== Table 3'); print(T.round(3).to_string())
# regimes: grouped by |H(t)-H(t-1)|, known when the forecast is issued
comp={}; cnt={}
for k,v in r.items():
    y=np.asarray(v['y']); P=MODELS(v)
    h=P['Persistence']; hp=2*h-P['Drift']; prev=np.abs(h-hp)
    for g,m in [('<2',prev<2),('>=2',prev>=2),('>=5',prev>=5)]:
        cnt[g]=cnt.get(g,0)+int(m.sum())
        for c,a in P.items(): comp.setdefault((c,g),[]).append(np.nanmean(np.abs(a-y)[m]) if m.sum() else np.nan)
print('== regime hours (pooled)',cnt)
for g in ['<2','>=2','>=5']:
    H=np.array(comp[('HASHIRA-CF',g)]); rows={}
    others=[c for (c,gg) in comp if gg==g and c!='HASHIRA-CF']
    ps=[]; 
    for c in others:
        X=np.array(comp[(c,g)]); ok=~np.isnan(H)&~np.isnan(X); ps.append(wilcoxon(H[ok],X[ok]).pvalue)
    ph=dict(zip(others,multipletests(ps,method='holm')[1]))
    for c in ['HASHIRA-CF']+others: rows[c]=dict(MAE=np.nanmean(comp[(c,g)]),p_Holm=ph.get(c,np.nan))
    print(f'== regime {g} pp'); print(pd.DataFrame(rows).T.sort_values('MAE').round(3).to_string())
print('== average treatment effect per compartment'); print({k:round(v['ate'],2) for k,v in r.items()})
