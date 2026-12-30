"""HASHIRA-CF dengan formulasi ASLI (sama seperti paper kelembapan hidroponik):
  - satu treatment: suhu (temp), biner di median training
  - causal forest DML dengan treatment diskrit (model_t = classifier), X = W = fitur
  - hyperparameter causal forest seperti paper kelembapan: 300 pohon, min leaf = max(30, n/300),
    nuisance random forest 200 pohon, kedalaman 10, cross-fitting 3 blok berurutan
  - koreksi boosted g dilatih ke outcome yang sudah dikurangi efek: Y* = Y - tau(X)(T - pbar)
  - forecast = RSSI_t + g(X) + tau(X)(T - pbar), TANPA bobot alpha
"""
import numpy as np
from sklearn.ensemble import RandomForestRegressor, RandomForestClassifier, HistGradientBoostingRegressor
from sklearn.model_selection import KFold
from core import ENV


def hashira_asli(tr, va, te, xall, seed, n_jobs=1):
    from econml.dml import CausalForestDML
    T = 'temp'
    xc = xall + [e for e in ENV if e != T]
    thr = tr[T].median()
    Tb = lambda s: (s[T] > thr).astype(int).values
    pbar = Tb(tr).mean()
    Y = lambda s: (s.y_next - s.rssi).values
    X = lambda s: s[xc].values
    n_tr = len(tr); leaf = max(30, n_tr // 300)
    cf = CausalForestDML(
        model_y=RandomForestRegressor(200, min_samples_leaf=leaf, max_depth=10, random_state=seed, n_jobs=n_jobs),
        model_t=RandomForestClassifier(200, min_samples_leaf=leaf, max_depth=10, random_state=seed + 1, n_jobs=n_jobs),
        n_estimators=300, min_samples_leaf=leaf, cv=KFold(3, shuffle=False), honest=True,
        discrete_treatment=True, random_state=seed, n_jobs=n_jobs)
    cf.fit(Y(tr), Tb(tr), X=X(tr), W=X(tr))
    eff = lambda s: cf.effect(X(s)) * (Tb(s) - pbar)
    g = HistGradientBoostingRegressor(max_iter=1200, learning_rate=0.04, l2_regularization=1e-3,
                                      early_stopping=True, validation_fraction=0.1, random_state=seed)
    g.fit(X(tr), Y(tr) - eff(tr))
    tau_te = cf.effect(X(te))
    pred = te.rssi.values + g.predict(X(te)) + tau_te * (Tb(te) - pbar)
    info = dict(treat=T, alpha='none', tau_temp_mean=float(tau_te.mean()),
                **{'tau_temp_p2.5': float(np.percentile(tau_te, 2.5)),
                   'tau_temp_p97.5': float(np.percentile(tau_te, 97.5)), 'thr_temp': float(thr)})
    return pred, info
