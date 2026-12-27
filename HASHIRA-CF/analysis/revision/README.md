# Revision analyses: AGC greenhouse data and JMA station data

Scripts behind the AGC results (Tables 3, 4, 7, S7 and S9) and the JMA
results (Tables 4 and 5) of the revised article. They were recovered from the
analysis session of the revision; paths were changed to this repository's
layout, and the variant actually used in the article (paper-matched confounders,
no month or day-of-year for AGC) is kept. The download scripts fetch the AGC and JMA
data from their providers; the JMA data used in the article are also in
`../../../dataset/jma_kanazawa/`, and the AGC time series will be added to
`../../../dataset/agc_greenhouse/`.

Run every script from this folder. `sens.py` and the JMA scripts import the
model code in `../crfmod.py` and `../crfmod_neg.py`.

| Step | Script | Output |
|---|---|---|
| AGC data | `agc_download.py` (needs `pip install remotezip`) | `../../data/agc/e1`, `../../data/agc/e2` (time series of the 3rd Autonomous Greenhouse Challenge, 4TU.ResearchData, doi:10.4121/21960932, CC BY 4.0) |
| AGC benchmark | `agc_run.py` (about 2 h on 2 cores) | `agc_results.pkl` |
| AGC tables | `agc_summary.py` | Table 3, Table S7, regime rows of Table 4 / Table S9 |
| AGC threshold sensitivity | `agc_sens.py` | `agc_sens.csv` (Table 7) |
| JMA data | `jma_scrape.py`, then `jma_build.py` | `../../data/jma/jma_kanazawa_training.csv` (JMA Kanazawa, station 47605, with Open-Meteo UV and particulate matter) |
| JMA, causal and ML estimators | `fair_jma.py` | `fair_jma.csv`, `s_jma.txt` |
| JMA, statistical and recurrent baselines | `run_jma_extra.py` | `jma_extra.csv` |
| JMA tables | `jma_tests.py` | Table 5, JMA rows of Table 4 |
| a-MAPE | `amape_tables.py` (after the JMA scripts) | `amape_tables.csv`: Table 6 column and Table S11 |

Shared modules: `sens.py` (HASHIRA-CF with a binary or continuous treatment),
`base_extra.py` (persistence, seasonal persistence, ARIMA/ETS selected by AIC,
LSTM, GRU), `boot.py` (moving-block bootstrap).

Notes
- A GRU was run alongside the LSTM but is not reported in the article.
- Forest fitting uses parallel jobs and is not bit-for-bit reproducible across
  machines; small differences from the published values are expected.
- The December testbed results are reproduced by `../december/`.
