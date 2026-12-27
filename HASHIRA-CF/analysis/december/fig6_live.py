# Figure 6 of the article (second revision): (a) observed RH and live one-hour-ahead forecasts on the
# December testbed, (b) forecast against observed one-hour change, with r for each estimator.
# Run from analysis/december:  python fig6_live.py   ->  fig_deployment_timeseries.pdf / .png
import numpy as np, pandas as pd, matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt, matplotlib.dates as mdates
plt.rcParams.update({'font.family': 'DejaVu Serif', 'font.size': 8, 'axes.linewidth': 0.6,
                     'xtick.major.width': 0.6, 'ytick.major.width': 0.6, 'pdf.fonttype': 42})
REPO = '../../data/december/'
d = pd.read_csv(REPO + '20261218_telemetry_with_all_predictions.csv')
d['ts'] = pd.to_datetime(d.timestamp, format='mixed')
r = d[d.Humidity.notna() & (d.BarPressure > 0) & d.Temperature.between(0, 60)]
h = r.set_index('ts').Humidity.resample('1h').mean(); n = r.set_index('ts').Humidity.resample('1h').count()
grid = pd.date_range('2026-12-10 00:00', '2026-12-15 01:00', freq='h')
obs = h.reindex(grid).where(n.reindex(grid) >= 30)

E = pd.read_csv(REPO + 'live_eval_december_88h.csv', parse_dates=['tt']).set_index('tt')
assert len(E) == 88
C = {'obs': 'black', 'Persistence': '#7f7f7f', 'ARIMA': '#e4692b', 'HASHIRA-CF': '#2f7fc1'}
mae = {k: (E[k] - E.act).abs().mean() for k in ['Persistence', 'ARIMA', 'HASHIRA-CF']}
dY = (E.act - E.prev).to_numpy()
rr = {k: np.corrcoef(E[k] - E.prev, dY)[0, 1] for k in mae}

fig = plt.figure(figsize=(7.16, 2.15))
gs = fig.add_gridspec(1, 2, width_ratios=[2.45, 1], wspace=0.2, left=0.06, right=0.985, top=0.83, bottom=0.185)
ax = fig.add_subplot(gs[0]); bx = fig.add_subplot(gs[1])

ax.plot(grid, obs.values, color=C['obs'], lw=1.1, label='Observed', zorder=4)
for k, lab, ls, lw in [('Persistence', f"Persistence (MAE {mae['Persistence']:.2f})", (0, (3, 2)), 0.9),
                       ('ARIMA', f"ARIMA ({mae['ARIMA']:.2f})", '-', 0.9),
                       ('HASHIRA-CF', f"HASHIRA-CF ({mae['HASHIRA-CF']:.2f})", '-', 1.1)]:
    ax.plot(grid, E[k].reindex(grid).values, color=C[k], ls=ls, lw=lw, label=lab, zorder=5 if k == 'HASHIRA-CF' else 3)
big = E[np.abs(dY) >= 5]
ax.scatter(big.index, big.act, s=26, facecolors='none', edgecolors='#d62728', lw=1.0, zorder=6, label='Change ≥ 5 pp')
ax.set_ylabel('Relative humidity (%)'); ax.set_ylim(59.5, 85.5); ax.set_xlim(grid[0], grid[-1])
ax.xaxis.set_major_locator(mdates.DayLocator()); ax.xaxis.set_major_formatter(mdates.DateFormatter('%-d Dec'))
ax.grid(axis='y', lw=0.4, color='#e3e3e3'); [ax.spines[s].set_visible(False) for s in ('top', 'right')]
ax.text(-0.085, 1.07, '(a)', transform=ax.transAxes, fontsize=9, fontweight='bold', va='top')

lim = np.ceil(max(np.abs(dY).max(), np.abs((E[list(mae)].sub(E.prev, axis=0)).values).max()) + 0.5)
bx.axhline(0, color='#bdbdbd', lw=0.6, zorder=1); bx.axvline(0, color='#bdbdbd', lw=0.6, zorder=1)
bx.plot([-5, 5], [-5, 5], color='#9e9e9e', lw=0.7, ls=(0, (4, 3)), zorder=1)
for k, mk, s in [('Persistence', 's', 10), ('ARIMA', '^', 13), ('HASHIRA-CF', 'o', 14)]:
    bx.scatter(dY, (E[k] - E.prev).to_numpy(), s=s, marker=mk, facecolors='none' if k != 'HASHIRA-CF' else C[k],
               edgecolors=C[k], lw=0.7, alpha=0.9 if k == 'HASHIRA-CF' else 0.85,
               label=f"{k}, r = {rr[k]:.2f}".replace('= -', '= −'), zorder=4 if k == 'HASHIRA-CF' else 3)
bx.set_xlim(-7, 9); bx.set_ylim(-5, 5)
bx.set_xlabel('Observed one-hour change (pp)'); bx.set_ylabel('Forecast change (pp)', labelpad=1)
[bx.spines[s].set_visible(False) for s in ('top', 'right')]
bx.text(-0.27, 1.07, '(b)', transform=bx.transAxes, fontsize=9, fontweight='bold', va='top')
from matplotlib.lines import Line2D
H=[Line2D([],[],color='black',lw=1.1,label='Observed'),
   Line2D([],[],color=C['Persistence'],ls=(0,(3,2)),lw=0.9,marker='s',ms=3.5,mfc='none',mew=0.7,label=f"Persistence (MAE {mae['Persistence']:.2f}; r = {rr['Persistence']:.2f})".replace('= -','= −')),
   Line2D([],[],color=C['ARIMA'],lw=0.9,marker='^',ms=4,mfc='none',mew=0.7,label=f"ARIMA ({mae['ARIMA']:.2f}; r = {rr['ARIMA']:.2f})"),
   Line2D([],[],color=C['HASHIRA-CF'],lw=1.1,marker='o',ms=3.8,label=f"HASHIRA-CF ({mae['HASHIRA-CF']:.2f}; r = {rr['HASHIRA-CF']:.2f})"),
   Line2D([],[],ls='none',marker='o',ms=5.5,mfc='none',mec='#d62728',mew=1.0,label='Change ≥ 5 pp')]
fig.legend(handles=H,loc='upper center',bbox_to_anchor=(0.5,1.0),ncol=5,frameon=False,fontsize=6.6,handlelength=2.0,columnspacing=0.8,handletextpad=0.4)
fig.savefig('fig_deployment_timeseries.pdf')
fig.savefig('fig_deployment_timeseries.png', dpi=200)
print({k: round(v, 3) for k, v in mae.items()}, {k: round(v, 3) for k, v in rr.items()}, 'lim', lim, 'big', len(big))
