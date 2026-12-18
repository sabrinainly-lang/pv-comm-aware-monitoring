"""Figures 2 and 6 of the paper from the main dataset and results.json. Usage: python make_figures.py <dataset.csv> <results.json> <outdir>"""
import sys, json, os
import numpy as np, pandas as pd
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
import pvmon_core as C
ds, rj, out = sys.argv[1:4]
d = C.load_clean(ds); R = json.load(open(rj))
names = ['Normal Operation', 'Soiling Fault (25% loss)', 'DC Wiring Fault (10% loss)', 'Inverter limit (6 kW unit)']; cols = ['#1f77b4', '#ff7f0e', '#d62728', '#2ca02c']
day = pd.Timestamp('2019-05-07'); g = d[d.ts.dt.normalize() == day]
fig, ax = plt.subplots(figsize=(6.2, 3.3), dpi=200)
stats = {}
for lab in range(4):
    s = g[g.Label == lab]; ax.plot(s.ts.dt.hour + s.ts.dt.minute / 60, s.P, color=cols[lab], label=names[lab], lw=1.6)
    stats[lab] = float(s.P.sum())
ax.set_xlabel('Time label of the SAM export (h)'); ax.set_ylabel('System power generated (kW)'); ax.set_title('Scenario power on 2019-05-07 (same weather)', fontsize=9)
ax.grid(alpha=.25); ax.legend(fontsize=7, frameon=False, loc='lower center'); fig.tight_layout(); fig.savefig(os.path.join(out, 'fig2_power_day.png')); plt.close(fig)
red = {lab: 100 * (1 - stats[lab] / stats[0]) for lab in (1, 2, 3)}; print('day energy reduction %', red)
cm = np.array(R['cv_rf']['confusion'])
fig, ax = plt.subplots(figsize=(4.8, 3.8), dpi=200)
im = ax.imshow(cm, cmap='Blues'); lab4 = ['Normal', 'Soiling', 'DC Wiring', 'Inverter']
ax.set_xticks(range(4)); ax.set_yticks(range(4)); ax.set_xticklabels(lab4, fontsize=7); ax.set_yticklabels(lab4, fontsize=7)
for i in range(4):
    for j in range(4): ax.text(j, i, str(cm[i, j]), ha='center', va='center', fontsize=8, color='white' if cm[i, j] > cm.max() / 2 else 'black')
ax.set_xlabel('Predicted class'); ax.set_ylabel('Actual class'); fig.colorbar(im, ax=ax); fig.tight_layout(); fig.savefig(os.path.join(out, 'fig6_confusion.png')); plt.close(fig)
# statistics used in the text
h = d[d.GHI > 400]; r = {lab: float((h[h.Label == lab].DC / h[h.Label == lab].GHI).mean()) for lab in range(4)}
print('DC/GHI mean ratio vs normal (GHI>400):', {lab: round(100 * (r[lab] / r[0] - 1), 1) for lab in (1, 2, 3)})
m = d[d.Label == 0].copy(); m['mon'] = m.ts.dt.month; gh = d[d.Label == 0].groupby(d.ts.dt.month).GHI.sum() * 0  # placeholder
print('records', len(d), d.groupby('Label').size().to_dict(), 'weeks', ((d.ts.dt.dayofyear - 1) // 7).nunique())
print('clip nonzero share by class', {int(l): round(float((d[d.Label == l].clp.abs() > 1e-6).mean()), 3) for l in range(4)}, 'max', float(d.clp.max()))
