"""Physical expected-power residual trial (reviewer 2, point 3).
Usage: python physical_trial.py <dataset.csv> <manifest.csv> <out.json>
Feature sets: base (the 16 features of the paper), phys (residuals to a temperature-corrected expected DC power, no time,
no clipping variable), phys+time, phys+raw. Evaluated by week-blocked CV, chronological split and on the severity/second-site stress data."""
import sys, json, time
import numpy as np, pandas as pd
from sklearn.metrics import confusion_matrix, f1_score
import pvmon_core as C, physmodel as P

CSV, MAN, OUT = sys.argv[1:4]; t0 = time.time()
d = C.load_clean(CSV); y = d['Label'].values; Fb = C.build_features(d); fold = C.week_folds(d)
# commissioning calibration: normal run of the plant at the main site (GHI > 0)
nm = d[d['Label'] == 0]; coef, rmse, mape = P.calibrate(nm, 'w1')
R = {'calibration': {'a_kW_per_kWm2': float(coef[0]), 'b_kW_per_kWm2_per_C': float(coef[1]), 'gamma_per_C': float(coef[1] / coef[0]), 'rmse_kW': rmse, 'mape_normal': mape, 'NOCT': P.NOCT, 'tilt': P.TILT}}
parts = []
for lab, g in d.groupby('Label', sort=True): parts.append(P.phys_features(g, 'w1', coef))
Fp = pd.concat(parts).loc[d.index]
SETS = {'base (16 features)': (Fb, C.FEATURES), 'phys': (Fp, P.PHYS), 'phys + time': (Fp, P.PHYS + ['hour', 'decl']),
        'phys + raw seven': (pd.concat([Fp, d[C.RAW]], axis=1), P.PHYS + C.RAW), 'base without time and clipping': (Fb, [f for f in C.FEATURES if f not in ('hour', 'decl', 'clp', 'clp_DC')])}
R['main'] = {}
for nm_, (F, fe) in SETS.items():
    p = np.zeros(len(y), int)
    for k in range(C.N_FOLDS):
        tr = fold != k; m = C.make_model().fit(F.loc[tr, fe].values, y[tr]); p[~tr] = m.predict(F.loc[~tr, fe].values)
    tr, te = C.split_chronological(d, 10); m = C.make_model().fit(F.loc[tr, fe].values, y[tr]); pc = m.predict(F.loc[te, fe].values)
    R['main'][nm_] = {'cv_acc': float((p == y).mean()), 'cv_macro_f1': float(f1_score(y, p, average='macro')), 'chrono_acc': float((pc == y[te]).mean()),
                      'confusion': confusion_matrix(y, p).tolist()}
    print(nm_, R['main'][nm_]['cv_acc'], R['main'][nm_]['chrono_acc'], round(time.time() - t0), 's', flush=True)

# ---- stress data: same design as severity_eval.py ----
man = pd.read_csv(MAN); parts = []
for _, r in man.iterrows():
    s = pd.read_csv(r['file']).rename(columns={v: k for k, v in C.SRC_COLS.items()}); s['ts'] = C.parse_ts(s['ts'])
    s = s[C.RAW + ['ts']].copy(); s['Label'] = int(r['label']); s = s[s['GHI'] > 0].reset_index(drop=True)
    Fs = C.build_features(s); Ps = P.phys_features(s, r['weather'], coef); A = pd.concat([Fs, Ps.drop(columns=['hour', 'decl']), s[C.RAW].add_prefix('raw_')], axis=1)
    A = A.loc[:, ~A.columns.duplicated()]
    A['y'] = s['Label'].values; A['severity'] = r['severity']; A['weather'] = r['weather']; A['file'] = r['file']
    A['role'] = np.where(C.week_folds(s) == C.HOLDOUT_FOLD, 'test', 'train') if r['role'] == 'weeks' else r['role']
    parts.append(A)
A = pd.concat(parts, ignore_index=True); tr = A[A['role'] == 'train']; te = A[A['role'] == 'test']
R['stress'] = {'n_train': int(len(tr)), 'n_test': int(len(te))}
for nm_, (F, fe) in SETS.items():
    if nm_ == 'phys + raw seven': fe = P.PHYS + C.RAW
    m = C.make_model().fit(tr[fe].values, tr['y'].values); pr = m.predict(te[fe].values); t_ = te.assign(pred=pr)
    ok = t_['pred'] == t_['y']
    R['stress'][nm_] = {'acc': float(ok.mean()), 'macro_f1': float(f1_score(t_['y'], t_['pred'], average='macro')),
        'tripoli_acc': float(ok[t_['weather'] == 'w1'].mean()), 'sebha_acc': float(ok[t_['weather'] == 'w2'].mean()),
        'sebha_normal_recall': float(ok[(t_['weather'] == 'w2') & (t_['y'] == 0)].mean()), 'sebha_faults_acc': float(ok[(t_['weather'] == 'w2') & (t_['y'] > 0)].mean()),
        'tripoli_normal_heldout_recall': float(ok[(t_['weather'] == 'w1') & (t_['y'] == 0)].mean()),
        'confusion': confusion_matrix(t_['y'], t_['pred'], labels=[0, 1, 2, 3]).tolist(),
        'per_scenario': {f"{int(k[0])}|{k[1]}|{k[2]}": float(v) for k, v in ok.groupby([t_['y'], t_['severity'], t_['weather']]).mean().items()}}
    print('stress', nm_, R['stress'][nm_]['acc'], round(time.time() - t0), 's', flush=True)
json.dump(R, open(OUT, 'w'), indent=1)
