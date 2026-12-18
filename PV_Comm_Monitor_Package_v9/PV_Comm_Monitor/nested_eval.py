"""Nested week-blocked model selection (reviewer 2, point 6): the classifier is chosen inside each outer training set
by an inner week-blocked 4-fold CV; the outer test fold is never used for the choice.
Usage: python nested_eval.py <dataset.csv> <out.json>"""
import sys, json, time
import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier, ExtraTreesClassifier, RandomForestClassifier
import pvmon_core as C

CSV, OUT = sys.argv[1], sys.argv[2]; t0 = time.time()
d = C.load_clean(CSV); y = d['Label'].values; F = C.build_features(d)[C.FEATURES].values
wk = ((d['ts'].dt.dayofyear - 1) // 7).values; outer = wk % 5
CAND = {'MLP (64, 32)': lambda: C.make_model(), 'gradient boosting': lambda: HistGradientBoostingClassifier(random_state=42),
        'extra trees': lambda: ExtraTreesClassifier(200, random_state=42, n_jobs=2), 'Random Forest': lambda: RandomForestClassifier(100, random_state=42, n_jobs=2)}
R = {'outer': [], 'candidates': list(CAND)}; pred = np.zeros(len(y), int); outer_all = {k: np.zeros(len(y), int) for k in CAND}
for k in range(5):
    tr = outer != k; idx = np.flatnonzero(tr); wtr = wk[idx]; inner = (wtr // 5) % 4        # 4 inner folds of whole weeks
    sc = {}
    for nm, mk in CAND.items():
        a = []
        for j in range(4):
            m = mk().fit(F[idx[inner != j]], y[idx[inner != j]]); a.append((m.predict(F[idx[inner == j]]) == y[idx[inner == j]]).mean())
        sc[nm] = float(np.mean(a))
    best = max(sc, key=sc.get)
    for nm, mk in CAND.items():
        m = mk().fit(F[tr], y[tr]); outer_all[nm][~tr] = m.predict(F[~tr])
        if nm == best: pred[~tr] = outer_all[nm][~tr]
    R['outer'].append({'fold': k, 'inner_scores': sc, 'selected': best, 'outer_acc': float((pred[~tr] == y[~tr]).mean())})
    print(k, best, sc, round(time.time() - t0), 's', flush=True)
R['nested_acc'] = float((pred == y).mean()); R['per_candidate_outer_acc'] = {nm: float((p == y).mean()) for nm, p in outer_all.items()}
R['selection_counts'] = {nm: sum(o['selected'] == nm for o in R['outer']) for nm in CAND}
json.dump(R, open(OUT, 'w'), indent=1); print(R['nested_acc'], R['per_candidate_outer_acc'])
