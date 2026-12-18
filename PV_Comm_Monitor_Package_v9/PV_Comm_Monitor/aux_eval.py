"""Auxiliary comparisons on the main dataset (Table IX rows that evaluate.py does not cover).
Week-blocked and chronological accuracy of Random Forest and default gradient boosting, and the Random Forest baseline on a random
80/20 split. Usage: python aux_eval.py <clean_dataset.csv> <out.json>"""
import sys, json
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import f1_score
import pvmon_core as C
d = C.load_clean(sys.argv[1]); y = d['Label'].values; F = C.build_features(d); fold = C.week_folds(d)
mods = {'rf': lambda: C.make_rf(), 'hgb_default': lambda: HistGradientBoostingClassifier(random_state=42)}
R = {}
tr, te = C.split_chronological(d, 10)
for nm, mk in mods.items():
    for fn, cols in (('final', C.FEATURES), ('raw', C.RAW)):
        p = np.zeros(len(y), int)
        for k in range(C.N_FOLDS):
            t = fold != k; p[~t] = mk().fit(F.loc[t, cols].values, y[t]).predict(F.loc[~t, cols].values)
        R[f'{nm}_blocked_{fn}'] = {'acc': float((p == y).mean()), 'macro_f1': float(f1_score(y, p, average='macro'))}
        m = mk().fit(F.loc[tr, cols].values, y[tr]); R[f'{nm}_chrono_{fn}'] = float((m.predict(F.loc[te, cols].values) == y[te]).mean())
        print(nm, fn, R[f'{nm}_blocked_{fn}'], R[f'{nm}_chrono_{fn}'], flush=True)
Xa, Xb, ya, yb = train_test_split(F[C.RAW].values, y, test_size=.2, random_state=42, stratify=y)
p = C.make_rf().fit(Xa, ya).predict(Xb)
R['rf_raw_random_split'] = {'n_test': int(len(yb)), 'acc': float((p == yb).mean()), 'macro_f1': float(f1_score(yb, p, average='macro'))}
json.dump(R, open(sys.argv[2], 'w'), indent=1); print(R['rf_raw_random_split'])
