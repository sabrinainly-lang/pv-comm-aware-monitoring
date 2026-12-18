"""Chronological split (train January-October, test November-December): spread over 5 network initializations.
Usage: python chrono_seeds.py <clean_dataset.csv> <out.json>"""
import sys, json
import numpy as np
import pvmon_core as C
d = C.load_clean(sys.argv[1]); y = d['Label'].values; F = C.build_features(d); tr, te = C.split_chronological(d, 10)
R = {}
for nm, cols in (('final', C.FEATURES), ('raw', C.RAW)):
    a = [float((C.make_model(s).fit(F.loc[tr, cols].values, y[tr]).predict(F.loc[te, cols].values) == y[te]).mean()) for s in (42, 0, 1, 2, 3)]
    R[nm] = {'seeds_42_0_1_2_3': a, 'mean': float(np.mean(a)), 'min': float(min(a)), 'max': float(max(a))}; print(nm, R[nm], flush=True)
json.dump(R, open(sys.argv[2], 'w'), indent=1)
