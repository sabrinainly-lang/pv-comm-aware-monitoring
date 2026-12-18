"""Decision-based comparison of the gate with other ways of handling unreliable records (reviewer 2, point 2).
Usage: python baseline_eval.py <dataset.csv> <out.json> [n_seeds]
Methods on the held-out stream (fold 0) under the six channel conditions:
 gate        - rejected slots get an alert and no electrical label (paper)
 zero, sent  - missing record replaced by zeros / by the -1 marker, classified like any other record
 locf        - last received value held
 interp      - linear interpolation between received neighbours (offline, non-causal: an upper bound for imputation)
 each of them optionally with a confidence reject option (label only if max class probability >= tau)
 nodata5     - classifier trained with a fifth 'no data' class on records marked -1 (works only if the marker reaches the classifier)
Cost model: a wrong label costs c, a slot without label costs 1, a correct label 0; c_star = break-even c of the gate against a method."""
import sys, json, time
import numpy as np, pandas as pd
import pvmon_core as C

CSV, OUT = sys.argv[1], sys.argv[2]; NSEED = int(sys.argv[3]) if len(sys.argv) > 3 else 20; t0 = time.time()
d = C.load_clean(CSV); y = d['Label'].values; F = C.build_features(d); fold = C.week_folds(d)
trn = fold != C.HOLDOUT_FOLD
model = C.make_model().fit(F.loc[trn, C.FEATURES].values, y[trn])
H = C.holdout_stream_records(d); VH = H[C.RAW].values.astype(float); yh = H['Label'].values; tsh = H['ts']; n = len(H)
blk = (H['Label'].values[1:] != H['Label'].values[:-1]).nonzero()[0] + 1; blocks = np.split(np.arange(n), blk)
TAUS = [0, .5, .6, .7, .8, .9, .95, .99, .999]

def predict_stream(vals, use, model_=model):
    """vals: (n,7) payloads seen by the classifier; use: bool mask of slots that are fed to the classifier. Returns label (-1 = none) and confidence."""
    fz = C.Featurizer(); rows = []; idx = []
    for t in range(n):
        if not use[t]: continue
        rows.append(fz.update(tsh.iloc[t], dict(zip(C.RAW, vals[t])))); idx.append(t)
    P = model_.predict_proba(np.asarray(rows)); lab = -np.ones(n, int); conf = np.zeros(n)
    lab[idx] = model_.classes_[P.argmax(1)]; conf[idx] = P.max(1)
    return lab, conf

def fills(vals, recv, crc_ok):
    """Payloads for the ungated methods. A corrupted frame is not detected without a checksum, so it passes through unchanged."""
    out = {}; v = np.array([C.safe_values(x) for x in vals])
    z = v.copy(); z[~recv] = 0; out['zero'] = z
    s = v.copy(); s[~recv] = -1; out['sent'] = s
    l = v.copy(); last = VH[0].copy()
    for t in range(n):
        if recv[t]: last = v[t]
        else: l[t] = last
    out['locf'] = l
    it = v.copy()
    for b in blocks:
        r = b[recv[b]]
        if len(r) == 0: continue
        for j in range(7): it[b, j] = np.interp(b, r, v[r, j])
    out['interp'] = it
    return out

def score(lab, conf, tau):
    has = (lab >= 0) & (conf >= tau); ok = has & (lab == yh)
    return float(ok.mean()), float((has & ~ok).mean())          # correct / wrong over all slots

R = {'n_seeds': NSEED, 'taus': TAUS, 'scenarios': {}}
for name in ['clean'] + C.SCENARIOS:
    acc = {}; cnt = 0
    for sd in range(NSEED if name != 'clean' else 1):
        truth, recv, vals, crc_ok = C.impair(name, VH, np.random.default_rng(sd)); cnt += 1
        gate_use = recv & crc_ok
        # frames actually sent (intentional down-sampling is not a loss)
        sent = np.ones(n, bool) if not name.startswith('down') else recv.copy()
        res = {}
        lab, conf = predict_stream(vals, gate_use); res['gate'] = [score(lab, conf, t) for t in TAUS]
        res['coverage_gate'] = float(gate_use.mean()); res['sent_frac'] = float(sent.mean()); res['gate_of_sent'] = float(gate_use.sum() / sent.sum())
        # the gate is not changed by the noise condition; the ungated methods see the corrupted payload (no checksum)
        raw_use = np.ones(n, bool)
        for k, v in fills(vals, recv, crc_ok).items():
            lab, conf = predict_stream(v, raw_use); res[k] = [score(lab, conf, t) for t in TAUS]
        for k, v in res.items():
            acc.setdefault(k, []).append(v)
    R['scenarios'][name] = {k: np.mean(v, axis=0).tolist() if isinstance(v[0], list) else float(np.mean(v)) for k, v in acc.items()}
    R['scenarios'][name]['sd'] = {k: (np.std(v, axis=0, ddof=1).tolist() if len(v) > 1 else np.zeros_like(np.array(v[0])).tolist()) for k, v in acc.items() if isinstance(v[0], list)}
    R['scenarios'][name]['sd_gate_correct'] = float(np.std([a[0][0] for a in acc['gate']], ddof=1)) if len(acc['gate']) > 1 else 0.0
    print(name, round(time.time() - t0), 's', flush=True)

# break-even cost ratio (cost of a wrong label relative to a slot without label)
R['break_even'] = {}
for name, s in R['scenarios'].items():
    if name == 'clean': continue
    cg, wg = s['gate'][0]; miss = 1 - (cg + wg); out = {}
    for k in ('zero', 'sent', 'locf', 'interp'):
        ck, wk = s[k][0]; out[k] = (miss / (wk - wg)) if wk > wg else None
    R['break_even'][name] = {'gate_missing': miss, 'c_star': out}

# ---- fifth 'no data' class ----
rng = np.random.default_rng(0); d2 = d.copy(); lab2 = y.copy(); sel = rng.random(len(d2)) < .1
d2.loc[sel, C.RAW] = -1.0; lab2[sel] = 4
F2 = C.build_features(d2.assign(Label=y))               # windows follow the real order of the streams; the marked records carry the -1 payload
m5 = C.make_model().fit(F2.loc[trn, C.FEATURES].values, lab2[trn])
R['nodata5'] = {}
for name in ('loss10', 'loss30', 'down5', 'outage20'):
    rr = []
    for sd in range(NSEED):
        truth, recv, vals, crc_ok = C.impair(name, VH, np.random.default_rng(sd)); v = np.array([C.safe_values(x) for x in vals]); o = {}
        for fl in ('sent', 'locf'):
            x = fills(vals, recv, crc_ok)[fl]; lab, conf = predict_stream(x, np.ones(n, bool), m5)
            o[fl] = {'missing_flagged': float((lab[~recv] == 4).mean()), 'valid_correct': float((lab[recv] == yh[recv]).mean()), 'valid_false_nodata': float((lab[recv] == 4).mean())}
        rr.append(o)
    R['nodata5'][name] = {fl: {k: float(np.mean([r[fl][k] for r in rr])) for k in rr[0][fl]} for fl in ('sent', 'locf')}
print(json.dumps(R['nodata5']))
json.dump(R, open(OUT, 'w'), indent=1); print('done', round(time.time() - t0), 's')
