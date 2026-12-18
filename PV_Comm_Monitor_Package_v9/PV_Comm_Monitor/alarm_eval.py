"""Alarm-logic evaluation (revision): onset / recovery / change delays, false alarms on normal days and
fault onsets during a 10-slot outage, for four policies; counts and 95% intervals.
Usage: python alarm_eval.py <dataset.csv> <out.json>
Policies: persist = history kept across outages (v8 dashboard), flush = windows cleared when an outage is declared,
hyst3 / hyst6 = flush plus hysteresis: the confirmed class changes only after 3 / 6 consecutive valid records agree."""
import sys, json, time
import numpy as np, pandas as pd
import pvmon_core as C

CSV, OUT = sys.argv[1], sys.argv[2]; t0 = time.time()
d = C.load_clean(CSV); y = d['Label'].values; F = C.build_features(d); fold = C.week_folds(d)
trn = fold != C.HOLDOUT_FOLD
model = C.make_model().fit(F.loc[trn, C.FEATURES].values, y[trn])
H = d[fold == C.HOLDOUT_FOLD].copy(); H['day'] = list(zip(H['ts'].dt.month, H['ts'].dt.day))
rec = {lab: g.set_index('ts') for lab, g in H.groupby('Label')}
dayidx = {lab: {} for lab in rec}
for lab, g in rec.items():
    for ts, dd in zip(g.index, g['day']): dayidx[lab].setdefault(dd, []).append(ts)
days = sorted(set(H['day'])); NAME = {0: 'Normal', 1: 'Soiling', 2: 'DC wiring', 3: 'Inverter'}
POL = {'persist': (False, 1), 'flush': (True, 1), 'hyst3': (True, 3), 'hyst6': (True, 6)}

def seq_for(day, A, B, k):
    common = sorted(set.intersection(*[set(dayidx[l].get(day, [])) for l in range(4)]))
    out = [(ts, {c: float(rec[A if t < k else B].loc[ts][c]) for c in C.RAW}) for t, ts in enumerate(common)]
    return out

def run(seq, outage, flush, md):
    """Features do not depend on predictions, so all valid records of the day are predicted in one batch."""
    fz = C.Featurizer(); mon = C.ChannelMonitor(); n = len(seq); rows = []; slots = []; fl_before = set()
    for t, (ts, v) in enumerate(seq):
        miss = outage is not None and outage[0] <= t < outage[0] + outage[1]
        c = mon.update(t, not miss, True)
        if c == 4 and flush and mon.miss == mon.th: fz = C.Featurizer(); fl_before.add(len(rows))
        if miss: continue
        rows.append(fz.update(ts, v)); slots.append(t)
    P = model.predict_proba(np.asarray(rows)); cl = model.classes_
    cf = C.Confirmer(12, md); conf = [None] * n; inst = [None] * n
    for j, t in enumerate(slots):
        if j in fl_before: cf.reset()
        inst[t] = int(cl[int(np.argmax(P[j]))]); conf[t] = int(cl[cf.update(seq[t][0], P[j])])
    return conf, inst

def stable_delay(out, k, tgt):
    ok = [o is None or o == tgt for o in out]
    for t in range(k, len(out)):
        if out[t] == tgt and all(ok[t:]): return sum(o is not None for o in out[k:t])
    return None
def first_delay(out, k, tgt):
    for t in range(k, len(out)):
        if out[t] == tgt: return sum(o is not None for o in out[k:t])
    return None

def wilson(k, n, z=1.96):
    if n == 0: return [None, None]
    p = k / n; den = 1 + z * z / n; c = (p + z * z / (2 * n)) / den; h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return [float(max(0, c - h)), float(min(1, c + h))]

def cluster_ci(items, B=2000, seed=0):
    """items: list of (day, success 0/1); percentile bootstrap resampling days."""
    ds = sorted(set(i[0] for i in items)); by = {x: [i[1] for i in items if i[0] == x] for x in ds}
    rng = np.random.default_rng(seed); out = []
    for _ in range(B):
        pick = rng.integers(0, len(ds), len(ds)); v = [s for p in pick for s in by[ds[p]]]; out.append(np.mean(v))
    return [float(np.percentile(out, 2.5)), float(np.percentile(out, 97.5))]

def frac(items):
    n = len(items); k = sum(s for _, s in items)
    return {'k': int(k), 'n': int(n), 'frac': k / n if n else None, 'wilson': wilson(k, n), 'cluster_ci': cluster_ci(items) if n else None}

# ---- transitions without outage: all 12 ordered pairs, days with >= 16 common records ----
GROUPS = {'onset': [(0, b) for b in (1, 2, 3)], 'recovery': [(a, 0) for a in (1, 2, 3)],
          'fault_to_fault': [(a, b) for a in (1, 2, 3) for b in (1, 2, 3) if a != b]}
R = {'policies': {k: {'flush': v[0], 'min_dur': v[1]} for k, v in POL.items()}, 'groups': {}, 'outage': {}}
ok_days = {}
for day in days:
    n = len(set.intersection(*[set(dayidx[l].get(day, [])) for l in range(4)])); ok_days[day] = n
D16 = [x for x in days if ok_days[x] >= 16]; D25 = [x for x in days if ok_days[x] >= 25]
R['days'] = {'holdout_days': len(days), 'days_ge16': len(D16), 'days_ge25': len(D25)}
for g, prs in GROUPS.items():
    R['groups'][g] = {}
    for pol in ('persist', 'hyst3', 'hyst6'):
        fl, md = POL[pol]; first = []; stab = []; ifirst = []; istab = []; cstab = []
        for (A, B) in prs:
            for day in D16:
                k = ok_days[day] // 2; seq = seq_for(day, A, B, k); conf, inst = run(seq, None, fl, md)
                f = first_delay(conf, k, B); s = stable_delay(conf, k, B)
                first.append((day, f)); stab.append((day, s)); ifirst.append((day, first_delay(inst, k, B))); istab.append((day, stable_delay(inst, k, B)))
        def summ(lst):
            v = [x for _, x in lst if x is not None]
            return {'n': len(lst), 'within_day': frac([(dd, int(x is not None)) for dd, x in lst]),
                    'median': float(np.median(v)) if v else None, 'p90': float(np.percentile(v, 90)) if v else None}
        R['groups'][g][pol] = {'conf_first': summ(first), 'conf_stable': summ(stab)}
        if pol == 'persist': R['groups'][g]['instant'] = {'first': summ(ifirst), 'stable': summ(istab)}
    print(g, round(time.time() - t0), 's', flush=True)

# ---- transitions across a 10-slot outage that starts two slots before the change ----
for g, prs in GROUPS.items():
    R['outage'][g] = {}
    for pol, (fl, md) in POL.items():
        items = []; first = []
        for (A, B) in prs:
            for day in D25:
                k = ok_days[day] // 2; seq = seq_for(day, A, B, k); os_ = k - 2; recon = os_ + 10
                conf, _ = run(seq, (os_, 10), fl, md); s = stable_delay(conf, recon, B); f = first_delay(conf, recon, B)
                items.append((day, int(f is not None))); first.append((day, int(s is not None)))
        R['outage'][g][pol] = {'reaches_new_state': frac(items), 'stable_to_end_of_day': frac(first)}
    print('outage', g, round(time.time() - t0), 's', flush=True)

# ---- false alarms on Normal-only days ----
R['false_alarms'] = {}
for pol, md in (('persist', 1), ('hyst3', 3), ('hyst6', 6)):
    ndays = 0; adays = []; ev = 0; ar = 0; nrec = 0
    for day in D16:
        n = ok_days[day]; seq = seq_for(day, 0, 0, n); conf, _ = run(seq, None, POL[pol][0], md); al = np.array([c != 0 for c in conf])
        e = int((al[1:] & ~al[:-1]).sum() + al[0]); ev += e; ar += int(al.sum()); nrec += n; ndays += 1; adays.append((day, int(e > 0)))
    R['false_alarms'][pol] = {'days': ndays, 'days_with_alarm': frac(adays), 'episodes': ev, 'episodes_per_100h': ev / (nrec * .5) * 100, 'record_rate': ar / nrec, 'hours': nrec * .5}
    print('fa', pol, R['false_alarms'][pol]['days_with_alarm']['frac'], round(time.time() - t0), 's', flush=True)

# ---- channel-rule threshold sensitivity (no classifier): packet-loss bursts vs outage, declaration delay ----
V = H.sort_values(['Label', 'ts'], kind='stable')[C.RAW].values.astype(float)
R['threshold_sensitivity'] = {}
for th in (3, 4, 5, 6, 8):
    res = {}
    for nm in ('loss10', 'loss30', 'outage20'):
        accs = []; 
        for sd in range(20):
            truth, recv, vals, crc = C.impair(nm, V, np.random.default_rng(sd)); mon = C.ChannelMonitor(th)
            lab = np.array([mon.update(t, recv[t], crc[t]) for t in range(len(V))]); imp = truth > 0
            accs.append((lab[imp] == truth[imp]).mean())
        res[nm] = float(np.mean(accs))
    res['declaration_delay_hours'] = th * 0.5; R['threshold_sensitivity'][str(th)] = res
json.dump(R, open(OUT, 'w'), indent=1); print('done', round(time.time() - t0), 's')
