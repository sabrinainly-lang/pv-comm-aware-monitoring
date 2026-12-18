"""Emulated link test: sender -> impairment proxy -> receiver over real UDP sockets on localhost.
Time-compressed: one 30-min slot = SLOT seconds of wall-clock time. The receiver measures real arrival times with the system clock;
a frame counts for slot k only if it arrives before the end of slot k's window (late frames and duplicates are discarded).
Impairments are scheduled by a seeded plan, the proxy applies them to real packets (drop, bit flips, delay/jitter, duplication, reordering).
Usage: python linkemu.py <clean_dataset.csv> <out.json> [n_slots] [slot_ms]
This is NOT MQTT and not a wireless channel; it emulates the impairments on a local socket path."""
import sys, json, time, socket, struct, zlib, heapq, multiprocessing as mp, pickle, os, tempfile
import numpy as np, pandas as pd
import pvmon_core as C

CSV, OUT = sys.argv[1], sys.argv[2]
N = int(sys.argv[3]) if len(sys.argv) > 3 else 3000
SLOT = (float(sys.argv[4]) if len(sys.argv) > 4 else 8.0) / 1000.0
FMT = '<I7d'; PK = struct.Struct('<I7dI')          # seq, 7 payload doubles, crc32 of payload
P_SEND, P_PROXY, P_RECV = 47211, 47212, 47213
HOST = '127.0.0.1'

def plan_for(name, n, rng):
    """per-sequence plan: skip (sender), drop, flip, delay (in slots), dup, outage mask"""
    skip = np.zeros(n, bool); drop = np.zeros(n, bool); flip = np.zeros(n, bool); delay = np.zeros(n); dup = np.zeros(n, bool)
    if name.startswith('loss'):
        p = {'loss10': .0556, 'loss30': .2143}[name]; drop = C.gilbert(rng, n, p, .5)
    elif name == 'noise20': flip = rng.random(n) < .2
    elif name == 'down5': off = rng.integers(0, 5); skip = (np.arange(n) % 5) != off
    elif name == 'outage20':
        L = 20
        for st in rng.choice(np.arange(0, n - L, 2 * L), size=int(.1 * n / L), replace=False): drop[st:st + L] = True
    elif name == 'jit_mild': delay = rng.random(n) * 0.5
    elif name == 'jit_heavy': delay = rng.random(n) * 1.5
    elif name == 'dup10': dup = rng.random(n) < .1
    elif name == 'reorder10': delay = np.where(rng.random(n) < .1, 2.5, 0.0)
    elif name != 'clean': raise ValueError(name)
    return dict(skip=skip, drop=drop, flip=flip, delay=delay, dup=dup)

def sender(V, plan, t0):
    s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    for k in range(len(V)):
        if plan['skip'][k]: continue
        dt = t0 + k * SLOT - time.monotonic()
        if dt > 0.002: time.sleep(dt - 0.001)
        while time.monotonic() < t0 + k * SLOT: pass
        pay = np.asarray(V[k], dtype=np.float64).tobytes()
        s.sendto(PK.pack(k, *V[k], zlib.crc32(pay)), (HOST, P_PROXY))
    s.close()

def proxy(plan, rng_seed, t0, n, stop_at):
    rng = np.random.default_rng(rng_seed)
    s_in = socket.socket(socket.AF_INET, socket.SOCK_DGRAM); s_in.bind((HOST, P_PROXY))
    s_out = socket.socket(socket.AF_INET, socket.SOCK_DGRAM); heap = []; cnt = 0
    while time.monotonic() < stop_at:
        now = time.monotonic(); to = (heap[0][0] - now) if heap else 0.05
        s_in.settimeout(max(0.0005, min(0.05, to)))
        try:
            data, _ = s_in.recvfrom(256)
            seq = struct.unpack_from('<I', data)[0]
            if not plan['drop'][seq]:
                b = bytearray(data)
                if plan['flip'][seq]:
                    for _ in range(rng.integers(1, 4)):
                        k = int(rng.integers(0, 56 * 8)); b[4 + k // 8] ^= 1 << (k % 8)
                rel = time.monotonic() + plan['delay'][seq] * SLOT
                heapq.heappush(heap, (rel, cnt, bytes(b))); cnt += 1
                if plan['dup'][seq]: heapq.heappush(heap, (rel + 0.3 * SLOT, cnt, bytes(b))); cnt += 1
        except socket.timeout: pass
        while heap and heap[0][0] <= time.monotonic():
            _, _, b = heapq.heappop(heap); s_out.sendto(b, (HOST, P_RECV))

def receiver(path, n, stop_at, ready):
    s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM); s.bind((HOST, P_RECV)); s.settimeout(0.05); rec = []
    ready.set()
    while time.monotonic() < stop_at:
        try: data, _ = s.recvfrom(256)
        except socket.timeout: continue
        now = time.monotonic()
        if len(data) != PK.size: continue
        u = PK.unpack(data); rec.append((now, u[0], np.array(u[1:8]), u[8], zlib.crc32(data[4:60]) == u[8]))
    pickle.dump(rec, open(path, 'wb'))

def run_link(name, V, seed):
    rng = np.random.default_rng(seed); plan = plan_for(name, len(V), rng)
    ready = mp.Event(); path = tempfile.mktemp(suffix='.pkl')
    t0 = time.monotonic() + 0.6; stop = t0 + len(V) * SLOT + 0.6
    ps = [mp.Process(target=receiver, args=(path, len(V), stop, ready)), mp.Process(target=proxy, args=(plan, seed + 1000, t0, len(V), stop))]
    for p in ps: p.start()
    ready.wait(); time.sleep(0.2)
    sp = mp.Process(target=sender, args=(V, plan, t0)); sp.start(); sp.join()
    for p in ps: p.join()
    rec = pickle.load(open(path, 'rb')); os.remove(path)
    n = len(V); recv = np.zeros(n, bool); crc_ok = np.ones(n, bool); vals = V.copy(); late = dup = reord = 0; seen = set(); mx = -1
    for now, seq, pay, crc, ok in rec:
        if seq >= n: continue
        if seq in seen: dup += 1
        elif seq < mx: reord += 1
        mx = max(mx, seq)
        if now < t0 + (seq + 1) * SLOT and seq not in seen:
            recv[seq] = True; crc_ok[seq] = ok; vals[seq] = pay; seen.add(seq)
        elif seq not in seen: late += 1
        else: pass
    # ground truth from the plan (what the emulator did to each slot)
    truth = np.zeros(n, int); amb = np.zeros(n, bool)
    truth[plan['skip']] = 3; truth[plan['drop']] = 1
    truth[plan['flip'] & ~plan['drop'] & ~plan['skip']] = 2
    lateplan = (plan['delay'] > 1.1) & ~plan['drop'] & ~plan['skip']; truth[lateplan] = 1
    amb = (plan['delay'] > 0.9) & (plan['delay'] <= 1.1)
    if name == 'outage20': truth[plan['drop']] = 4
    return truth, recv, crc_ok, vals, amb, dict(arrivals=len(rec), dup_copies=dup, out_of_order=reord, late_discarded=late, sent=int((~plan['skip']).sum()))

if __name__ == '__main__':
    d = C.load_clean(CSV); y = d['Label'].values; F = C.build_features(d); fold = C.week_folds(d)
    trn = fold != C.HOLDOUT_FOLD
    model = C.make_model().fit(F.loc[trn, C.FEATURES].values, y[trn])
    H = C.holdout_stream_records(d).iloc[:N].reset_index(drop=True); VH = H[C.RAW].values.astype(float); yh = H['Label'].values; tsh = H['ts']
    def gated_pred(recv, crc_ok, vals):
        fz = C.Featurizer(); pred = -np.ones(len(H), int); rows = []; idx = []
        for t in range(len(H)):
            if not (recv[t] and crc_ok[t]): continue
            rows.append(fz.update(tsh.iloc[t], dict(zip(C.RAW, C.safe_values(vals[t]))))); idx.append(t)
        pred[idx] = model.predict(np.asarray(rows)); return pred
    R = {'n_slots': len(H), 'slot_ms': SLOT * 1000, 'runs': {}}
    for name in ['clean', 'loss10', 'loss30', 'noise20', 'down5', 'outage20', 'jit_mild', 'jit_heavy', 'dup10', 'reorder10']:
        t1 = time.time(); truth, recv, crc_ok, vals, amb, st = run_link(name, VH, 0)
        mon = C.ChannelMonitor(); lab = np.array([mon.update(t, recv[t], crc_ok[t]) for t in range(len(H))])
        ok = ~amb; imp = (truth > 0) & ok; clean = (truth == 0) & ok
        acc = lab == 0; pg = gated_pred(recv, crc_ok, vals)
        r = dict(st, impaired=int(imp.sum()), det=float((lab[imp] > 0).mean()) if imp.any() else None,
                 type_acc=float((lab[imp] == truth[imp]).mean()) if imp.any() else None,
                 false_alarm=float((lab[clean] > 0).mean()), coverage=float(acc.mean()),
                 acc_accepted=float((pg[acc] == yh[acc]).mean()), ambiguous=int(amb.sum()),
                 clean_in_time=float(recv[clean].mean()), wall_s=round(time.time() - t1, 1))
        R['runs'][name] = r; print(name, {k: (round(v, 3) if isinstance(v, float) else v) for k, v in r.items()}, flush=True)
    json.dump(R, open(OUT, 'w'), indent=1)
