"""v4 on real data, or v3+v4 jointly on shuffled data. Usage: ell_run.py <out dir> <workers> [real|white|block] [numbers file]"""
import json, os, sys, time, numpy as np
import ell, geom, nbody, period3
from ell_dev import make
from multiprocessing import Pool
OUT, W, MODE = sys.argv[1], int(sys.argv[2]), sys.argv[3]
def shuffle(num, mag, r, d, al, t):
    y = mag - 5 * np.log10(r * d); se = np.concatenate([[0], np.cumsum(np.diff(t) > 60)])
    A = np.column_stack([np.eye(se.max() + 1)[se], al]); keep = np.ones(len(y), bool)
    for _ in range(2):
        c = np.linalg.lstsq(A[keep], y[keep], rcond=None)[0]; res = y - A @ c; keep = np.abs(res) < 5 * (1.4826 * np.median(np.abs(res - np.median(res))) + 1e-3)
    g = np.random.default_rng(1000003 + num); fit = A @ c; new = res.copy()
    for s in np.unique(se):
        m = np.where(se == s)[0]
        if MODE == "white": new[m] = res[g.permutation(m)]; continue
        b = np.floor(t[m] - t[m][0]).astype(int); bl = [m[b == x] for x in np.unique(b)]; new[m] = np.concatenate([res[bl[i]] for i in g.permutation(len(bl))])
    return fit + new + 5 * np.log10(r * d)
def work(j):
    try:
        num, (mag, rel, r, d, al, t, b) = j; o = dict(num=num)
        if MODE != "real":
            mag = shuffle(num, mag, r, d, al, t); p = period3.prepare(mag, rel, r, d, al, t, np.degrees(np.arctan2(-b[:, 1], -b[:, 0])))
            if p is not None: o["v3"] = period3.search(*p)
        q = ell.prepare(mag, rel, r, d, al, t, b)
        if q is None: return dict(num=num, skip=1)
        o.update(ell.search(q)); return o
    except Exception as e: return dict(num=j[0], error=repr(e)[:200])
if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True); T = dict(np.load("data/transits.npz")); els = geom.load_elements(); P = nbody.Planets()
    ks = [k for k in np.where(T["count"] >= 25)[0] if int(T["nums"][k]) in els]
    if len(sys.argv) > 4: s = set(map(int, open(sys.argv[4]).read().split())); ks = [k for k in ks if int(T["nums"][k]) in s]
    print(len(ks), "targets", flush=True)
    with Pool(W) as pool:
        for i in range(0, len(ks), 2000):
            f = f"{OUT}/c{i:06d}.jsonl"
            if os.path.exists(f): continue
            t0 = time.time(); R = pool.map(work, make(T, els, P, ks[i:i + 2000]), chunksize=4); open(f + ".t", "w").write("\n".join(map(json.dumps, R)) + "\n"); os.replace(f + ".t", f)
            print(time.strftime("%T"), i, len(R), "errors", sum("error" in x for x in R), "skip", sum("skip" in x for x in R), f"{time.time() - t0:.0f}s", flush=True)
