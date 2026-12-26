"""Development on TUNE only. Usage: ell_dev.py <n> <workers> [npole over floor]"""
import json, os, sys, time, numpy as np
import ell, geom, nbody, calibrate2 as c
from multiprocessing import Pool
def make(T, els, P, ks):
    jobs, by = [], {}
    for k in ks: by.setdefault(els[int(T["nums"][k])][0], []).append(k)
    for ep, kk in by.items():
        gt, gr = nbody.integrate(np.array([els[int(T["nums"][k])][1:] for k in kk]), ep, T["epoch"].min() - 6, T["epoch"].max() + 6, P)
        for j, k in enumerate(kk):
            s = slice(T["start"][k], T["start"][k] + T["count"][k]); jd = T["epoch"][s]; gb = np.column_stack([T[x][s] for x in ("gx", "gy", "gz")]); t = jd.copy()
            for _ in range(3): a = nbody.interp_positions(gt, gr, j, t).astype(float); d = np.linalg.norm(a - gb, axis=1); t = jd - d * ell.LT
            rh = a - P.pos("10", t).T; r = np.linalg.norm(rh, axis=1); al = np.degrees(np.arccos(np.clip(np.sum(-rh * (gb - a), axis=1) / (r * d), -1, 1)))
            # unit vector from the asteroid towards the bisector, equatorial -> ecliptic
            b = -(rh / r[:, None] + (a - gb) / d[:, None]); b /= np.linalg.norm(b, axis=1)[:, None]; ce, se = np.cos(ell.EPS), np.sin(ell.EPS)
            b = np.column_stack([b[:, 0], b[:, 1] * ce + b[:, 2] * se, -b[:, 1] * se + b[:, 2] * ce])
            jobs.append((int(T["nums"][k]), (T["mag"][s].astype(float), T["rel_err"][s].astype(float), r, d, al, t, b)))
    return jobs
def work(j):
    d = ell.prepare(*j[1])
    if d is None: return dict(num=j[0], skip=1)
    r = ell.search(d, npole=NP, over=OV); r["num"] = j[0]; return r
NP, OV = 24, 2.0
def init(np_, ov, fl):
    global NP, OV; NP, OV = np_, ov; ell.FLOOR = fl
if __name__ == "__main__":
    N, W = int(sys.argv[1]), int(sys.argv[2]); a = [float(x) for x in sys.argv[3:]] + [24, 2.0, .03][len(sys.argv) - 3:]
    T = dict(np.load("data/transits.npz")); els = geom.load_elements(); lc = c.load_lcdb(); P = nbody.Planets()
    ks = [k for k in np.where(T["count"] >= 25)[0] if int(T["nums"][k]) in lc and not c.is_test(int(T["nums"][k])) and int(T["nums"][k]) in els]
    ks = list(np.random.default_rng(11).choice(ks, N, replace=False)); J = make(T, els, P, ks); t0 = time.time()
    with Pool(W, initializer=init, initargs=(int(a[0]), a[1], a[2])) as p: R = [x for x in p.map(work, J, chunksize=2) if "p_best" in x]
    dt = time.time() - t0; json.dump(R, open("data/ell_dev_%d_%g_%g.json" % (a[0], a[1], a[2]), "w"))
    import csv; O = {int(r["number"]): float(r["period_h"]) for r in csv.DictReader(open("catalog.csv"))}
    ok = lambda p, n: abs(p / lc[n] - 1) < .03
    print("poles %d over %g floor %g | n %d | v4 match %d (half %d dbl %d) | v3 match %d | either %d | %.0f s, %.2f core-s each" % (a[0], a[1], a[2], len(R), sum(ok(r["p_best"], r["num"]) for r in R), sum(ok(r["p_best"] * 2, r["num"]) for r in R), sum(ok(r["p_best"] / 2, r["num"]) for r in R),
          sum(ok(O.get(r["num"], 1e9), r["num"]) for r in R), sum(ok(r["p_best"], r["num"]) or ok(O.get(r["num"], 1e9), r["num"]) for r in R), dt, dt * W / len(R)))
