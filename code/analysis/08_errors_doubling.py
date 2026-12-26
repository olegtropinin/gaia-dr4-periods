"""Period error from the chi2 curvature, calibrated on D&H 2026; significance of odd harmonics (doubling test), tier A and B.
Usage (cwd = work directory): python 08_errors_doubling.py <out.csv> <processes>"""
import os, sys
sys.path.insert(0, os.getcwd())
import numpy as np, pandas as pd, ell, geom, nbody
from ell_dev import make
from multiprocessing import Pool
def one(x):
    n, j, P, r = x; d = ell.prepare(*j)
    if d is None: return None
    b, l = np.radians(r["beta"]), np.radians(r["lam"]); p = np.array([np.cos(b) * np.cos(l), np.cos(b) * np.sin(l), np.sin(b)]); f = 24 / P; T = d["t"].max(); c0, c = ell.solve(d, p, f)
    A, s, phi = ell.pole_terms(d, p); s1 = s / np.sqrt(np.maximum(s / d["w"], 1e-9)); th = phi - 2 * np.pi * f * d["t"]; y = d["F2"] * d["w"]
    M = np.column_stack([A, s * np.cos(2 * th), s * np.sin(2 * th)]); O = np.column_stack([M, s1 * np.cos(th), s1 * np.sin(th), s1 * np.cos(3 * th), s1 * np.sin(3 * th)])
    c1 = np.sum((y - O @ np.linalg.lstsq(O, y, rcond=None)[0]) ** 2); m = len(y); F = (c0 - c1) / 4 / (c1 / (m - 9))
    h = .1 / T; g = [np.sum((y - (Q := np.column_stack([A, s * np.cos(2 * (phi - 2 * np.pi * (f + e) * d["t"])), s * np.sin(2 * (phi - 2 * np.pi * (f + e) * d["t"]))])) @ np.linalg.lstsq(Q, y, rcond=None)[0]) ** 2) for e in (-h, h)]
    k = (g[0] + g[1] - 2 * c0) / h ** 2; sf = np.sqrt(2 * c0 / (m - 8) / k) if k > 0 else np.nan
    return n, m, T, sf * T, F, c0 / (m - 8), float(c[1]), float(c[0]), float(np.hypot(c[3], c[4]))
if __name__ == "__main__":
    from feats import rd
    a = pd.read_csv("catalog_v4.csv").set_index("number"); S = a.index[a.tier.notna()]; V = rd("v4_real"); T = dict(np.load("data/transits.npz")); els = geom.load_elements(); P = nbody.Planets(); ix = {int(n): k for k, n in enumerate(T["nums"])}; R = []
    with Pool(int(sys.argv[2])) as p:
        for i in range(0, len(S), 4000):
            J = [(n, j, V[n]["p_best"], V[n]) for n, j in make(T, els, P, [ix[int(n)] for n in S[i:i + 4000]])]; R += [r for r in p.map(one, J, chunksize=50) if r]; print(len(R), flush=True)
    t = pd.DataFrame(R, columns="number n T sig_cycles F_odd rchi2 c1 c0 c34".split()).set_index("number"); t.to_csv(sys.argv[1])
