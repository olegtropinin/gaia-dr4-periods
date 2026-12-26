"""Loaders and helpers for the independent check of the v4 catalogue. Shares no code with select4.py.

Run every script with the work directory (inputs and catalog_v4.csv, see README) as the current directory.
"""
import csv, glob, math, os
import numpy as np, pandas as pd, pyarrow.parquet as pq

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
TAB, FIG = os.path.join(REPO, "tables"), os.path.join(REPO, "figures")
TESS = os.path.join(REPO, "code", "tess")


def wilson(k, n, z=1.959964):
    if n == 0: return (float("nan"),) * 3
    p = k / n; d = 1 + z * z / n; m = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return p, m - h, m + h


def rate(k, n):
    p, a, b = wilson(int(k), int(n))
    return f"{int(k)}/{int(n)} = {100*p:.1f} % ({100*a:.1f}-{100*b:.1f})" if n else "0/0"


def same(p, ref, tol=0.03):
    """|p/ref - 1| < tol, elementwise; missing values never match."""
    p, ref = np.asarray(p, float), np.asarray(ref, float)
    with np.errstate(invalid="ignore", divide="ignore"): return np.abs(p / ref - 1) < tol


def held_out(n): return (int(n) * 2654435761) % 1000 < 500


def lcdb():
    rows, hdr = [], None
    with open("data/lc_summary.csv", encoding="latin-1", newline="") as f:
        for r in csv.reader(f):
            if hdr is None:
                if r and r[0] == "Number": hdr = r
                continue
            if r and r[0].strip().isdigit(): rows.append(dict(zip(hdr, r)))
    d = pd.DataFrame(rows); d["number"] = d.Number.astype(int)
    d["lc_p"] = pd.to_numeric(d.Period, errors="coerce"); d["U"] = d.U.str.strip()
    d["amp"] = pd.to_numeric(d.AmpMax, errors="coerce")
    assert not d.number.duplicated().any()
    return d.set_index("number")


def esa():
    c = ["number_mp", "spin_period", "phot_inversion_flags", "phot_inv_sol_residuals", "ba_ratio", "ca_ratio", "pole_lat", "n_photometry_transits", "extrapolated_mag"]
    d = pd.concat([pq.read_table(f, columns=c).to_pandas() for f in sorted(glob.glob("data/src/*.parquet"))])
    d = d[(d.number_mp > 0) & d.spin_period.notna()].copy(); d["number"] = d.number_mp.astype(int); d["esa_p"] = d.spin_period.abs()
    return d.drop_duplicates("number").set_index("number")


def dh26():
    """number -> period, list of pole latitudes and source file, from the fixed-width tables."""
    P, B, src = {}, {}, {}
    for name in ("spin_results", "spin_results_partial"):
        cur = None
        for line in open("data/lit26/" + name).read().splitlines()[1:]:
            t = line.split()
            if line[:6].strip(): cur = int(t[0]); P[cur] = float(t[1]); B[cur] = []; src[cur] = name; beta = t[3]
            else: beta = t[1]
            if beta != "NaN": B[cur].append(float(beta))
    return P, B, src


def lit(name):
    f, a, b = {"cellino2024": ("cellino2024.csv", "Name", "Prot"), "maclennan2026": ("maclennan2026.csv", "Number", "Prot"),
               "mcneill2023": ("mcneill2023_tess.csv", "Object", "Prot"), "vavilov2025": ("vavilov2025_tess.csv", "MPC", "Per"),
               "erasmus2020": ("erasmus2020_atlas.csv", "Planet", "Prot")}[name]
    d = pd.read_csv("data/lit/" + f, dtype=str); n = d[a].str.strip().str.strip("()"); p = pd.to_numeric(d[b], errors="coerce").abs()
    k = n.str.fullmatch(r"\d+", na=False) & (p > 0)
    s = pd.Series(p[k].values, index=n[k].astype(int)); return s[~s.index.duplicated()]


def chawla():
    d = pd.read_csv("data/lit26/chawla/data/dr4_period_vac.csv").drop_duplicates("number_mp").set_index("number_mp")
    d["score"] = d.p_correct_oof.fillna(d.p_correct); return d


def master():
    m = pd.read_csv("catalog_v4.csv").set_index("number"); m["A"] = m.tier.eq("A"); m["B"] = m.tier.eq("B")
    m = m.join(lcdb()[["lc_p", "U", "amp"]])
    m["cal"] = m.U.isin(["2-", "2", "2+", "3-", "3"]) & (m.lc_p > 0); m["U3"] = m.U.isin(["3-", "3"]) & (m.lc_p > 0)
    m.loc[~m.cal, "lc_p"] = np.nan
    m["test"] = m.cal & np.array([held_out(n) for n in m.index])
    m = m.join(esa()[["esa_p", "phot_inversion_flags", "phot_inv_sol_residuals", "ba_ratio", "ca_ratio", "extrapolated_mag"]])
    m["dh_p"] = pd.Series(dh26()[0]); m["score"] = chawla().score
    m["conf"] = m.A & m.esa_p.notna() & ~same(m.period_h, m.esa_p)
    return m
