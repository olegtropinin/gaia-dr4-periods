"""Lead's recount of the statistical referee's main points. Run with the work directory as cwd."""
import numpy as np, pandas as pd, calibrate2 as c
from compare_lit import load
from scipy.stats import fisher_exact as fe
a = pd.read_csv("catalog_v4.csv").set_index("number"); eq = lambda x, y, t=.03: (x / y - 1).abs() < t
a["E"] = a.esa_dr4_period_h.abs(); a["lc"] = pd.Series(c.load_lcdb()).reindex(a.index); a["test"] = [c.is_test(int(n)) for n in a.index]
x = pd.read_csv("data/lit26/chawla/data/dr4_period_vac.csv").drop_duplicates("number_mp").set_index("number_mp"); a["s"] = x.p_correct_oof.fillna(x.p_correct).reindex(a.index)
P = a.period_h; dis = a.E.notna() & ~eq(P, a.E); A = a.tier == "A"; X = a[A & dis]; Y = a[A & a.E.notna() & ~dis]
va, mc = (pd.Series(load("data/lit/" + f, p, q)) for f, p, q in (("vavilov2025_tess.csv", "MPC", "Per"), ("mcneill2023_tess.csv", "Object", "Prot")))
print("conflicts without LCDB", X.lc.isna().sum())
for nm, r in (("Vav", va), ("McN", mc)):
    for tag, m in (("LCDB", lambda d: d.lc.notna()), ("noLCDB", lambda d: d.lc.isna())):
        o = []
        for d in (X, Y): d = d[m(d) & d.index.isin(r.index)]; o += [eq(d.period_h, r.reindex(d.index)).sum(), len(d)]
        print(nm, tag, "conflict %d/%d baseline %d/%d" % tuple(o))
    d = X[X.index.isin(r.index)]; b = Y[Y.index.isin(r.index)]; k, n, K, N = eq(d.period_h, r.reindex(d.index)).sum(), len(d), eq(b.period_h, r.reindex(b.index)).sum(), len(b); print(nm, k, n, K, N, "p", fe([[k, n - k], [K, N - K]])[1])
d = X[X.index.isin(va.index) & X.lc.notna()]; print("Vav = LCDB within .2%", eq(va.reindex(d.index), d.lc, .002).sum(), len(d))
T = a[a.test & a.lc.notna() & a.E.notna()]; dt = ~eq(T.period_h, T.E)
def sh(nm, S): print(nm, len(S), "ours", eq(S.period_h, S.lc).sum(), "ESA", eq(S.E, S.lc).sum())
sh("score>=.8 & disagree", T[dt & (T.s >= .8)]); sh("  of them not tier A", T[dt & (T.s >= .8) & (T.tier != "A")]); sh("tier A & disagree", T[dt & (T.tier == "A")]); sh("tier A & score>=.8 & disagree", T[dt & (T.tier == "A") & (T.s >= .8)])
k = (T.tier == "A").sum(); top = T.s.rank(ascending=False, method="first") <= k; sh("equal-size, both confident, disagree", T[dt & (T.tier == "A") & top]); sh("equal-size ESA top, disagree", T[dt & top])
print("catalogue: not A, score>=.8, disagree", ((a.tier != "A") & dis & (a.s >= .8)).sum()); m = a.test & a.lc.notna() & A; print("mean q", a.prob_correct[m].mean(), eq(P[m], a.lc[m]).mean())
