"""Lead's independent recount of numbers quoted in the paper. Run with the work directory as cwd."""
import csv, glob, numpy as np, pandas as pd, calibrate2 as c
from compare_lit import load
a = pd.read_csv("catalog_v4.csv").set_index("number"); lc = pd.Series(c.load_lcdb()); eq = lambda x, y, t=.03: (x / y - 1).abs() < t
a["lc"] = lc.reindex(a.index); a["E"] = a.esa_dr4_period_h.abs(); a["D"] = a.durech2026_period_h; a["test"] = [c.is_test(int(n)) for n in a.index]
s = pd.concat(pd.read_parquet(f, columns=["number_mp", "phot_inversion_flags", "phot_inv_sol_residuals"]) for f in glob.glob("data/src/*.parquet")); s = s[s.number_mp > 0].drop_duplicates("number_mp").set_index("number_mp")
a["fl"] = s.phot_inversion_flags.reindex(a.index); a["rs"] = s.phot_inv_sol_residuals.reindex(a.index); A = a[a.tier == "A"]; P = a.period_h
print("solved with LCDB", a.lc.notna().sum(), "TEST", (a.lc.notna() & a.test).sum(), "no tier", a.tier.isna().sum(), "without LCDB", a.lc.isna().sum())
T = a[a.test & a.lc.notna()]; TA = T[T.tier == "A"]
for t in (.01, .02, .03): print("tierA TEST tol", t, round(eq(TA.period_h, TA.lc, t).mean(), 4))
q = a[~a.test & a.lc.notna() & (a.tier == "A")]; print("TUNE tier A", eq(q.period_h, q.lc).sum(), len(q))
C = T[T.E.notna()]; o, e = eq(C.period_h, C.lc), eq(C.E, C.lc); print("common", len(C), o.sum(), e.sum(), "both", (o & e).sum(), "ours only", (o & ~e).sum(), "esa only", (~o & e).sum(), "neither", (~o & ~e).sum(), "agree", eq(C.period_h, C.E).sum())
for nm, m in (("noflag", C.fl == 0), ("flag", C.fl != 0), ("A", C.tier == "A"), ("B", C.tier == "B"), ("none", C.tier.isna())): print(nm, m.sum(), o[m].sum(), e[m].sum())
W = TA[~eq(TA.period_h, TA.lc)]; F, G = 48 / W.period_h, 48 / W.lc; d1 = ((F - G).abs() - 1).abs(); d2 = ((F + G) - 1).abs(); print("wrong", len(W), "daily alias |dF|=1 within .02/.05", (d1 < .02).sum(), (d1 < .05).sum(), "factor 2", (eq(W.period_h, 2 * W.lc) | eq(W.period_h, W.lc / 2)).sum(), "in DH", W.D.notna().sum(), eq(W.period_h, W.D).sum(), eq(W.lc, W.D).sum())
va, mc, er = (pd.Series(load("data/lit/" + f, x, y)) for f, x, y in (("vavilov2025_tess.csv", "MPC", "Per"), ("mcneill2023_tess.csv", "Object", "Prot"), ("erasmus2020_atlas.csv", "Planet", "Prot")))
for nm, r in (("Vav", va), ("Eras", er)): w = W[W.index.isin(r.index)]; r2 = r.reindex(w.index); print(nm, "on LCDB conflicts", len(w), eq(w.period_h, r2).sum(), eq(w.lc, r2).sum())
B = A[A.E.notna()]; k = ~eq(B.period_h, B.E); X, Y = B[k], B[~k]; print("A with ESA", len(B), "conflict", len(X), "no ESA", len(A) - len(B), "sense -/+", (A.spin_sense < 0).sum(), (A.spin_sense > 0).sum())
for nm, r in (("Vav", va), ("McN", mc), ("Eras", er), ("DH", A.D.dropna())): y = Y[Y.index.isin(r.index)]; print(nm, "baseline", len(y), round(eq(y.period_h, r.reindex(y.index)).mean(), 4))
print("flagged conflicts", (X.fl != 0).sum(), "flagged confirmed", (Y.fl != 0).sum(), "unflagged A", (B.fl == 0).sum(), (X.fl == 0).sum(), "resid med", X.rs.median(), s.phot_inv_sol_residuals.median())
print("P<4", (B.period_h < 4).sum(), (X.period_h < 4).sum(), "P>6", (B.period_h > 6).sum(), (X.period_h > 6).sum(), "ESA longer", (X.E > X.period_h).sum(), "medians", X.E.median(), X.period_h.median(), "ESA>100", (X.E > 100).sum(), "double", (eq(X.E, 2 * X.period_h)).sum())
src = X.D.notna() | (X.lc.notna() & X.test) | X.index.isin(va.index) | X.index.isin(mc.index) | X.index.isin(er.index); print("covered", src.sum(), "uncovered", (~src).sum())
z = A[A.D.notna() & ~eq(A.period_h, A.D)]; print(z[["period_h", "E", "D", "lc", "prob_correct"]].to_string())
print("med span not checked; amplitude not checked")
