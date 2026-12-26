"""TESS check registered in PROTOCOL_TESS.md. Usage (cwd = tess_dr4 folder): python 11_tess_check.py <out.csv>"""
import json, sys, numpy as np, pandas as pd
th = json.load(open("/Users/oleg/work/gaia-tess-check/frozen/thresholds.json")); s = pd.read_csv("sample.csv").set_index("number"); j = pd.read_csv("jobs.csv").set_index("number")
e = pd.read_csv("eval.csv").set_index("number"); eq = lambda a, b, k=1: (a / (k * b) - 1).abs() <= .03
def wil(k, n, z=1.96): p = k / n; d = 1 + z * z / n; m = (p + z * z / 2 / n) / d; w = z * np.sqrt(p * (1 - p) / n + z * z / 4 / n / n) / d; return f"{k}/{n} = {100 * p:.1f} % ({100 * (m - w):.1f}-{100 * (m + w):.1f})"
e["det"] = (e.status == "ok") & (e.dchi_alt >= th["D_ALT"]); e["P"] = np.where(e.dchi_half < th["R"] * e.dchi, 2 * e.p_tess, e.p_tess); e["our"] = s.period_h; e["esa"] = s.esa_dr4_period_h.abs(); e["V"] = j.V_med; e["sector"] = j.sector
o = e[e.det].copy(); o["ours_ok"], o["esa_ok"] = eq(o.P, o.our), eq(o.P, o.esa); o["f2"] = eq(o.P, o.our, 2) | eq(o.P, o.our, .5); oct_ = pd.read_csv("/Users/oleg/work/gaia-tess-check/frozen/candidates_tess.csv").number; o["in_october"] = o.index.isin(oct_)
print("jobs", len(j), "lightcurves", len(e), "ok", (e.status == "ok").sum(), "detected", len(o))
for r in ("conflict", "new"):
    d = o[o.role == r]; print(r, "targets", (j.role == r).sum(), "| ours", wil(d.ours_ok.sum(), len(d)), "| ESA", d.esa_ok.sum(), "| factor 2 of ours", d.f2.sum(), "| also October", d.in_october.sum())
    for a, b in ((2, 4), (4, 10), (10, 100)): q = d[(d.our >= a) & (d.our < b)]; print("   P", a, b, wil(q.ours_ok.sum(), len(q)) if len(q) else "-")
    rng = np.random.default_rng(0); print("   chance", np.mean([(abs(d.P.values / rng.permutation(d.our.values) - 1) <= .03).sum() for _ in range(2000)]).round(1))
D = pd.read_csv("/Users/oleg/work/gaia-dr4-periods/data/conflicts_with_esa.csv").set_index("number"); d = o[(o.role == "conflict")].join(D[["durech2026_period_h", "esa_objective_prefers_ours", "prob_correct"]]); n = d.durech2026_period_h.isna(); print("conflicts without D&H:", wil(d.ours_ok[n].sum(), n.sum()), "ESA", d.esa_ok[n].sum(), "| with:", wil(d.ours_ok[~n].sum(), (~n).sum())); m = ~d.ours_ok & ~n; print("TESS disagrees but D&H has a period:", m.sum(), "D&H = ours", eq(d.durech2026_period_h, d.our)[m].sum(), "D&H = TESS", eq(d.durech2026_period_h, d.P)[m].sum())
print("objective not preferring ours:", d.ours_ok[d.esa_objective_prefers_ours == 0].sum(), (d.esa_objective_prefers_ours == 0).sum()); f = o[~o.ours_ok]; print("failures by TESS period", np.histogram(f.P, [0, 5, 10, 15, 17, 30, 60, 101])[0], "by sector", f.sector.value_counts().head(8).to_dict()); print(f[["role", "our", "esa", "P", "dchi_alt", "V", "sector", "f2"]].sort_values("dchi_alt").to_string())
o[["role", "file", "V", "P", "our", "esa", "ours_ok", "esa_ok", "f2", "dchi_alt", "in_october"]].rename(columns=dict(P="p_tess_h", our="period_h", esa="esa_period_h")).round(5).to_csv(sys.argv[1])
