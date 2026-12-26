"""Task 1: recompute the headline numbers of BRIEF.md and compare. Writes tables/recompute_check.csv and tables/tolerance.csv."""
import json, sys
from common import *
m = master(); P, B, S = dh26(); E = esa(); R = []
def ck(name, got, want): R.append((name, got, want, "OK" if got == want else "MISMATCH"))
T = np.load("data/transits.npz"); cnt = T["count"]
ck("transits", int(len(T["num"])), 7123579); ck("asteroids", int(len(T["nums"])), 338738); ck(">=25 transits", int((cnt >= 25).sum()), 111145)
ck("ESA periods", len(E), 55510); ck("solved", len(m), 110520)
raw = {}
for f in glob.glob("v4_real/*.jsonl"):
    for l in open(f):
        x = json.loads(l)
        if "p_best" in x: raw[x["num"]] = x["p_best"]
j = m.join(pd.Series(raw).rename("raw")); print("raw solutions", len(raw), "| largest |catalogue-raw|/raw", float((j.period_h / j.raw - 1).abs().max()))
print("ESA column of catalogue vs parquet, max rel diff", float((j.esa_dr4_period_h.abs() / j.esa_p - 1).abs().max()), "missing mismatch", int((j.esa_dr4_period_h.notna() != j.esa_p.notna()).sum()))
print("LCDB column mismatch", int((~np.isclose(j.lcdb_period_h.fillna(-1), j.lc_p.fillna(-1))).sum()), "| D&H column mismatch", int((~np.isclose(j.durech2026_period_h.fillna(-1), j.dh_p.fillna(-1))).sum()))
ck("tier A", int(m.A.sum()), 25299); ck("tier B", int(m.B.sum()), 11936)
print("tier A min prob", m[m.A].prob_correct.min(), "max period", m[m.A].period_h.max())
ok, eok = same(m.period_h, m.lc_p), same(m.esa_p, m.lc_p)
def kn(sel, o): return f"{int((sel & o).sum())}/{int(sel.sum())}"
t = m.test
ck("TEST tier A", kn(t & m.A, ok), "4391/4915"); ck("TEST tier A U>=3-", kn(t & m.A & m.U3, ok), "1145/1192"); ck("TEST tier B", kn(t & m.B, ok), "1070/1336"); ck("TEST all", kn(t, ok), "6625/10524")
ck("TEST at 0.70", kn(t & (m.A | m.B), ok), "5461/6251")
co = t & m.esa_p.notna(); ck("TEST common n", int(co.sum()), 7504); ck("common ours", kn(co, ok), "5559/7504"); ck("common ESA", kn(co, eok), "5168/7504")
d = m.dh_p.notna(); dok, dek = same(m.period_h, m.dh_p), same(m.esa_p, m.dh_p)
ck("D&H26 tier A", kn(m.A & d, dok), "15407/15416"); ck("conflicts", int(m.conf.sum()), 1688)
ck("conflicts D&H ours", kn(m.conf & d, dok), "990/991"); ck("conflicts D&H ESA", kn(m.conf & d, dek), "3/991")
ck("conflicts TEST ours", kn(m.conf & t, ok), "254/294"); ck("conflicts TEST ESA", kn(m.conf & t, eok), "0/294")
F = pd.read_csv("v4_esa_disagree.csv"); ck("disagree file = conflicts", int(set(F.number) == set(m.index[m.conf])), 1)
b = {n: v for n, v in B.items() if v and min(map(abs, v)) >= 20 and len({x > 0 for x in v}) == 1}
s = m.A & dok & m.index.isin(list(b)); sg = np.array([(b[n][0] > 0) == (m.spin_sense[n] > 0) if n in b else False for n in m.index]); ck("spin sense |beta|>=20", kn(s, sg), "14814/14849")
# new periods without an ESA value
L = lcdb(); kn_sets = {"LCDB any period": set(L.index[L.lc_p.notna()]), "D&H26": set(P)} | {k: set(lit(k).index) for k in ("cellino2024", "maclennan2026", "mcneill2023", "vavilov2025", "erasmus2020")}
kn_sets["D&H23"] = {int(l.split("\t")[0]) for l in open("data/durech2023.tsv")}
new = m.A & m.esa_p.isna() & (m.published_before_dr4 == 0); N = set(m.index[new]); ck("new, no ESA", len(N), 1680); print("overlap of the 1680 with", {k: len(N & v) for k, v in kn_sets.items()})
ck("new file identical", int(set(pd.read_csv("v4_new_no_esa.csv").number) == N), 1)
g = m[m.lc_p.isna() & m.esa_p.isna()]; ck("uncatalogued, no ESA, solved", len(g), 49076)
for k, n in ((4, 5486), (4, 5491)): w = wilson(k, n); print("null no-ESA", k, n, "expected", round(len(g) * w[0], 1), "upper", round(len(g) * w[2], 1), "| tier A in that group", int(g.A.sum()))
# refit of the selection model for the null rates (uses the frozen feature function; tests reproducibility, not independence)
sys.path.insert(0, os.getcwd())
import feats
from sklearn.ensemble import HistGradientBoostingClassifier as H
V4, V3 = feats.rd("v4_real"), feats.rd("results"); tu = [n for n in m.index if m.cal[n] and not m.test[n]]
M = H(max_iter=200, learning_rate=.05, max_leaf_nodes=12, l2_regularization=1, random_state=0).fit(np.array([feats.feat(V4[n], V3.get(n), 0)[0] for n in tu]), same(m.period_h[tu], m.lc_p[tu]))
q = M.predict_proba(np.array([feats.feat(V4[n], V3.get(n), 0)[0] for n in m.index]))[:, 1]; nt = ~m.index.isin(tu); print("refit prob vs catalogue, max diff outside TUNE", float(np.abs(q - m.prob_correct)[nt].max()))
for k in ("white", "block"):
    r = feats.rd("v4_" + k); ns = sorted(r); q = M.predict_proba(np.array([feats.feat(r[n], r[n].get("v3"), 0)[0] for n in ns]))[:, 1]; p = np.array([r[n]["p_best"] for n in ns]); ps = (q >= .833) & (p < 100); ne = np.array([n not in E.index for n in ns])
    print("null", k, len(ns), "tier A", int(ps.sum()), f"{100*ps.mean():.3f} %", "| no-ESA subset", int((ps & ne).sum()), int(ne.sum()))
rows = []
for tol in (.01, .02, .03):
    o, e, dd, de = same(m.period_h, m.lc_p, tol), same(m.esa_p, m.lc_p, tol), same(m.period_h, m.dh_p, tol), same(m.esa_p, m.dh_p, tol)
    cf = m.A & m.esa_p.notna() & ~same(m.period_h, m.esa_p, tol); print("tol", tol, "conflicts at this tolerance", int(cf.sum()))
    for nm, sel, x in (("tier A, TEST", t & m.A, o), ("tier A, TEST, U>=3-", t & m.A & m.U3, o), ("tier B, TEST", t & m.B, o), ("all v4, TEST", t, o), ("v4, TEST with ESA period", co, o), ("ESA, same asteroids", co, e), ("v4, same, U>=3-", co & m.U3, o), ("ESA, same, U>=3-", co & m.U3, e),
                       ("tier A vs D&H26", m.A & d, dd), ("1688 conflicts: ours vs D&H26", m.conf & d, dd), ("1688 conflicts: ESA vs D&H26", m.conf & d, de), ("1688 conflicts: ours vs LCDB TEST", m.conf & t, o), ("1688 conflicts: ESA vs LCDB TEST", m.conf & t, e),
                       ("conflicts at this tol: ours vs LCDB TEST", cf & t, o), ("conflicts at this tol: ESA vs LCDB TEST", cf & t, e), ("conflicts at this tol: ours vs D&H26", cf & d, dd), ("conflicts at this tol: ESA vs D&H26", cf & d, de)):
        k, n = int((sel & x).sum()), int(sel.sum()); w = wilson(k, n); rows.append((nm, tol, k, n, *(round(100 * v, 2) for v in w)))
tt = pd.DataFrame(rows, columns=["sample", "tolerance", "agree", "n", "pct", "lo95", "hi95"]); tt.to_csv(TAB + "/tolerance.csv", index=False)
print(tt.pivot_table(index="sample", columns="tolerance", values=["agree", "n", "pct"], sort=False).to_string())
c = pd.DataFrame(R, columns=["quantity", "recomputed", "brief", "status"]); c.to_csv(TAB + "/recompute_check.csv", index=False); print(c.to_string())
q = ["period_h", "esa_p", "dh_p"]; print("ESA matches D&H in conflicts:\n", m[m.conf & d & dek][q].to_string()); print("ours fails:\n", m[m.A & d & ~dok][q + ["amp", "lc_p", "U"]].to_string())
