"""Revision: independent recount of REVISION.md A and B4, and exclusive conflict classes. Writes tables/conflict_classes.csv."""
from common import *
m = master(); o = pd.read_csv(TAB + "/esa_objective.csv").set_index("number"); c, k = o[o.role == "conflict"], o[o.role == "control"]
print("rows", len(c), len(k), "missing rho", int(o[["rho_ours", "rho_esa"]].isna().any(axis=1).sum()), "duplicates", int(o.index.duplicated().sum()), "| conflict set identical", set(c.index) == set(m.index[m.conf]), "| periods identical", bool(same(c.period_h, m.period_h[c.index], 1e-6).all() and same(c.esa_period_h, m.esa_p[c.index], 1e-6).all()), "| controls agree", bool((m.A & ~m.conf & m.esa_p.notna())[k.index].all()))
pub = m.phot_inv_sol_residuals; pref = c.rho_ours < .98 * c.rho_esa
print("ours < 0.98 ESA", rate(pref.sum(), len(c)), "| ESA > 1.02 ours", int((c.rho_esa > 1.02 * c.rho_ours).sum()), "| lower at all", int((c.rho_ours < c.rho_esa).sum()), "| below published", int((c.rho_ours < pub[c.index]).sum()), "| ESA lower by > 2 %", int((c.rho_esa < .98 * c.rho_ours).sum()))
for nm, x in (("conflict", c), ("control", k)): print(nm, "medians ours/ESA/published", x.rho_ours.median().round(4), x.rho_esa.median().round(4), pub[x.index].median().round(4), "| refit/published", (x.rho_esa / pub[x.index]).median().round(3))
print("controls: ours lower by > 2 %", int((k.rho_ours < .98 * k.rho_esa).sum()), "ESA lower by > 2 %", int((k.rho_esa < .98 * k.rho_ours).sum()))
n = c.index[~pref]; dn = m.dh_p[n].dropna(); print("not preferred", len(n), "in D&H", len(dn), "D&H with ours", int(same(m.period_h[dn.index], dn).sum()), "with ESA", int(same(m.esa_p[dn.index], dn).sum()))
L = lcdb(); anyl = c.index.isin(L.index[L.lc_p.notna()]); cal = m.cal[c.index].values; dh = m.dh_p[c.index].notna().values
for nm, x in (("U>=2", cal), ("any LCDB period", anyl)): print("no LCDB", nm, int(pref[~x].sum()), int((~x).sum()), "| neither LCDB nor D&H", int(pref[~x & ~dh].sum()), int((~x & ~dh).sum()))
print("named", o.loc[[i for i in (12, 433, 594, 39899) if i in o.index], ["role", "rho_ours", "rho_esa"]].to_string())
# B4: symmetric test on TEST asteroids where ours and ESA differ
d = m.test & m.esa_p.notna() & ~same(m.period_h, m.esa_p); ok, ek = same(m.period_h, m.lc_p), same(m.esa_p, m.lc_p); t = m[m.test & m.esa_p.notna()]
def show(nm, s): print("B4", nm, int(s.sum()), "ours", int((s & ok).sum()), "ESA", int((s & ek).sum()))
show("tier A", d & m.A); show("score >= .8", d & (m.score >= .8)); show("both tier A and score >= .8", d & m.A & (m.score >= .8)); show("score >= .8, not tier A", d & ~m.A & (m.score >= .8))
nA = int((m.test & m.A & m.esa_p.notna()).sum()); nS = int((m.score[t.index] >= .8).sum()); print("selection sizes: tier A with ESA", nA, "score>=.8", nS)
for lab, pool in (("TEST with ESA", m.test & m.esa_p.notna()), ("TEST with ESA, P<100", m.test & m.esa_p.notna() & (m.period_h < 100)), ("TEST all", m.test)):
    q = m[pool].sort_values("prob_correct", ascending=False).index[:nS]; show(f"top {nS} by our P, {lab}", d & m.index.isin(q))
q = t.sort_values("score", ascending=False).index[:nA]; show(f"top {nA} by score", d & m.index.isin(q))
print("outside tier A, score >= .8, ESA differs, all asteroids", int((~m.A & (m.score >= .8) & m.esa_p.notna() & ~same(m.period_h, m.esa_p)).sum()))
# exclusive classes, assigned in this order; expectation from 2,000 shuffles of the pairs
v = m[m.conf]; Fo, Fe = 48 / v.period_h.values, 48 / v.esa_p.values; rng = np.random.default_rng(7)
def classes(fo, fe):
    dif, su, r = fe - fo, fe + fo, fo / fe; mult = lambda x: (np.abs(x - 4 * np.round(x / 4)) < .05) & (np.round(x / 4) != 0)
    al = mult(dif) | mult(su); ra = np.any([np.abs(r / x - 1) < .03 for x in (2, .5, 3, 1 / 3, 1.5, 2 / 3, 4, .25, 4 / 3, .75)], 0); da = (np.abs(np.abs(dif) - 1) < .02) | (np.abs(np.abs(dif) - 2) < .02) | (np.abs(su - 1) < .02) | (np.abs(su - 2) < .02)
    return np.array([al.sum(), (~al & (ra | da)).sum(), (~al & ~(ra | da)).sum()]), al, ra, da
n3, al, ra, da = classes(Fo, Fe); sh = np.array([classes(Fo, rng.permutation(Fe))[0] for _ in range(2000)]); T = pd.DataFrame({"class": ["Gaia-spin alias", "simple ratio or daily relation", "no relation"], "n": n3, "pct": (100 * n3 / len(v)).round(1), "chance_mean": sh.mean(0).round(1), "chance_sd": sh.std(0).round(1)}); assert T.n.sum() == len(v) == 1688
T.to_csv(TAB + "/conflict_classes.csv", index=False); print(T.to_string()); print("within class 2: ratio", int((~al & ra).sum()), "daily", int((~al & da).sum()), "both", int((~al & ra & da).sum())); near = np.abs(Fo / Fe - 1) < .1; print("within class 3: periods within 10 %", int((~al & ~ra & ~da & near).sum()), "| ESA > 50 h", int((~al & ~ra & ~da & (Fe < .96)).sum()))
for w in (.05, .1, .2, .3, .4):
    f = lambda a, b: np.any([(np.abs(x - 4 * np.round(x / 4)) < w) & (np.round(x / 4) != 0) for x in (b - a, b + a)], 0).sum(); mu = np.mean([f(Fo, rng.permutation(Fe)) for _ in range(500)]); print("alias window", w, f(Fo, Fe), "chance", round(mu, 1), "excess %", round(100 * (f(Fo, Fe) - mu) / len(v), 1), "| 5 families only:", end=" ")
    g = lambda a, b: ((np.abs(b - a + 12) < w) | (np.abs(b - a + 16) < w) | (np.abs(b + a - 12) < w) | (np.abs(b + a - 16) < w) | (np.abs(b + a - 28) < w)).sum(); mu = np.mean([g(Fo, rng.permutation(Fe)) for _ in range(500)]); print(g(Fo, Fe), round(mu, 1), round(100 * (g(Fo, Fe) - mu) / len(v), 1))
q = t.sort_values("score", ascending=False).index[:nA]; show(f"both in top {nA}", d & m.A & m.index.isin(q))
# is our minimum one that ESA's own rules would accept? (P >= 2.4 h; slope inside 0.02-0.06 mag/deg)
sl = c.slope_ours.between(.02, .06, inclusive="neither"); fast = c.period_h < 2.4; e = c.slope_esa.between(.02, .06, inclusive="neither")
print("conflicts, slope at our minimum outside 0.02-0.06:", int((~sl).sum()), "| P < 2.4 h:", int(fast.sum()), "| preferred and allowed by both rules:", rate((pref & sl & ~fast).sum(), len(c)), "| preferred among allowed:", rate((pref & sl & ~fast).sum(), (sl & ~fast).sum()), "| slope at ESA period outside:", int((~e).sum()), "| controls, slope outside at our period", int((~k.slope_ours.between(.02, .06, inclusive="neither")).sum()))
S = pd.Series({n: s for n, s in zip(*(lambda z: (z["nums"][z["count"] >= 25].tolist(), [float(np.ptp(z["epoch"][a:a + b])) for a, b in zip(z["start"][z["count"] >= 25], z["count"][z["count"] >= 25])]))(dict(np.load("data/transits.npz"))))})[c.index]
hw = lambda P: np.maximum(1.5 / S, 24 * .003 / P ** 2) * S; print("half-width of the period search in units of 1/span, median: ours", round(float(hw(c.period_h).median()), 1), "ESA", round(float(hw(c.esa_period_h).median()), 1))
r = c.rho_esa / c.rho_ours; print("ratio ESA/ours percentiles 5 25 50 75 95", np.percentile(r, [5, 25, 50, 75, 95]).round(3), "controls", np.percentile(k.rho_esa / k.rho_ours, [5, 50, 95]).round(3), "range", o[["rho_ours", "rho_esa"]].min().min(), o[["rho_ours", "rho_esa"]].max().max())
