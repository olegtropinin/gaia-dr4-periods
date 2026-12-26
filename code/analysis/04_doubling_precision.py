"""Tasks 4 and 5: ratio errors against LCDB by amplitude; precision, completeness, arbitration. Writes tables/doubling.csv, named_failures.csv, precision.csv, completeness.csv."""
import json
from common import *
m = master(); raw = {}
for f in glob.glob("v4_real/*.jsonl"):
    for l in open(f):
        x = json.loads(l)
        if "p_best" in x: raw[x["num"]] = x
m["amp4"] = pd.Series({n: x["amp"] for n, x in raw.items()}); m["p2"] = pd.Series({n: x["p_second"] for n, x in raw.items()}); r = m.period_h / m.lc_p
cl = np.select([same(r, 1), same(r, 2), same(r, .5), same(r, 3) | same(r, 1 / 3) | same(r, 1.5) | same(r, 2 / 3) | same(r, 4) | same(r, .25)], ["1", "2", "1/2", "other ratio"], "none"); m["cl"] = cl
F, G = 48 / m.period_h, 48 / m.lc_p; m["day"] = ((F - G).abs() - 1).abs().lt(.02) | ((F - G).abs() - 2).abs().lt(.02)
sp = lambda x: ((x - 4 * np.round(x / 4)).abs() < .05) & (np.round(x / 4) != 0)
m["spin"] = sp(F - G) | sp(F + G)
rows = []
def ratios(nm, s):
    v = m[s]; n = len(v)
    if not n: return
    k = v.cl.value_counts(); w = wilson(k.get("2", 0), n); bad = v.cl.ne("1") & v.cl.ne("2") & v.cl.ne("1/2")
    rows.append((nm, n, *(int(k.get(c, 0)) for c in ("1", "2", "1/2", "other ratio", "none")), int((bad & v.day).sum()), int((bad & v.spin).sum()), round(100 * k.get("1", 0) / n, 1), round(100 * w[0], 2), round(100 * w[1], 2), round(100 * w[2], 2)))
t = m.test; ed = [0, .1, .15, .2, .3, .5, 5]
for base, s in (("tier A", t & m.A), ("tier A, U>=3-", t & m.A & m.U3), ("all v4", t), ("all v4, U>=3-", t & m.U3)):
    ratios(base, s); ratios(base + ", no amplitude", s & m.amp.isna())
    for a, b in zip(ed[:-1], ed[1:]): ratios(f"{base}, LCDB amplitude {a}-{b}", s & (m.amp >= a) & (m.amp < b))
for a, b in zip([0, .1, .15, .2, .3, .5], [.1, .15, .2, .3, .5, 9]): ratios(f"tier A, model amplitude {a}-{b}", t & m.A & (m.amp4 >= a) & (m.amp4 < b))
d = pd.DataFrame(rows, columns=["sample", "n", "match", "ours=2xLCDB", "ours=LCDB/2", "other_ratio", "no_ratio", "of_which_daily_alias", "of_which_gaia_alias", "match_pct", "double_pct", "lo95", "hi95"]); d.to_csv(TAB + "/doubling.csv", index=False); print(d.to_string())
print("amplitude composition: tier A TEST amp<0.2:", int((t & m.A & (m.amp < .2)).sum()), "of", int((t & m.A).sum()), "| model amp<0.2, tier A all", rate((m.A & (m.amp4 < .2)).sum(), m.A.sum()), "| new without ESA", rate((m.A & m.esa_p.isna() & (m.published_before_dr4 == 0) & (m.amp4 < .2)).sum(), (m.A & m.esa_p.isna() & (m.published_before_dr4 == 0)).sum()))
print("doubled in tier A TEST:\n", m[t & m.A & (m.cl == "2")][["period_h", "lc_p", "U", "amp", "amp4", "prob_correct", "esa_p", "dh_p"]].to_string())
L = lcdb(); q = m.loc[[1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 20]].copy(); q["name"] = L.Name[q.index]; q = q[["name", "period_h", "prob_correct", "tier", "amp", "amp4", "lc_p", "esa_p", "dh_p", "p2", "cl", "test"]]; q.to_csv(TAB + "/named_failures.csv"); print(q.to_string())
# precision
ok = same(m.period_h, m.lc_p); rows = []
def pr(kind, nm, s, o=ok): k = int((s & o).sum()); n = int(s.sum()); rows.append((kind, nm, k, n, *(round(100 * v, 1) for v in wilson(k, n)))) if n else None
for tr, T in (("A", m.A), ("B", m.B)):
    pr("tier", f"tier {tr}", t & T); pr("tier", f"tier {tr}, U>=3-", t & T & m.U3)
    for a, b in ((2, 2.4), (2.4, 3), (3, 4), (4, 6), (6, 10), (10, 20), (20, 50), (50, 100)): s = t & T & (m.period_h >= a) & (m.period_h < b); pr("period", f"tier {tr}, {a}-{b} h", s); pr("period", f"tier {tr}, {a}-{b} h, U>=3-", s & m.U3)
    for a, b in ((25, 30), (30, 40), (40, 50), (50, 60), (60, 80), (80, 999)): pr("transits", f"tier {tr}, {a}-{b-1} transits", t & T & (m.n_transits >= a) & (m.n_transits < b))
    for nm, s in (("ESA period agrees", m.esa_p.notna() & same(m.period_h, m.esa_p)), ("ESA period differs", m.esa_p.notna() & ~same(m.period_h, m.esa_p)), ("no ESA period", m.esa_p.isna())): pr("ESA", f"tier {tr}, {nm}", t & T & s); pr("ESA", f"tier {tr}, {nm}, U>=3-", t & T & s & m.U3)
# transfer to the 1,680 new periods: TEST objects without ESA period, reweighted to their P(correct), transit and brightness mix
new = m.A & m.esa_p.isna() & (m.published_before_dr4 == 0); g = t & m.A & m.esa_p.isna()
for v, e in (("prob_correct", [.833, .86, .89, .92, 1]), ("n_transits", [25, 35, 45, 55, 200]), ("amp4", [0, .2, .3, .45, 9]), ("period_h", [2, 4, 6, 12, 100])):
    b1, b2 = pd.cut(m[v][new], e, right=False), pd.cut(m[v][g], e, right=False); w = b1.value_counts(normalize=True, sort=False); acc = pd.Series(ok, m.index)[g].groupby(b2, observed=False).agg(["mean", "size"]); print(f"new periods, TEST no-ESA precision reweighted by {v}: {100*(w*acc['mean']).sum():.1f} %", acc["size"].tolist(), w.round(2).tolist())
print("mean P(correct): new", round(m.prob_correct[new].mean(), 3), "TEST no-ESA", round(m.prob_correct[g].mean(), 3))
# arbitration
bad = t & m.A & ~ok; dn = m.dh_p.notna(); us, th = same(m.period_h, m.dh_p), same(m.lc_p, m.dh_p); k = int((t & m.A & ok).sum()); n = int((t & m.A).sum())
print("tier A LCDB conflicts", int(bad.sum()), "in D&H", int((bad & dn).sum()), "with us", int((bad & dn & us).sum()), "with LCDB", int((bad & dn & th).sum()), "both", int((bad & dn & us & th).sum()))
x = int((bad & dn & us & ~th).sum()); rows.append(("arbitrated", "tier A, D&H 2026 arbitrates (upper side)", k + x, n, *(round(100 * v, 1) for v in wilson(k + x, n))))
s = t & m.A & dn; pr("arbitrated", "tier A in D&H 2026, vs LCDB", s); pr("arbitrated", "tier A not in D&H 2026, vs LCDB", t & m.A & ~dn); pr("arbitrated", "tier A not in D&H 2026, vs LCDB U>=3-", t & m.A & ~dn & m.U3)
pd.DataFrame(rows, columns=["kind", "sample", "correct", "n", "pct", "lo95", "hi95"]).to_csv(TAB + "/precision.csv", index=False); print(pd.DataFrame(rows).to_string())
# completeness
cnt = dict(zip(*(lambda z: (z["nums"].tolist(), z["count"].tolist()))(np.load("data/transits.npz")))); Lc = L[(L.U.isin(["2-", "2", "2+", "3-", "3"])) & (L.lc_p > 0)]; Lt = Lc[[held_out(i) for i in Lc.index]]; e25 = Lt.index[[cnt.get(i, 0) >= 25 for i in Lt.index]]
print("LCDB TEST asteroids", len(Lt), "with >=25 transits", len(e25), "solved", int(t.sum())); rows = []
def comp(nm, s): n = int(s.sum()); rows.append((nm, n, int((s & m.A).sum()), int((s & m.A & ok).sum()), round(100 * (s & m.A & ok).sum() / n, 1), int((s & ok).sum()), round(100 * (s & ok).sum() / n, 1)))
comp("all", t); comp("U>=3-", t & m.U3)
for a, b in ((0, 2.4), (2.4, 4), (4, 6), (6, 10), (10, 20), (20, 50), (50, 100), (100, 1e9)): comp(f"U>=3-, LCDB period {a}-{b:g} h", t & m.U3 & (m.lc_p >= a) & (m.lc_p < b))
for a, b in zip(ed[:-1], ed[1:]): comp(f"U>=3-, amplitude {a}-{b}", t & m.U3 & (m.amp >= a) & (m.amp < b))
for a, b in ((25, 35), (35, 50), (50, 70), (70, 999)): comp(f"U>=3-, {a}-{b-1} transits", t & m.U3 & (m.n_transits >= a) & (m.n_transits < b))
c = pd.DataFrame(rows, columns=["sample", "n_solved", "tierA", "tierA_correct", "completeness_pct", "all_v4_correct", "all_v4_correct_pct"]); c.to_csv(TAB + "/completeness.csv", index=False); print(c.to_string())
print("tier A share of solved: LCDB", rate((t & m.A).sum(), t.sum()), "| uncatalogued", rate((m.A & m.lc_p.isna()).sum(), m.lc_p.isna().sum()))
