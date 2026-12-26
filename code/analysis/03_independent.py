"""Task 3: evidence without Gaia photometry on the conflicts, and on the tier A - LCDB conflicts. Writes tables/independent*.csv."""
from common import *
m = master(); rng = np.random.default_rng(1)
def tess():
    out = {}
    c = pd.read_csv(TESS + "/results/candidates_tess.csv"); c["sector"] = c.file.str.extract(r"_s(\d+)_")[0].astype(int)
    for r in c.itertuples(): out[r.number] = (r.p_tess, r.sector)
    e = pd.read_csv(TESS + "/results/eval_control.csv"); e = e[(e.status == "ok") & (e.dchi_alt >= 46.3)]     # frozen rule: detection 46.3, doubling 0.44
    for r in e.itertuples(): out[r.number] = (2 * r.p_tess if r.dchi_half < .44 * r.dchi else r.p_tess, int(r.file.split("_s")[1].split("_")[0]))
    return out
T = tess(); mc = lit("mcneill2023"); vv = lit("vavilov2025"); er = lit("erasmus2020")
src = {"LCDB U>=3- (held-out half)": m.lc_p[m.test & m.U3], "LCDB U=2 (held-out half)": m.lc_p[m.test & ~m.U3], "McNeill 2023 (TESS)": mc, "Vavilov & Carry 2025 (TESS)": vv, "Erasmus 2020 (ATLAS)": er,
       "own TESS check": pd.Series({n: v[0] for n, v in T.items()}), "own TESS check, without sectors 27/39/55/65": pd.Series({n: v[0] for n, v in T.items() if v[1] not in (27, 39, 55, 65)})}
src["McNeill and Vavilov & Carry, where both agree"] = pd.Series({n: vv[n] for n in vv.index.intersection(mc.index) if same(mc[n], vv[n])})
rows = []
def two(p, r): return same(p, r) | same(p, 2 * r) | same(p, r / 2)
for nm, s in src.items():
    s = s[s.index.isin(m.index)]
    for grp, sel in (("conflicts", m.conf), ("tier A, ESA agrees", m.A & m.esa_p.notna() & ~m.conf), ("tier A, no ESA", m.A & m.esa_p.isna())):
        n = m.index[sel].intersection(s.index); po, pe, r = m.period_h[n].values, m.esa_p[n].values, s[n].values
        o, e = same(po, r), same(pe, r); w = wilson(o.sum(), len(n)); ch = np.mean([same(po, rng.permutation(r)).sum() for _ in range(500)]) if len(n) else 0
        rows.append((nm, grp, len(n), int(o.sum()), *(round(100 * x, 1) for x in w), int(e.sum()), int((~o & ~e).sum()), int(two(po, r).sum()), int(two(pe, r).sum()), round(ch, 1)))
t = pd.DataFrame(rows, columns=["source", "group", "n", "ours", "ours_pct", "lo95", "hi95", "esa", "neither", "ours_with_factor2", "esa_with_factor2", "ours_chance"]); t.to_csv(TAB + "/independent.csv", index=False); print(t.to_string())
# union of the non-Gaia sources, one vote per asteroid
c = m[m.conf]; vote = {}
for n in c.index:
    v = [x for x in ([m.lc_p[n]] if m.test[n] and m.U3[n] else []) + [s[n] for s in (vv, er, mc) if n in s.index] + ([T[n][0]] if n in T else [])]
    if v: vote[n] = (any(same(c.period_h[n], x) for x in v), any(same(c.esa_p[n], x) for x in v))
v = pd.DataFrame(vote, index=["ours", "esa"]).T; print("conflicts with any non-Gaia period", len(v), "ours matched by at least one", int(v.ours.sum()), "ESA by at least one", int(v.esa.sum()), "both", int((v.ours & v.esa).sum())); print("ESA matched:\n", c.loc[v.index[v.esa]][["period_h", "esa_p", "dh_p", "lc_p", "U"]].to_string())
# conflicts outside D&H 2026: the set where the D&H check is silent
x = m.conf & m.dh_p.isna(); rows = []
for nm, s in src.items():
    n = m.index[x].intersection(s.index); rows.append((nm, len(n), int(same(m.period_h[n], s[n]).sum()), int(same(m.esa_p[n], s[n]).sum())))
print("conflicts NOT in D&H 2026:", int(x.sum())); t = pd.DataFrame(rows, columns=["source", "n", "ours", "esa"]); t.to_csv(TAB + "/independent_not_in_dh26.csv", index=False); print(t.to_string())
# tier A against LCDB in the held-out half: who is right, by non-Gaia surveys
k = m.test & m.A & ~same(m.period_h, m.lc_p); print("tier A - LCDB conflicts", int(k.sum()), "by U", m[k].U.value_counts().to_dict()); rows = []
for nm, s in [(n, s) for n, s in src.items() if "LCDB" not in n] + [("D&H 2026", m.dh_p.dropna())]:
    n = m.index[k].intersection(s.index); rows.append((nm, len(n), int(same(m.period_h[n], s[n]).sum()), int(same(m.lc_p[n], s[n]).sum())))
t = pd.DataFrame(rows, columns=["source", "n", "with_ours", "with_LCDB"]); t.to_csv(TAB + "/independent_lcdb_conflicts.csv", index=False); print(t.to_string())
