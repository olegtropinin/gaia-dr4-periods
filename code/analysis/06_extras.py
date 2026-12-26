"""Small numbers quoted in ANALYSIS.md: daily-alias chance rate, doubled cases, coverage of the conflicts by outside evidence."""
from common import *
m = master(); rng = np.random.default_rng(3); ok = same(m.period_h, m.lc_p); t = m.test & m.A
b = m[t & ~ok]; day = lambda p, q: (np.abs(np.abs(48 / p - 48 / q) - 1) < .02) | (np.abs(np.abs(48 / p - 48 / q) - 2) < .02)
p, q = b.period_h.values, b.lc_p.values; print("tier A - LCDB conflicts:", len(b), "daily alias 1 or 2 per day", int(day(p, q).sum()), "chance", round(np.mean([day(p, rng.permutation(q)).sum() for _ in range(1000)]), 1), "by U", b[day(p, q)].U.value_counts().to_dict())
d = m[t & same(m.period_h, 2 * m.lc_p)]; print("doubled", len(d), "LCDB period < 2.2 h", int((d.lc_p < 2.2).sum()), "ESA has our value", int(same(d.period_h, d.esa_p).sum()), "of", int(d.esa_p.notna().sum()), "| D&H 2026 has our value", int(same(d.period_h, d.dh_p).sum()), "of", int(d.dh_p.notna().sum()), "U", d.U.value_counts().to_dict())
mc, vv, er = lit("mcneill2023"), lit("vavilov2025"), lit("erasmus2020")
for nm, s in (("McNeill", mc), ("Vavilov", vv), ("Erasmus", er)): x = d.index.intersection(s.index); print("  doubled cases in", nm, len(x), "same as ours", int(same(d.period_h[x], s[x]).sum()), "same as LCDB", int(same(d.lc_p[x], s[x]).sum()))
c = m[m.conf]; h = {"D&H 2026": c.dh_p.notna(), "LCDB U>=2 any half": c.cal, "McNeill": c.index.isin(mc.index), "Vavilov": c.index.isin(vv.index), "Erasmus": c.index.isin(er.index)}; print("conflicts with outside evidence", {k: int(v.sum()) for k, v in h.items()}, "any", int(np.any(list(map(np.asarray, h.values())), 0).sum()), "of", len(c))
print("conflicts, LCDB both halves", rate(same(c.period_h, c.lc_p).sum(), c.cal.sum()))
n = m[m.A & m.esa_p.isna() & (m.published_before_dr4 == 0)]; print("new", len(n), "expected wrong if as TEST no-ESA (67/495)", round(len(n) * 67 / 495), "| if as U>=3- no-ESA (3/70)", round(len(n) * 3 / 70), "| sum(1-P)", round((1 - n.prob_correct).sum()))
x = m[m.A & (m.period_h < 2.4)]; print("tier A below 2.4 h", len(x), "min", x.period_h.min()); e = np.median((48 / c.esa_p - 48 / c.period_h)[lambda z: (z + 12).abs() < .05]); z = (48 / c.esa_p - 48 / c.period_h)[lambda z: (z + 12).abs() < .05].values
bs = [np.median(rng.choice(z, len(z))) for _ in range(2000)]; print("median of the -12 family", round(float(e), 4), "bootstrap 95 %", np.percentile(bs, [2.5, 97.5]).round(4), "3 x 3.997 =", 3 * 3.997)
v = m[t & m.dh_p.notna()]; print("LCDB U>=3- conflicts of tier A:", m[t & m.U3 & ~ok][["period_h", "lc_p", "U", "amp", "esa_p", "dh_p"]].to_string())
r = m[m.esa_p.notna()]; print("ESA periods with score<.8 that tier A confirms", int((r.A & (r.score < .8) & ~r.conf).sum()), "| tier A replaces", int((r.A & (r.score < .8) & r.conf).sum()))
