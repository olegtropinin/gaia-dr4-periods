"""Task 2: anatomy of the 1,688 conflicts. Writes tables/conflict_*.csv."""
from common import *
m = master(); c = m[m.conf].copy(); Po, Pe = c.period_h.values, c.esa_p.values; Fo, Fe = 48 / Po, 48 / Pe; N = len(c)
rng = np.random.default_rng(20261226)
def shuffled(f, k=1000):
    x = np.array([f(Fo, rng.permutation(Fe)).sum() for _ in range(k)]); return x.mean(), x.std()
print("== period distributions (percentiles 5 25 50 75 95)"); print("ours", np.percentile(Po, [5, 25, 50, 75, 95]).round(2), "ESA", np.percentile(Pe, [5, 25, 50, 75, 95]).round(2))
bins = [2, 2.4, 3, 4, 6, 10, 20, 50, 100, 1e5]; h = pd.DataFrame({"lo_h": bins[:-1], "hi_h": bins[1:], "conflicts_ours": np.histogram(Po, bins)[0], "conflicts_esa": np.histogram(Pe, bins)[0]})
a = m[m.A & m.esa_p.notna()]; h["tierA_with_esa_by_ours"] = np.histogram(a.period_h, bins)[0]; h["conflict_rate_pct"] = (100 * h.conflicts_ours / h.tierA_with_esa_by_ours).round(1)
h.to_csv(TAB + "/conflict_periods.csv", index=False); print(h.to_string()); print("ESA longer than ours:", int((Pe > Po).sum()), "ESA > 100 h:", int((Pe > 100).sum()), "ours < 2.4 h:", int((Po < 2.4).sum()))
# aliases of the Gaia spin
def alias(G, w, kind="both"):
    def f(fo, fe):
        o = np.zeros(len(fo), bool)
        for x, nm in ((fe - fo, "diff"), (fe + fo, "sum")):
            k = np.round(x / G)
            if kind in (nm, "both"): o |= (np.abs(x - k * G) < w) & (k != 0)
        return o
    return f
rows = []
for G in (4.0, 3.997):
    for w in (.01, .02, .05, .1):
        for kind in ("diff", "sum", "both"):
            n = alias(G, w, kind)(Fo, Fe).sum(); mu, sd = shuffled(alias(G, w, kind)); rows.append((G, w, kind, n, round(mu, 1), round(sd, 1), round(n - mu, 1), round(100 * n / N, 1), round(100 * (n - mu) / N, 1)))
t = pd.DataFrame(rows, columns=["spin_freq", "halfwidth", "relation", "n", "chance_mean", "chance_sd", "excess", "pct", "excess_pct"]); t.to_csv(TAB + "/conflict_alias.csv", index=False); print(t.to_string())
rows = []
for sgn, nm in ((-1, "F_ESA - F_ours"), (1, "F_ESA + F_ours")):
    for k in range(-6, 12):
        if k == 0: continue
        f = lambda fo, fe: np.abs(fe + sgn * fo - 4 * k) < .05
        n = f(Fo, Fe).sum()
        if n >= 5: mu, sd = shuffled(f); rows.append((nm, 4 * k, n, round(mu, 1), round(sd, 1), round(float(np.median((Fe + sgn * Fo)[f(Fo, Fe)])), 4)))
t = pd.DataFrame(rows, columns=["relation", "value_per_day", "n", "chance_mean", "chance_sd", "median_value"]); t.to_csv(TAB + "/conflict_alias_families.csv", index=False); print(t.to_string())
# the regime where aliasing matters
for lo, hi in ((2, 3), (3, 4), (4, 6), (6, 10), (10, 100)):
    k = (Po >= lo) & (Po < hi); f = alias(4., .05); x = f(Fo, Fe)[k].sum(); mu = np.mean([f(Fo[k], rng.permutation(Fe[k])).sum() for _ in range(300)]); print(f"alias share, ours {lo}-{hi} h: {x}/{k.sum()} chance {mu:.1f}")
# daily and sampling windows, simple ratios
rows = []
for nm, f in [(f"|dF| = {x} /d", (lambda x: lambda fo, fe: np.abs(np.abs(fe - fo) - x) < .02)(x)) for x in (1, 2, 3)] + [(f"F_ESA + F_ours = {x} /d", (lambda x: lambda fo, fe: np.abs(fe + fo - x) < .02)(x)) for x in (1, 2)] + \
          [("|dF| = 13.52 /d (106.5 min)", lambda fo, fe: np.abs(np.abs(fe - fo) - 1440 / 106.5) < .05)] + \
          [(f"P_ESA/P_ours = {a}/{b}", (lambda r: lambda fo, fe: np.abs(fo / fe / r - 1) < .03)(a / b)) for a, b in ((2, 1), (1, 2), (3, 1), (1, 3), (3, 2), (2, 3), (4, 1), (1, 4), (4, 3), (3, 4))] + [("|P_ESA/P_ours - 1| in 0.03-0.10", lambda fo, fe: (np.abs(fo / fe - 1) >= .03) & (np.abs(fo / fe - 1) < .1))]:
    mu, sd = shuffled(f); rows.append((nm, int(f(Fo, Fe).sum()), round(mu, 1), round(sd, 1)))
t = pd.DataFrame(rows, columns=["relation", "n", "chance_mean", "chance_sd"]); t.to_csv(TAB + "/conflict_ratios.csv", index=False); print(t.to_string())
expl = alias(4., .05)(Fo, Fe); sim = np.zeros(N, bool)
for r in (2, .5, 3, 1 / 3, 1.5, 2 / 3): sim |= np.abs(Pe / Po / r - 1) < .03
near = np.abs(Pe / Po - 1) < .1; print("classes: alias", expl.sum(), "| simple ratio, not alias", (sim & ~expl).sum(), "| within 3-10 %, neither", (near & ~sim & ~expl).sum(), "| no simple relation", (~near & ~sim & ~expl).sum(), "| of those ESA > 50 h", ((~near & ~sim & ~expl) & (Pe > 50)).sum())
# our own periods near sampling frequencies
F = 48 / m.period_h
for k in (4, 8, 12, 16, 20):
    for nm, s in (("tier A", m.A), ("all v4", m.A | True)):
        x = F[s]; n = (np.abs(x - k) < .05).sum(); b = ((np.abs(x - k) > .15) & (np.abs(x - k) < .65)).sum() / 10; print(f"pile-up of OUR periods at F={k}: {nm} {n} against {b:.0f} expected from neighbours")
# dependence of the conflict rate
a = a.copy(); a["amp_model"] = 1 - a.ba_ratio; rows = []
def strat(nm, key, edges):
    for lo, hi in zip(edges[:-1], edges[1:]):
        k = a[(a[key] >= lo) & (a[key] < hi)]
        if len(k): p = wilson(k.conf.sum(), len(k)); rows.append((nm, lo, hi, len(k), int(k.conf.sum()), *(round(100 * v, 2) for v in p)))
strat("our period (h)", "period_h", [2, 3, 4, 6, 10, 20, 50, 100]); strat("LCDB amplitude (mag)", "amp", [0, .1, .2, .3, .5, .8, 3]); strat("ESA b/a", "ba_ratio", [0, .3, .5, .6, .7, .8, .9, 1.01])
strat("transits", "n_transits", [25, 30, 40, 50, 60, 80, 1000]); strat("ESA residual (mag)", "phot_inv_sol_residuals", [0, .03, .05, .08, .12, 9]); strat("Chawla score", "score", [0, .1, .2, .3, .4, .5, .6, .7, .8, .9, 1.01]); strat("our P(correct)", "prob_correct", [.833, .86, .89, .92, 1.0])
t = pd.DataFrame(rows, columns=["variable", "lo", "hi", "n", "conflicts", "pct", "lo95", "hi95"]); t.to_csv(TAB + "/conflict_dependence.csv", index=False); print(t.to_string())
# would the flags or the score have told the user?
print("tier A with ESA", len(a), "agree", int((~a.conf).sum())); fl = a.phot_inversion_flags.astype(int); rows = []
def det(nm, bad):
    x, y = bad[a.conf].sum(), bad[~a.conf].sum(); allb = None; rows.append((nm, int(x), round(100 * x / a.conf.sum(), 1), int(y), round(100 * y / (~a.conf).sum(), 1), round(100 * x / (x + y), 1)))
det("any flag bit 3-6", fl != 0)
for b, nm in ((8, "bit 3 residual"), (16, "bit 4 period"), (32, "bit 5 round"), (64, "bit 6 elongated")): det(nm, (fl & b) != 0)
for s in (.3, .5, .6, .7, .8, .9): det(f"score < {s}", a.score < s)
det("any flag or score < 0.8", (fl != 0) | (a.score < .8)); print("score missing", int(a.score.isna().sum()), "in conflicts", int(a[a.conf].score.isna().sum()))
t = pd.DataFrame(rows, columns=["warning", "conflicts_caught", "pct_of_conflicts", "good_ESA_periods_also_rejected", "pct_of_good", "pct_of_rejected_that_are_conflicts"]); t.to_csv(TAB + "/conflict_warnings.csv", index=False); print(t.to_string())
from sklearn.metrics import roc_auc_score as auc
k = a.score.notna(); print("AUC of score for conflict vs agreement", round(auc(~a.conf[k], a.score[k]), 4), "| residual", round(auc(a.conf, a.phot_inv_sol_residuals), 4))
print("conflicts: unflagged", int((fl[a.conf] == 0).sum()), "| score>=.8", int((a[a.conf].score >= .8).sum()), "| score>=.5", int((a[a.conf].score >= .5).sum()), "| unflagged and score>=.8", int(((fl == 0) & (a.score >= .8) & a.conf).sum()))
e = m[m.esa_p.notna()]; print("all solved ESA periods", len(e), "flagged", int((e.phot_inversion_flags != 0).sum()), "score<.8", int((e.score < .8).sum()), "score<.5", int((e.score < .5).sum()))
# does Chawla's table offer the right value? half period and five aliases
C = chawla(); col = ["P_half", "P_alias_Fp12", "P_alias_Fp16", "P_alias_12mF", "P_alias_16mF", "P_alias_28mF"]; X = C.reindex(c.index)[col].values
for tol in (.02, .03):
    hit = np.array([same(X[:, i], Po, tol) for i in range(6)]); ch = np.mean([np.any([same(X[:, i], q, tol) for i in range(6)], 0).sum() for q in (rng.permutation(Po) for _ in range(300))]); print(f"Chawla candidate periods containing ours at {tol}: {int(hit.any(0).sum())}/{N}, chance {ch:.0f}, by column", dict(zip(col, hit.sum(1).tolist())))
