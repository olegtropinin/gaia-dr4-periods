"""Task 6: the four figures (PDF and PNG in figures/) and the data behind them (tables/fig_*.csv)."""
import sys
from common import *
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
BLUE, ORANGE, AQUA, INK, INK2, GRID, GREY = "#257de0", "#f47230", "#00b894", "#191919", "#555555", "#e7e7e7", "#b9b9b9"
plt.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["Helvetica", "Arial", "DejaVu Sans"], "font.size": 8, "axes.labelsize": 8, "xtick.labelsize": 7.5, "ytick.labelsize": 7.5, "legend.fontsize": 7.5, "axes.edgecolor": "#888888", "axes.linewidth": .6,
                     "axes.labelcolor": INK, "text.color": INK, "xtick.color": INK2, "ytick.color": INK2, "xtick.major.width": .6, "ytick.major.width": .6, "pdf.fonttype": 42, "axes.spines.top": False, "axes.spines.right": False, "mathtext.default": "regular"})
COL = 3.46                                                                 # one column, 88 mm
def save(f, name):
    f.savefig(f"{FIG}/{name}.pdf", bbox_inches="tight", pad_inches=.03); f.savefig(f"{FIG}/{name}.png", dpi=300, bbox_inches="tight", pad_inches=.03); plt.close(f)
m = master(); a = m[m.A & m.esa_p.notna()].copy(); Fo, Fe = 48 / a.period_h, 48 / a.esa_p; k4 = lambda x: ((x - 4 * np.round(x / 4)).abs() < .05) & (np.round(x / 4) != 0)
a["alias"] = a.conf & (k4(Fe - Fo) | k4(Fe + Fo)); plain = lambda v, _: f"{v:g}"

# (a) our period against ESA's
f, ax = plt.subplots(figsize=(COL, 3.7)); g, o, b = a[~a.conf], a[a.conf & ~a.alias], a[a.alias]
ax.scatter(g.period_h, g.esa_p, s=1.5, c=GREY, lw=0, rasterized=True, label=f"agree ({len(g):,})"); ax.scatter(o.period_h, o.esa_p, s=5, c=ORANGE, lw=0, alpha=.75, rasterized=True, label=f"conflict, other ({len(o):,})"); ax.scatter(b.period_h, b.esa_p, s=6, c=BLUE, lw=0, rasterized=True, label=f"conflict, Gaia-spin alias ({len(b):,})")
x = np.linspace(48 / 24, 48 / .45, 200000); X = 48 / x; lab = {}
for nm, y in (("$F_{ours}$−12", X - 12), ("$F_{ours}$−16", X - 16), ("12−$F_{ours}$", 12 - X), ("16−$F_{ours}$", 16 - X), ("28−$F_{ours}$", 28 - X)):
    p = np.where((y > 48 / 9000) & (y < 48 / 2.3), 48 / np.where(y == 0, np.nan, y), np.nan); dash = nm[0] != "$"; ax.plot(x, p, c=INK, lw=.6, ls=(0, (3, 2)) if dash else "-", zorder=1.5, label={"$F_{ours}$−12": "curves: $F_{ESA} = F_{ours} - k$", "12−$F_{ours}$": "curves: $F_{ESA} = k - F_{ours}$"}.get(nm))
for t, xy, tx in (("$F_{ours}-12$", (3.9, 156), (5.2, 900)), ("$F_{ours}-16$", (2.9, 87), (1.24, 300)), ("$28-F_{ours}$", (3.2, 3.69), (1.33, 2.25))): ax.annotate(t, xy, tx, fontsize=7, color=INK, arrowprops=dict(arrowstyle="-", lw=.5, color=INK2, shrinkA=0, shrinkB=0), ha="left", va="center")
ax.text(97, 5.2, "$12-F_{ours}$", fontsize=7, ha="right", va="center"); ax.text(97, 2.35, "$16-F_{ours}$", fontsize=7, ha="right", va="center")
ax.set(xscale="log", yscale="log", xlim=(1.2, 100), ylim=(1.8, 9000), xlabel="This work: rotation period (h)", ylabel="ESA DR4: rotation period (h)")
for s, t in ((ax.xaxis, [2, 3, 5, 10, 20, 50, 100]), (ax.yaxis, [3, 10, 30, 100, 300, 1000, 3000])): s.set_major_locator(matplotlib.ticker.FixedLocator(t)); s.set_minor_locator(matplotlib.ticker.NullLocator()); s.set_major_formatter(plain)
h, l = ax.get_legend_handles_labels(); ax.legend(h, l, loc="lower center", bbox_to_anchor=(.45, 1.0), frameon=False, markerscale=2.2, handletextpad=.5, handlelength=1.8, borderaxespad=.1, labelspacing=.25); save(f, "fig_a_period_period")
a[["period_h", "esa_p", "conf", "alias"]].to_csv(TAB + "/fig_a_data.csv")

# (b) agreement with LCDB against number kept, held-out half
t = m[m.test].copy(); v3 = pd.read_csv("catalog.csv").set_index("number"); t["p3"], t["q3"] = v3.period_h, v3.prob_correct; r = []
def curve(p, q, lim=np.inf):
    s = pd.DataFrame(dict(q=q, ok=same(p, t.lc_p), p=p)).dropna(subset=["q", "p"]); s = s[s.p < lim].sort_values("q", ascending=False); return np.arange(1, len(s) + 1), s.ok.cumsum().values / np.arange(1, len(s) + 1), s.q.values
C = {"This work": (curve(t.period_h, t.prob_correct, 100), BLUE, "-"), "Fourier method": (curve(t.p3, t.q3, 100), ORANGE, (0, (5, 1.5))), "ESA period, ranked by Chawla score": (curve(t.esa_p, t.score), AQUA, (0, (1.5, 1.2)))}
f, ax = plt.subplots(figsize=(COL, 2.75)); ax.grid(c=GRID, lw=.5); ax.set_axisbelow(True)
for nm, ((n, p, q), c, ls) in C.items(): ax.plot(n[99:], 100 * p[99:], c=c, ls=ls, lw=1.6, label=nm); r.append(pd.DataFrame(dict(method=nm, kept=n, agreement=p, score=q)).iloc[99::25])
for nm, th, lb, off in (("This work", .833, "tier A", (6, 6)), ("Fourier method", None, None, None), ("ESA period, ranked by Chawla score", .8, "score 0.8", (-6, -11))):
    if th is None: continue
    (n, p, q), c, _ = C[nm]; i = int((t.A if th == .833 else t.score >= th).sum()) - 1; ax.plot(n[i], 100 * p[i], "o", ms=6, c=c, mec="white", mew=1); ax.annotate(lb, (n[i], 100 * p[i]), off, textcoords="offset points", fontsize=7.5, ha="left" if off[0] > 0 else "right"); print(nm, "at threshold", n[i], round(100 * p[i], 2))
ax.set(xlabel="Held-out LCDB asteroids kept", ylabel="Period agrees with LCDB (%)", xlim=(0, 10600), ylim=(50, 100)); ax.legend(loc="lower left", frameon=False, handlelength=2.6, borderaxespad=.2); save(f, "fig_b_kept_agreement"); pd.concat(r).to_csv(TAB + "/fig_b_data.csv", index=False)
for N in (2000, 3000, 4000, 4915, 6000, 7000): print("kept", N, {k: round(100 * v[0][1][N - 1], 1) for k, v in C.items() if len(v[0][0]) >= N})
for A in (.95, .9, .85): print("largest kept at agreement >=", A, {k: int(v[0][0][v[0][1] >= A].max()) for k, v in C.items()})
u = t[t.U3]; print("U>=3-: v4 tier A", rate(same(u.period_h, u.lc_p)[u.A].sum(), u.A.sum()), "| ESA score>=.8", rate(same(u.esa_p, u.lc_p)[u.score >= .8].sum(), (u.score >= .8).sum()), "| ESA same number as tier A", (lambda s: round(100 * same(s.esa_p, s.lc_p).mean(), 1))(u.sort_values("score", ascending=False).head(int(u.A.sum()))))

# (d) periods of the conflicts and frequency differences
c = a[a.conf]; fo, fe = 48 / c.period_h.values, 48 / c.esa_p.values; f, (ax, ay) = plt.subplots(2, 1, figsize=(COL, 4.3), gridspec_kw=dict(hspace=.42)); e = np.logspace(np.log10(2), 4, 45)
hs, he = np.histogram(c.period_h, e)[0], np.histogram(c.esa_p, e)[0]; ax.stairs(hs, e, fill=True, color=BLUE, alpha=.25); ax.stairs(hs, e, color=BLUE, lw=1.4, label="This work"); ax.stairs(he, e, color=ORANGE, lw=1.4, ls=(0, (4, 1.2)), label="ESA DR4")
ax.set(xscale="log", xlim=(2, 1e4), xlabel="Rotation period (h)", ylabel="Asteroids per bin"); ax.xaxis.set_major_locator(matplotlib.ticker.FixedLocator([2, 5, 10, 30, 100, 1000, 10000])); ax.xaxis.set_minor_locator(matplotlib.ticker.NullLocator()); ax.xaxis.set_major_formatter(plain); ax.legend(frameon=False, loc="upper right")
rng = np.random.default_rng(5); e2 = np.arange(-20.1, 10.3, .2); hd = np.histogram(fe - fo, e2)[0]; sh = np.mean([np.histogram(rng.permutation(fe) - fo, e2)[0] for _ in range(400)], 0)
ay.stairs(hd, e2, fill=True, color=BLUE, label="observed pairs"); ay.stairs(sh, e2, color=INK, lw=1, baseline=None, label="shuffled pairs"); ay.set(xlim=(-20, 10), xlabel="$F_{ESA} - F_{ours}$ (cycles per day)", ylabel="Asteroids per bin", xticks=range(-20, 11, 4)); ay.legend(frameon=False, loc="upper right")
for x in (-12, -16): i = np.argmin(abs((e2[1:] + e2[:-1]) / 2 - x)); ay.annotate(f"−{-x}", (x, hd[i]), (0, 2), textcoords="offset points", ha="center", va="bottom", fontsize=7.5)
ay.set_ylim(0, hd.max() * 1.1); [z.text(-.17, 1.03, s, transform=z.transAxes, fontweight="bold", fontsize=9) for z, s in ((ax, "a"), (ay, "b"))]; save(f, "fig_d_conflict_distribution")
pd.DataFrame(dict(lo_h=e[:-1], hi_h=e[1:], ours=hs, esa=he)).to_csv(TAB + "/fig_d_periods.csv", index=False); pd.DataFrame(dict(lo=e2[:-1], hi=e2[1:], observed=hd, shuffled=sh.round(2))).to_csv(TAB + "/fig_d_differences.csv", index=False)

# (c) four examples by rule: held-out conflicts whose period LCDB U>=3- confirms; four groups; in each the object of median P(correct) (lower median, ties to the lower number)
sys.path.insert(0, os.getcwd()); import ell, geom, nbody; from ell_dev import make
s = c[c.test & c.U3 & same(c.period_h, c.lc_p)].copy(); so, se = 48 / s.period_h, 48 / s.esa_p; G = [("alias, difference", k4(se - so)), ("alias, sum", k4(se + so) & ~k4(se - so)), ("no alias, ESA < 50 h", ~s.alias & (s.esa_p < 50)), ("no alias, ESA ≥ 50 h", ~s.alias & (s.esa_p >= 50))]; pick = []
REL = lambda n: f"alias, F(ESA) = F(ours) − {round(fd):.0f}" if abs((fd := 48 / c.period_h[n] - 48 / c.esa_p[n]) - 4 * round(fd / 4)) < .05 else f"alias, F(ESA) = {48 / c.period_h[n] + 48 / c.esa_p[n]:.0f} − F(ours)"
for nm, kk in G: q = s[kk].reset_index().sort_values(["prob_correct", "number"]); pick.append((nm, len(q), int(q.number.iloc[(len(q) - 1) // 2])))
print("pool", len(s), pick); T = dict(np.load("data/transits.npz")); idx = [int(np.searchsorted(T["nums"], n)) for _, _, n in pick]; J = dict(make(T, geom.load_elements(), nbody.Planets(), idx)); names = lcdb().Name
f, axs = plt.subplots(4, 2, figsize=(COL * 1.5, 6.6), sharex=True, gridspec_kw=dict(hspace=.42, wspace=.08)); rec = []; P = ell.sphere(1500)
for row, (nm, cnt, n) in zip(axs, pick):
    d = ell.prepare(*J[n]); span = d["t"].max(); lim = []
    for ax, per, who, col in ((row[0], c.period_h[n], "Our", BLUE), (row[1], c.esa_p[n], "ESA", ORANGE)):
        f0 = 24 / per; df = 1 / span / 40; gchi = ell.grid_chi2(d, P, f0 - 10 * df, df, 21, key="fine"); i, j = np.unravel_index(gchi.argmin(), gchi.shape); fr = f0 + (j - 10) * df
        A, w, phi = ell.pole_terms(d, P[i]); chi, k = ell.solve(d, P[i], fr); base = np.maximum((A @ k[:3]) / d["w"], .05); rot = -1.25 * np.log10(d["F2"] / base); s2 = w / d["w"]; ang = phi - 2 * np.pi * fr * d["t"]; mod = np.maximum(base + s2 * (k[3] * np.cos(2 * ang) + k[4] * np.sin(2 * ang)), .05); res = d["y"] - np.median(d["y"]) + 1.25 * np.log10(mod); rms = float(np.sqrt(np.mean(res ** 2)))
        off = np.arctan2(k[4], k[3]) / 2; ph = ((ang - off) / (2 * np.pi)) % 1; x = np.linspace(0, 1, 300); im = np.median(s2) / np.median(base) * np.hypot(k[3], k[4]); cur = -1.25 * np.log10(np.maximum(1 + im * np.cos(4 * np.pi * x), .05))
        ax.plot(x, cur, c=INK, lw=.9, zorder=1); ax.plot(ph, rot, "o", ms=3, c=col, mec="white", mew=.3); ax.grid(c=GRID, lw=.4); ax.set_axisbelow(True); lim += list(np.percentile(rot, [0, 100])); ax.set_title(f"{who} period: {per:.4g} h, rms {rms:.3f} mag", fontsize=7.5, loc="left", pad=3); rec.append((n, names[n], nm, cnt, who, per, 24 / fr, chi, rms, len(ph), c.lc_p[n], c.U[n]))
    pad = .06 * (max(lim) - min(lim)); [ax.set_ylim(max(lim) + pad, min(lim) - pad) for ax in row]; row[1].tick_params(labelleft=False); row[0].set_ylabel("Relative mag"); row[0].text(0, 1.2, f"({n}) {names[n]}: {REL(n) if c.alias[n] else nm}; LCDB {c.lc_p[n]:.4g} h", transform=row[0].transAxes, fontsize=8, fontweight="bold")
[ax.set(xlabel="Rotational phase", xlim=(0, 1), xticks=[0, .25, .5, .75, 1], xticklabels=["0", "0.25", "0.5", "0.75", "1"]) for ax in axs[-1]]; f.subplots_adjust(hspace=.62); f.text(.5, .945, "The same ellipsoid model, refitted at each of the two periods", ha="center", fontsize=8, color=INK2); save(f, "fig_c_examples")
z = pd.DataFrame(rec, columns=["number", "name", "group", "group_size", "source", "period_h", "refined_period_h", "chi2", "rms_mag", "n_transits_used", "lcdb_h", "U"]); z.to_csv(TAB + "/fig_c_examples.csv", index=False); print(z.to_string())

# (e) residual of a reimplementation of ESA's objective at the two periods
o = pd.read_csv(TAB + "/esa_objective.csv").set_index("number"); c, k = o[o.role == "conflict"], o[o.role == "control"]; n = int((c.rho_ours < .98 * c.rho_esa).sum())
f, ax = plt.subplots(figsize=(COL, 3.6)); lim = (.01, .5); ax.plot(lim, lim, c=INK, lw=.8, zorder=1); ax.scatter(c.rho_ours, c.rho_esa, s=5, c=ORANGE, lw=0, alpha=.75, rasterized=True, label=f"ESA and our period differ ({len(c):,})"); ax.scatter(k.rho_ours, k.rho_esa, s=5, c=BLUE, lw=0, alpha=.9, rasterized=True, label=f"control: the periods agree ({len(k)})")
ax.set(xscale="log", yscale="log", xlim=lim, ylim=lim, xlabel="Residual at our period (mag)", ylabel="Residual at ESA's period (mag)", aspect="equal"); ax.grid(c=GRID, lw=.4); ax.set_axisbelow(True)
for z in (ax.xaxis, ax.yaxis): z.set_major_locator(matplotlib.ticker.FixedLocator([.01, .02, .05, .1, .2, .5])); z.set_minor_locator(matplotlib.ticker.NullLocator()); z.set_major_formatter(plain)
q = c.loc[39899]; ax.plot(q.rho_ours, q.rho_esa, "o", ms=6, mfc="none", mec=INK, mew=1); ax.annotate("(39899)", (q.rho_ours, q.rho_esa), (.062, .017), fontsize=7.5, arrowprops=dict(arrowstyle="-", lw=.6, color=INK2, shrinkB=4), va="center")
ax.text(.0112, .44, f"lower by > 2 % at our period:\n{n:,} of {len(c):,}", fontsize=7.5, va="top"); ax.text(.0135, .0112, "equal residuals", fontsize=7, color=INK2, va="bottom"); ax.legend(loc="lower center", bbox_to_anchor=(.45, 1.0), frameon=False, markerscale=2.2, handletextpad=.3, borderaxespad=.1, labelspacing=.25); save(f, "fig_e_esa_objective")
