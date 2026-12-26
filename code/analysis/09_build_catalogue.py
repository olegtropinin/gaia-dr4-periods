"""Released catalogue. Usage (cwd = work directory): python 09_build_catalogue.py <outdir>"""
import sys, os, glob, gzip; sys.path.insert(0, os.getcwd())
import numpy as np, pandas as pd
from feats import rd
out = sys.argv[1]; a = pd.read_csv("catalog_v4.csv").set_index("number"); V = rd("v4_real"); v = pd.DataFrame({n: dict(second_period_h=r["p_second"], chi2_ratio_second=r["unique"], model_amp_f2=r["amp"], rchi2=r["rchi2"], span_d=r["span"], pole_lon_deg=r["lam"], c0=r["c"][0], c1=r["c"][1], R=float(np.hypot(r["c"][3], r["c"][4]))) for n, r in V.items()}).T.reindex(a.index)
e = pd.read_csv("v4_extra/errors.csv").set_index("number").reindex(a.index); H = {}
for l in gzip.open("data/ELEMENTS.NUMBR.gz", "rt"):
    if l[:6].strip().isdigit():
        try: H[int(l[:6])] = float(l[25:].split()[7])
        except (ValueError, IndexError): pass
s = pd.concat(pd.read_parquet(f, columns=["number_mp", "phot_inversion_flags", "phot_inv_sol_residuals"]) for f in glob.glob("data/src/*.parquet")); s = s[s.number_mp > 0].drop_duplicates("number_mp").set_index("number_mp").reindex(a.index)
K = 1.65                                                     # 68 % of |ours - D&H 2026| is within 1.65 formal sigma
o = pd.DataFrame({"period_h": a.period_h, "period_err_h": (K * e.sig_cycles / e["T"] * a.period_h ** 2 / 24), "prob_correct": a.prob_correct, "tier": a.tier, "spin_sense": a.spin_sense})
# a >= b >= c > 0 needs c1 >= R and c0 > R, with R = hypot(c3, c4)
o["unphysical_axes"] = ((v.c1 < v.R) | (v.c0 <= v.R)).astype(int); o["amplitude_mag"] = np.where(v.model_amp_f2 < .98, 1.0857 * np.arctanh(np.clip(v.model_amp_f2, 0, .98).astype(float)), np.nan)
o["n_transits"], o["span_d"] = a.n_transits, v.span_d.round(1); o["rchi2"] = v.rchi2; o["second_period_h"], o["chi2_ratio_second"] = v.second_period_h, v.chi2_ratio_second; o["H"] = pd.Series(H).reindex(a.index)
o["fourier_period_h"], o["esa_period_h"], o["esa_flags"], o["esa_residual_mag"] = a.v3_period_h, a.esa_dr4_period_h, s.phot_inversion_flags, s.phot_inv_sol_residuals; o["durech2026_period_h"], o["lcdb_period_h"], o["published_before_dr4"] = a.durech2026_period_h, a.lcdb_period_h, a.published_before_dr4
for c, d in dict(period_err_h=8, amplitude_mag=3, rchi2=3, second_period_h=6, chi2_ratio_second=4).items(): o[c] = o[c].astype(float).round(d)
o.to_csv(out + "/gaia_dr4_periods.csv"); A = o[o.tier == "A"]; x = pd.read_csv("v4_extra/esa_objective_eq.csv").set_index("number"); x = x[x.role == "conflict"]
C = A.loc[x.index.sort_values()].join(x[["rho_ours", "rho_esa"]]); C["esa_objective_prefers_ours"] = (C.rho_ours < .98 * C.rho_esa).astype(int); C.to_csv(out + "/conflicts_with_esa.csv"); N = pd.read_csv("v4_new_no_esa.csv").number; A.loc[N].to_csv(out + "/candidates_new.csv")
print(len(o), len(C), C.esa_objective_prefers_ours.sum(), len(N)); print(A[["period_err_h", "amplitude_mag", "unphysical_axes", "H"]].describe().round(5).to_string()); print("missing err in tiers", o.period_err_h[o.tier.notna()].isna().sum()); r = (A.period_err_h / A.period_h); print("median relative error", r.median())
