"""Final v4 selection: train on TUNE, threshold from nulls, TEST once. Writes catalog_v4.csv, v4_report.json, two candidate lists."""
import numpy as np, os
from feats import *
from sklearn.ensemble import HistGradientBoostingClassifier as H
from sklearn.model_selection import cross_val_predict, StratifiedKFold
from compare_lit import load
os.environ.setdefault("OMP_NUM_THREADS", "4")
mk = lambda: H(max_iter=200, learning_rate=.05, max_leaf_nodes=12, l2_regularization=1, random_state=0)
def wil(k, n, z=1.96):
    if not n: return [int(k), 0]
    p = k/n; d = 1+z*z/n; m = (p+z*z/2/n)/d; w = z*np.sqrt(p*(1-p)/n+z*z/4/n/n)/d; return [int(k), int(n), round(p, 4), round(m-w, 4), round(m+w, 4)]
V4, V3, E0, lc = rd("v4_real"), rd("results"), esa(), c.load_lcdb(); E = {n: abs(p) for n, p in E0.items()}
X = lambda ns, a, b: np.array([feat(a[n], b.get(n), 0)[0] for n in ns]); P = {n: V4[n]["p_best"] for n in V4}; eq = lambda a, b, t=.03: abs(a / b - 1) < t
tune = [n for n in V4 if n in lc and not c.is_test(n)]; y = np.array([eq(P[n], lc[n]) for n in tune]); XT = X(tune, V4, V3); M = mk().fit(XT, y)
allN = sorted(V4); pr = dict(zip(allN, M.predict_proba(X(allN, V4, V3))[:, 1])); pr.update(zip(tune, cross_val_predict(mk(), XT, y, cv=StratifiedKFold(5, shuffle=True, random_state=0), method="predict_proba")[:, 1]))
six = {int(l.split("\t")[0]) for l in open("data/durech2023.tsv")}
for f, a, b in (("cellino2024.csv", "Name", "Prot"), ("maclennan2026.csv", "Number", "Prot"), ("mcneill2023_tess.csv", "Object", "Prot"), ("vavilov2025_tess.csv", "MPC", "Per"), ("erasmus2020_atlas.csv", "Planet", "Prot")): six |= set(load("data/lit/" + f, a, b))
unk = [n for n in allN if n not in lc]; nulls = {}
for m in ("white", "block"):
    r = rd("v4_" + m); ns = sorted(r); q = M.predict_proba(np.array([feat(r[n], r[n].get("v3"), 0)[0] for n in ns]))[:, 1]; nulls[m] = (ns, q, np.array([r[n]["p_best"] < 100 for n in ns]))
o = {"n_v4": len(V4), "n_null": {m: len(v[0]) for m, v in nulls.items()}}; thr, curve = None, []
for t in np.round(np.arange(.5, .996, .05), 2):
    rate = max(float((s & (q >= t)).mean()) for _, q, s in nulls.values()); nov = sum(P[n] < 100 and pr[n] >= t and n not in six for n in unk); curve.append([float(t), rate, rate * len(unk), nov])
    if thr is None and nov and rate * len(unk) <= .05 * nov: thr = float(t)
sc = np.array([pr[n] for n in tune]); ss = np.array([P[n] < 100 for n in tune]); od = np.argsort(-np.where(ss, sc, -1)); cum = np.cumsum(y[od]) / np.arange(1, len(od) + 1); t90 = float(np.ceil(1000 * sc[od][np.where((cum >= .9) & ss[od])[0].max()]) / 1000)
nullthr, thr = thr, max(thr, t90); o["null_threshold"], o["tune90_threshold"] = nullthr, t90; B = {n for n in allN if nullthr <= pr[n] < thr and P[n] < 100}; o["tierB"] = len(B)
o["noise_all_tierA"] = max(float((s & (q >= thr)).mean()) for _, q, s in nulls.values()) * len(unk); o["threshold"], o["curve"] = thr, curve; A = {n for n in allN if pr[n] >= thr and P[n] < 100}; T = {n for n in V4 if n in lc and c.is_test(n)}
C3 = {int(r["number"]): r for r in csv.DictReader(open("catalog.csv"))}; A3 = {n for n, r in C3.items() if r["tier"] == "A"}; P3 = {n: float(r["period_h"]) for n, r in C3.items()}
L = open("data/lc_summary.csv", encoding="latin-1").read().splitlines(); h = next(i for i, l in enumerate(L) if l.lower().startswith("number,")); U, lcany = {}, set()
for r in csv.DictReader(L[h+1:], fieldnames=L[h].split(",")):
    if (r["Number"] or "").isdigit(): U[int(r["Number"])] = (r["U"] or "").strip(); (r["Period"] or "").strip() and lcany.add(int(r["Number"]))
U3 = {n for n, u in U.items() if u in ("3", "3-")}; acc = lambda S, Q, R=lc: wil(sum(eq(Q[n], R[n]) for n in S), len(S))
DH, DB = {}, {}
for f in ("spin_results", "spin_results_partial"):
    for l in open("data/lit26/" + f).readlines()[1:]:
        if l[:6].strip(): cur = int(l[:6]); DH[cur] = float(l[6:20]); DB[cur] = []
        v = l[20:].split()[1]; v != "NaN" and DB[cur].append(float(v))
o["tierA"] = len(A); o["tierA_v3"] = len(A3); o["TEST"] = {"A_v4": acc(T & A, P), "A_v3": acc(T & A3, P3), "A_v4_U3": acc(T & A & U3, P), "B_v4": acc(T & B, P), "all_v4": acc(T, P), "all_v3": acc(T & set(P3), P3), "A_v4_not_in_A_v3": acc((T & A) - A3, P), "A_v4_bands": {f"{a}-{b}": acc({n for n in T & A if a <= P[n] < b}, P) for a, b in ((2, 10), (10, 30), (30, 100))}, "no_esa": acc((T & A) - set(E), P)}
co = T & set(E); o["TEST_common_with_ESA"] = {"n": len(co), "all_v4": acc(co, P), "all_esa": acc(co, E), "all_v4_U3": acc(co & U3, P), "all_esa_U3": acc(co & U3, E)}
o["DH26"] = {"A_v4": acc(A & set(DH), P, DH), "A_v4_not_in_A_v3": acc((A - A3) & set(DH), P, DH), "all_v4": acc(set(V4) & set(DH), P, DH), "esa_common": [acc(set(E) & set(V4) & set(DH), P, DH), acc(set(E) & set(V4) & set(DH), E, DH)]}
W = {n for n in T & A if not eq(P[n], lc[n]) and n in DH}; o["A_vs_LCDB_conflicts_TEST"] = {"n_in_DH26": len(W), "with_us": sum(eq(P[n], DH[n]) for n in W), "with_LCDB": sum(eq(lc[n], DH[n]) for n in W)}
D = {n for n in A if n in E and not eq(P[n], E[n])}; o["ESA_disagree"] = {"n": len(D), "DH26_ours": acc(D & set(DH), P, DH), "DH26_esa": acc(D & set(DH), E, DH), "TEST_ours": acc(D & T, P), "TEST_esa": acc(D & T, E), "ratio_double": sum(eq(E[n], 2 * P[n]) for n in D)}
se = lambda n: V4[n]["beta"] > 0; k = [n for n in A if n in DH and eq(P[n], DH[n]) and DB[n] and min(map(abs, DB[n])) >= 20 and len({b > 0 for b in DB[n]}) == 1]; o["sense_vs_DH26"] = wil(sum((DB[n][0] > 0) == se(n) for n in k), len(k))
import pandas as pd
known = set(DH) | six | lcany; rot = pd.read_pickle("../ssodnet/ext/astcat/rot.pkl"); rot = rot[rot.rotation_period_h.notna() & rot.designation.astype(str).str.fullmatch(r"\d+")]; known |= set(rot.designation.astype(int))
known |= {int(l.split(",")[1]) for l in open("../ssodnet/ext/durech2022/ds1.csv") if len(l.split(",")) > 2 and l.split(",")[1].isdigit()} | {int(r["number"]) for r in csv.DictReader(open("data/damit_asteroids.csv", encoding="utf-8-sig")) if r["number"].isdigit()} | {int(r["number"]) for r in csv.DictReader(open("../dr3/catalog.csv")) if r["tier"] == "A"}
new = A - known; o["new_vs_literature"] = {"absent_before_DR4": len(new), "ESA_agrees": sum(n in E and eq(P[n], E[n]) for n in new), "ESA_differs": len(new & D), "no_ESA": len(new - set(E))}
gn = {n for n in unk if n not in E}; o["noise_no_esa_group"] = {"n_solved": len(gn), "tierA": len(gn & A)} | {m: wil(sum((s & (q >= thr))[i] for i, n in enumerate(ns) if n not in E), sum(n not in E for n in ns)) for m, (ns, q, s) in nulls.items()}
json.dump(o, open("v4_report.json", "w"), indent=1, default=int); print(json.dumps(o, default=int))
def out(fn, S):
    w = csv.writer(open(fn, "w", newline="")); w.writerow(["number", "period_h", "prob_correct", "tier", "spin_sense", "pole_lat_deg", "n_transits", "v3_period_h", "esa_dr4_period_h", "durech2026_period_h", "lcdb_period_h", "published_before_dr4"])
    for n in sorted(S): w.writerow([n, f"{P[n]:.6f}", f"{pr[n]:.3f}", "A" if n in A else "B" if n in B else "", 1 if se(n) else -1, f"{V4[n]['beta']:.0f}", V4[n]["n"], P3.get(n, ""), f"{E0[n]:.6f}" if n in E0 else "", DH.get(n, ""), lc.get(n, ""), int(n in known)])
out("catalog_v4.csv", allN); out("v4_new_no_esa.csv", new - set(E)); out("v4_esa_disagree.csv", D)
