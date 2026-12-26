"""Apply the frozen thresholds to the candidate lightcurves and compare TESS with the Gaia DR3 period.

Usage: analyze_candidates.py eval_candidates.csv jobs_cand1.csv frozen/thresholds.json out_prefix
Writes <out_prefix>.csv (one row per candidate with a TESS detection) and <out_prefix>.json (summary).
"""
import csv, json, math, sys
from collections import Counter

ev_path, jobs_path, th_path, prefix = sys.argv[1:5]
th = json.load(open(th_path))
R, D_ALT, V_MAX = th["R"], th["D_ALT"], th["V_MAX"]
sample = {int(r["number"]): r for r in csv.DictReader(open("data/sample.csv"))}
cat = {int(r["number"]): r for r in csv.DictReader(open("/Users/oleg/work/gaia-dr3-rotation-catalog/data/gaia_dr3_rotation_periods.csv"))}
vmed = {int(r["number"]): float(r["V_med"]) for r in csv.DictReader(open(jobs_path))}


def rel(p, ref):
    for name, k in (("match", 1.0), ("double", 2.0), ("half", 0.5), ("3/2", 1.5), ("2/3", 2 / 3)):
        if abs(p / (k * ref) - 1) <= 0.03:
            return name
    return "differ"


def wilson(k, n, z=1.96):
    if n == 0:
        return (None, None)
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (round(c - h, 3), round(c + h, 3))


rows, attempted = [], Counter()
for r in csv.DictReader(open(ev_path)):
    n = int(r["number"])
    s = sample[n]
    if s["role"] not in ("candidate", "pilot") or vmed.get(n, 99) > V_MAX:
        continue
    attempted[s["role"]] += 1
    if r["status"] != "ok" or float(r["dchi_alt"]) < D_ALT:
        continue
    p1 = float(r["p_tess"])
    p = 2 * p1 if float(r["dchi_half"]) < R * float(r["dchi"]) else p1
    pg = float(s["p_gaia"])
    row = dict(number=n, role=s["role"], file=r["file"], V_med=vmed[n], p_tess=round(p, 5), p_gaia=pg,
               relation=rel(p, pg), dchi_alt=float(r["dchi_alt"]), amp_gaia=s["amp_gaia"])
    sp = cat.get(n, {}).get("second_period_h")
    row["gaia_second_h"] = sp
    row["matches_gaia_second"] = bool(sp) and rel(p, float(sp)) == "match"
    rows.append(row)

summary = {}
for role in ("candidate", "pilot"):
    rr = [r for r in rows if r["role"] == role]
    k = sum(r["relation"] == "match" for r in rr)
    summary[role] = dict(attempted_V_le_max=attempted[role], detected=len(rr), agree=k,
                         agreement=round(k / len(rr), 3) if rr else None, wilson95=wilson(k, len(rr)),
                         relations=dict(Counter(r["relation"] for r in rr)))
    bands = {}
    for lo, hi in ((2, 10), (10, 30), (30, 100)):
        b = [r for r in rr if lo <= r["p_gaia"] < hi]
        kb = sum(r["relation"] == "match" for r in b)
        bands[f"{lo}-{hi} h"] = dict(n=len(b), agree=kb, wilson95=wilson(kb, len(b)))
    summary[role]["by_gaia_period"] = bands
summary["control_baseline"] = dict(tess_vs_gaia="79/85 = 92.9 %", tess_vs_lcdb="77/85 = 90.6 %")
summary["thresholds"] = dict(R=R, D_ALT=D_ALT, V_MAX=V_MAX)
with open(prefix + ".csv", "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0]))
    w.writeheader(); w.writerows(sorted(rows, key=lambda r: (r["role"], r["relation"] != "match", r["number"])))
json.dump(summary, open(prefix + ".json", "w"), indent=1)
print(json.dumps(summary, indent=1))
