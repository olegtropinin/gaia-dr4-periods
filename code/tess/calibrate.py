"""Choose the doubling ratio R and the detection threshold D_ALT on the control set only (PROTOCOL.md).

Doubling: P = 2 * P1 when dchi_half < R * dchi. R is the value that maximises agreement with LCDB over the
controls with dchi_alt >= 10 (clear detections); ties go to the middle of the best interval.
Detection: sort controls by dchi_alt descending; D_ALT is the dchi_alt of the last control at which the
cumulative agreement with LCDB is still >= 90 % (counted from the 10th control on).
V_MAX: faintest 0.5-mag bin of predicted V in which >= 30 % of controls are detected.
Writes results/thresholds.json.
"""
import csv, json, sys
import numpy as np

ev = [r for r in csv.DictReader(open(sys.argv[1])) if r["role"] == "control"]
jobs = {int(r["number"]): float(r["V_med"]) for r in csv.DictReader(open(sys.argv[2]))}
out = sys.argv[3]


def rel(p, ref):
    for name, k in (("match", 1.0), ("double", 2.0), ("half", 0.5)):
        if abs(p / (k * ref) - 1) <= 0.03:
            return name
    return "differ"


ok = [r for r in ev if r["status"] == "ok"]
for r in ok:
    for k in ("p_tess", "dchi", "dchi_alt", "dchi_half", "p_ref"):
        r[k] = float(r[k])

clear = [r for r in ok if r["dchi_alt"] >= 10]
Rs = np.round(np.arange(0.02, 0.96, 0.02), 2)
score = []
for R in Rs:
    a = sum(rel(2 * r["p_tess"] if r["dchi_half"] < R * r["dchi"] else r["p_tess"], r["p_ref"]) == "match" for r in clear)
    score.append(a)
score = np.array(score)
best = np.nonzero(score == score.max())[0]
R = float(Rs[best[len(best) // 2]])

for r in ok:
    r["p_final"] = 2 * r["p_tess"] if r["dchi_half"] < R * r["dchi"] else r["p_tess"]
    r["agree"] = rel(r["p_final"], r["p_ref"]) == "match"
srt = sorted(ok, key=lambda r: -r["dchi_alt"])
cum = np.cumsum([r["agree"] for r in srt]) / np.arange(1, len(srt) + 1)
idx = [i for i in range(9, len(srt)) if cum[i] >= 0.90]
D_ALT = srt[idx[-1]]["dchi_alt"] if idx else float("inf")

det = [r for r in ok if r["dchi_alt"] >= D_ALT]
bins = {}
for r in ev:
    v = jobs.get(int(r["number"]))
    b = np.floor(v * 2) / 2
    d = r["status"] == "ok" and r["dchi_alt"] >= D_ALT
    bins.setdefault(b, [0, 0])
    bins[b][0] += d
    bins[b][1] += 1
vmax = max([b + 0.5 for b, (d, n) in bins.items() if n >= 3 and d / n >= 0.30], default=None)

agree_n = sum(r["agree"] for r in det)
res = dict(R=R, R_scores={str(k): int(v) for k, v in zip(Rs, score)}, D_ALT=D_ALT, V_MAX=vmax,
           n_controls=len(ev), n_ok=len(ok), n_detected=len(det), n_agree=agree_n,
           agreement=agree_n / len(det) if det else None,
           by_V={str(b): dict(detected=d, n=n) for b, (d, n) in sorted(bins.items())},
           disagreements=[dict(number=int(r["number"]), p_final=round(r["p_final"], 4), p_ref=r["p_ref"],
                               rel=rel(r["p_final"], r["p_ref"]), dchi_alt=r["dchi_alt"]) for r in det if not r["agree"]])
json.dump(res, open(out, "w"), indent=1)
print(json.dumps({k: v for k, v in res.items() if k not in ("R_scores",)}, indent=1))
