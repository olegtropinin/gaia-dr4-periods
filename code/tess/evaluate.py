"""Period-search every lightcurve in a directory and write one row per lightcurve.

Usage: evaluate.py lcdir sample.csv out.csv [roles]
Comparison columns are filled only for the roles given (default: control), so candidate periods can be
computed without being compared to Gaia until the thresholds are frozen.
"""
import csv, glob, os, sys
from concurrent.futures import ProcessPoolExecutor
import numpy as np

sys.path.insert(0, os.path.dirname(__file__))
import period  # noqa: E402

lcdir, sample_path, out = sys.argv[1], sys.argv[2], sys.argv[3]
roles = set(sys.argv[4].split(",")) if len(sys.argv) > 4 else {"control"}
sample = {int(r["number"]): r for r in csv.DictReader(open(sample_path))}


def relation(p, ref):
    for name, k in (("match", 1.0), ("double", 2.0), ("half", 0.5), ("3/2", 1.5), ("2/3", 2 / 3)):
        if abs(p / (k * ref) - 1) <= 0.03:
            return name
    return "differ"


def one(path):
    base = os.path.basename(path)[:-4]
    n = int(base.split("_")[0])
    s = sample.get(n)
    if s is None or s["role"] not in roles:
        return None
    d = np.load(path)
    t, f, e = d["t"], d["flux"], d["err"]
    row = dict(file=base, number=n, role=s["role"], n_frames=len(t))
    if len(t) < 200:
        row["status"] = "too_few"
        return row
    try:
        r = period.search(t, f, e)
    except Exception as ex:
        row["status"] = "fail " + repr(ex)[:80]
        return row
    row.update(status="ok", p_tess=round(r["period_h"], 5), dchi=round(r["dchi"], 1), dchi_alt=round(r["dchi_alt"], 1),
               dchi_half=round(r["dchi_half"], 1),
               amp_rel=round(r["amp_rel"], 3), level=round(r["level"], 2), red_chi=round(r["red_chi"], 2),
               n_bins=r["n_bins"], T_d=round(r["T_d"], 2))
    if s["role"] == "control":
        row["p_ref"] = s["p_ref"]
        row["rel_ref"] = relation(r["period_h"], float(s["p_ref"]))
        row["rel_ref_x2"] = relation(2 * r["period_h"], float(s["p_ref"]))
    return row


if __name__ == "__main__":
    paths = sorted(glob.glob(os.path.join(lcdir, "*.npz")))
    with ProcessPoolExecutor(8) as ex:
        rows = [r for r in ex.map(one, paths, chunksize=4) if r]
    keys = []
    for r in rows:
        keys += [k for k in r if k not in keys]
    with open(out, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=keys)
        w.writeheader(); w.writerows(rows)
    print(len(rows), "rows")
