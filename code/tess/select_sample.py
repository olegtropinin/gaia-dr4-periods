"""Build the target list: the 790 candidate new periods, the 34 RNAAS pilot candidates, and an
H-matched control set of tier-A asteroids whose LCDB period has U >= 3- (truth for calibration)."""
import csv, gzip, random, sys
from collections import Counter

CAT = "/Users/oleg/work/gaia-dr3-rotation-catalog/data"
WD = "/Users/oleg/work/asteroid-research-workdir/dr3/data"
OUT = sys.argv[1]


def read_elements_H():
    H = {}
    with gzip.open(f"{WD}/ELEMENTS.NUMBR.gz", "rt") as f:
        for line in f:
            if not line[:6].strip().isdigit():
                continue
            parts = line[25:].split()
            try:
                H[int(line[:6])] = float(parts[7])
            except (ValueError, IndexError):
                pass
    return H


def read_lcdb():
    rows, started = {}, False
    with open(f"{WD}/lc_summary.csv", newline="", encoding="latin-1") as f:
        for r in csv.reader(f):
            if r and r[0] == "# Data":
                started = True
                continue
            if not started or not r or not r[0].strip().isdigit():
                continue
            # Number, ..., PFlag(18), Period(19), ..., U(24)
            rows[int(r[0])] = dict(pflag=r[18], period=float(r[19]), U=r[24])
    return rows


H = read_elements_H()
lcdb = read_lcdb()
cat = {int(r["number"]): r for r in csv.DictReader(open(f"{CAT}/gaia_dr3_rotation_periods.csv"))}
cand = [r for r in csv.DictReader(open(f"{CAT}/novel_tierA_v2.csv"))]
pilot = [r for r in csv.DictReader(open("/Users/oleg/work/gaia-asteroid-periods/data/candidates.csv"))]

out = []
for r in cand:
    n = int(r["number"])
    out.append(dict(number=n, role="candidate", H=H.get(n), p_gaia=r["period_h"], amp_gaia=r["amplitude_mag"],
                    p_ref="", ref_U=""))
seen = {o["number"] for o in out}
for r in pilot:
    n = int(r["number"])
    if n in seen:
        continue
    out.append(dict(number=n, role="pilot", H=H.get(n), p_gaia=r["period_h"], amp_gaia=r.get("amplitude_mag", ""),
                    p_ref="", ref_U=""))
    seen.add(n)

# Control: tier A, period known in LCDB with U 3- or 3, no PFlag, 2-100 h.
pool = []
for n, r in cat.items():
    L = lcdb.get(n)
    if r["tier"] != "A" or r["novel"] == "1" or not L or L["U"] not in ("3", "3-") or L["pflag"] not in ("", "-"):
        continue
    if not (2 <= L["period"] <= 100) or H.get(n) is None:
        continue
    pool.append((n, r, L))

# Match the candidates' H distribution in 0.5-mag bins, up to 300 controls.
def hbin(h):
    return round(h * 2) / 2

want = Counter(hbin(o["H"]) for o in out if o["H"] is not None)
total = sum(want.values())
rng = random.Random(20261028)
rng.shuffle(pool)
by_bin = {}
for n, r, L in pool:
    by_bin.setdefault(hbin(H[n]), []).append((n, r, L))
n_ctrl = 300
for b, k in sorted(want.items()):
    take = round(n_ctrl * k / total)
    for n, r, L in by_bin.get(b, [])[:take]:
        out.append(dict(number=n, role="control", H=H[n], p_gaia=r["period_h"], amp_gaia=r["amplitude_mag"],
                        p_ref=L["period"], ref_U=L["U"]))

with open(OUT, "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(out[0]))
    w.writeheader()
    w.writerows(out)
print(Counter(o["role"] for o in out))
for role in ("candidate", "pilot", "control"):
    hs = sorted(o["H"] for o in out if o["role"] == role and o["H"] is not None)
    if hs:
        print(role, "H median", hs[len(hs) // 2], "range", hs[0], hs[-1])
