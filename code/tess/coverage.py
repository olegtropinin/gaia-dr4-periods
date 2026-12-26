"""Offline TESS coverage and brightness prediction for every target.

Asteroid positions: two-body propagation of JPL osculating elements (geom.py of the DR3 pipeline).
Observer: Earth (TESS is within 0.003 au of it). Camera/CCD/pixel: tess-point with the published
sector pointings. V magnitude: H-G system with G = 0.15. One row per object, sector, camera and CCD,
with the time on silicon and the median predicted V. Two-body positions drift by a few arcmin over the
TESS years, which matters only for objects grazing a CCD edge.
"""
import csv, math, sys
import numpy as np
from astropy.time import Time
from astropy.coordinates import get_body_barycentric
import astropy.units as u
import tess_stars2px as ts

sys.path.insert(0, "/Users/oleg/work/asteroid-research-workdir/dr3")
from geom import load_elements, kepler_positions, EC2EQ  # noqa: E402

sample, out = sys.argv[1], sys.argv[2]
targets = [r for r in csv.DictReader(open(sample))]
el = load_elements()
H = {int(r["number"]): float(r["H"]) for r in targets if r["H"]}

pt = ts.TESS_Spacecraft_Pointing_Data()
now = Time.now().jd
STEP = 0.25   # days


def hg_phase(alpha):
    a = np.radians(alpha)
    phi1 = np.exp(-3.33 * np.tan(a / 2) ** 0.63)
    phi2 = np.exp(-1.87 * np.tan(a / 2) ** 1.22)
    return -2.5 * np.log10(0.85 * phi1 + 0.15 * phi2)


def sector_rows(args):
    sec, mid, cam_ra, cam_dec = args
    rows = []
    jd = np.arange(mid - 13.5, mid + 13.5, STEP)
    tt = Time(jd, format="jd", scale="tdb")
    earth = get_body_barycentric("earth", tt).xyz.to(u.au).value.T
    sun = get_body_barycentric("sun", tt).xyz.to(u.au).value.T
    e_hel = earth - sun                                      # heliocentric Earth, equatorial (ICRS)
    ids, ras, decs, meta = [], [], [], []
    for r in targets:
        n = int(r["number"])
        if n not in el or n not in H:
            continue
        ast = kepler_positions(el[n], jd)                    # heliocentric equatorial
        rho = ast - e_hel
        dist = np.linalg.norm(rho, axis=1)
        rh = np.linalg.norm(ast, axis=1)
        cosa = np.sum(ast * rho, axis=1) / (rh * dist)
        alpha = np.degrees(np.arccos(np.clip(cosa, -1, 1)))
        V = H[n] + 5 * np.log10(rh * dist) + hg_phase(alpha)
        ra = np.degrees(np.arctan2(rho[:, 1], rho[:, 0])) % 360
        dec = np.degrees(np.arcsin(rho[:, 2] / dist))
        near = np.zeros(len(jd), bool)
        for cra, cdec in zip(cam_ra, cam_dec):
            cs = (np.sin(np.radians(dec)) * np.sin(np.radians(cdec)) +
                  np.cos(np.radians(dec)) * np.cos(np.radians(cdec)) * np.cos(np.radians(ra - cra)))
            near |= cs > np.cos(np.radians(17.0))
        for k in np.nonzero(near)[0]:
            ids.append(n * 1000 + k)
            ras.append(ra[k]); decs.append(dec[k]); meta.append((n, k, V[k], alpha[k]))
    if not ids:
        return rows
    res = ts.tess_stars2px_function_entry(np.array(ids), np.array(ras), np.array(decs), trySector=int(sec), scInfo=None)
    outID, outEclipLong, outEclipLat, outSec, outCam, outCcd, outColPix, outRowPix, scinfo = res
    hit = {}
    vmap = {i: m for i, m in zip(ids, meta)}
    for i, s, c, d in zip(outID, outSec, outCam, outCcd):
        if s < 0:
            continue
        n, k, V, a = vmap[int(i)]
        hit.setdefault((n, int(c), int(d)), []).append((k, V, a))
    for (n, c, d), lst in hit.items():
        ks = np.array([x[0] for x in lst]); Vs = np.array([x[1] for x in lst]); As = np.array([x[2] for x in lst])
        rows.append(dict(number=n, sector=int(sec), camera=c, ccd=d, days_on=round(len(ks) * STEP, 2),
                         V_med=round(float(np.median(Vs)), 2), V_min=round(float(Vs.min()), 2),
                         alpha_med=round(float(np.median(As)), 1), mid_jd=round(float(mid), 2)))
    return rows



if __name__ == "__main__":
    from multiprocessing import Pool
    tasks = [(int(sec), float(mid), pt.camRa[:, i], pt.camDec[:, i]) for i, (sec, mid) in enumerate(zip(pt.sectors, pt.midtimes))
             if mid < now - 20 and sec < 200]
    rows = []
    with Pool(8) as pool:
        for r in pool.imap_unordered(sector_rows, tasks):
            rows.extend(r)
            print(len(rows), flush=True)
    rows.sort(key=lambda r: (r["number"], r["sector"]))
    with open(out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader(); w.writerows(rows)
    print("rows", len(rows))
