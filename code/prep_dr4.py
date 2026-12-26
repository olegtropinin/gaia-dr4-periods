"""Gaia DR4 sso_observation parquet -> data/transits.npz in the DR3 layout (one entry per transit).

DR4 differs from DR3: no number_mp (joined from SsoSource), g_mag already averaged per transit, one row per CCD.
Reads files in parallel; pass file names to process a subset (test), with TRANSITS_OUT for the output.
"""
import glob, os, sys, time
from multiprocessing import Pool
import numpy as np, pyarrow.parquet as pq

GAIA_EPOCH0 = 2455197.5
C = ["source_id", "transit_id", "epoch", "g_mag", "g_flux", "g_flux_error", "x_gaia", "y_gaia", "z_gaia", "phase_angle", "g_mag_reduced"]


def numbers():
    s, n = [], []
    for f in sorted(glob.glob("data/src/*.parquet")):
        t = pq.read_table(f, columns=["source_id", "number_mp", "type"])
        s.append(t["source_id"].to_numpy()); n.append(t["number_mp"].to_numpy())
    s, n = np.concatenate(s), np.concatenate(n)
    keep = n > 0; s, n = s[keep], n[keep]
    s, n = np.unique(np.column_stack([s, n]), axis=0).T      # (433) Eros is listed twice with the same id
    assert len(np.unique(s)) == len(s), "duplicate source_id"
    assert len(np.unique(n)) == len(n), "duplicate number_mp"
    return s, n


def one(path):
    d = pq.read_table(path, columns=C).to_pandas().astype({"g_mag": float})
    rows = len(d)
    d = d[(d.g_flux > 0) & d[C].notna().all(axis=1)]
    g = d.groupby(["source_id", "transit_id"], sort=True)
    a = g[["epoch", "g_mag", "x_gaia", "y_gaia", "z_gaia", "phase_angle", "g_mag_reduced"]].mean()
    a["rel"] = (d.g_flux_error / d.g_flux).groupby([d.source_id, d.transit_id], sort=True).max()
    return rows, a.reset_index()


if __name__ == "__main__":
    import pandas as pd
    t0 = time.time(); files = sys.argv[1:] or sorted(glob.glob("data/obs/*.parquet"))
    sid, snum = numbers()
    with Pool(6) as p: parts = p.map(one, files, chunksize=1)
    d = pd.concat([x[1] for x in parts], ignore_index=True)
    assert not d.duplicated(["source_id", "transit_id"]).any(), "transit split between files"
    i = np.searchsorted(sid, d.source_id.to_numpy()); i[i == len(sid)] = 0
    ok = sid[i] == d.source_id.to_numpy()
    d["num"] = np.where(ok, snum[i], 0)
    print(f"{sum(x[0] for x in parts)} rows, {len(d)} transits with G; {(~ok).sum()} of unnumbered objects dropped")
    d = d[ok].sort_values(["num", "epoch"])
    nums, start, count = np.unique(d.num.to_numpy(), return_index=True, return_counts=True)
    np.savez(os.environ.get("TRANSITS_OUT", "data/transits.npz"), num=d.num.to_numpy(np.int32), epoch=d.epoch.to_numpy() + GAIA_EPOCH0,
             mag=d.g_mag.to_numpy(np.float32), rel_err=d.rel.to_numpy(np.float32), gx=d.x_gaia.to_numpy(), gy=d.y_gaia.to_numpy(),
             gz=d.z_gaia.to_numpy(), esa_alpha=np.degrees(d.phase_angle.to_numpy()), esa_mred=d.g_mag_reduced.to_numpy(), nums=nums, start=start, count=count)
    print(f"{len(d)} transits, {len(nums)} asteroids, median {int(np.median(count))}, >=25: {(count>=25).sum()}, >=40: {(count>=40).sum()}, {time.time()-t0:.0f}s")
