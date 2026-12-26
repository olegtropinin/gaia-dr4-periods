"""Moving-target TESS cutouts read directly from the public FFI cubes on AWS S3 (no MAST cutout queue).

A TESS cube (s3://stpubdata/tess/public/mast/tess-sSSSS-C-D-cube.fits) stores the flux as a big-endian
float32 array of shape (rows, cols, frames, 2), so one pixel's time series is contiguous. For an asteroid
whose track is known (JPL Horizons, observer TESS = 500@-95), we read for every pixel the stretch of
frames during which the pixel lies inside the 11 x 11 window centred on the asteroid, and assemble the
same per-frame window that the MAST moving-target service returns. Output matches phot.photometry().
"""
import os, time
import numpy as np
import s3fs
from astropy.io import fits
from astropy.time import Time
from astroquery.jplhorizons import Horizons
from astrocut.cube_cutout import CubeCutout

FS = s3fs.S3FileSystem(anon=True, config_kwargs={"max_pool_connections": 128})
HALF = 5                     # window is 2*HALF+1 pixels
CACHE = os.path.join(os.path.dirname(__file__), "..", "results", "cubemeta")


def cube_path(sector, cam, ccd):
    return f"stpubdata/tess/public/mast/tess-s{sector:04d}-{cam}-{ccd}-cube.fits"


def cube_meta(sector, cam, ccd):
    """Dimensions, data offset, frame times/quality and WCS of a cube (cached locally)."""
    os.makedirs(CACHE, exist_ok=True)
    cpath = os.path.join(CACHE, f"{sector}-{cam}-{ccd}.npz")
    if os.path.exists(cpath):
        d = np.load(cpath, allow_pickle=False)
        hdr = fits.Header.fromstring(str(d["wcs_hdr"]))
        from astropy.wcs import WCS
        return dict(ny=int(d["ny"]), nx=int(d["nx"]), nt=int(d["nt"]), datloc=int(d["datloc"]),
                    t=d["t"], q=d["q"], wcs=WCS(hdr))
    p = cube_path(sector, cam, ccd)
    with FS.open(p, "rb", block_size=2 ** 16) as f:
        h = fits.open(f, lazy_load_hdus=True)
        h1 = h[1].header
        i1 = h[1].fileinfo()
        h[2].header
        i2 = h[2].fileinfo()
    nt, nx, ny = h1["NAXIS2"], h1["NAXIS3"], h1["NAXIS4"]
    raw = FS.cat_file(p, start=i2["hdrLoc"], end=i2["datLoc"] + i2["datSpan"])
    tab = fits.BinTableHDU.fromstring(raw)
    td = tab.data
    t = 0.5 * (np.array(td["TSTART"], float) + np.array(td["TSTOP"], float))
    qcol = "DQUALITY" if "DQUALITY" in td.columns.names else None
    q = np.array(td[qcol], int) if qcol else np.zeros(len(t), int)
    wcs, whdr = CubeCutout.parse_table_wcs(td, "CTYPE2", "DEC--TAN-SIP", True)
    np.savez(cpath, ny=ny, nx=nx, nt=nt, datloc=i1["datLoc"], t=t, q=q, wcs_hdr=whdr.tostring())
    return dict(ny=ny, nx=nx, nt=nt, datloc=i1["datLoc"], t=t, q=q, wcs=wcs)


def track(number, btjd):
    """Asteroid RA/Dec (deg) seen from TESS at the given BTJD (TDB) times, via one Horizons query."""
    t0 = Time(np.nanmin(btjd) + 2457000 - 0.1, format="jd", scale="tdb").utc
    t1 = Time(np.nanmax(btjd) + 2457000 + 0.1, format="jd", scale="tdb").utc
    for attempt in range(4):
        try:
            eph = Horizons(id=str(number), id_type="smallbody", location="500@-95",
                           epochs={"start": t0.iso[:16], "stop": t1.iso[:16], "step": "30m"}).ephemerides(
                quantities="1", extra_precision=True)
            break
        except Exception:
            time.sleep(20 * (attempt + 1))
    else:
        raise RuntimeError("horizons failed")
    tj = Time(np.array(eph["datetime_jd"], float), format="jd", scale="utc").tdb.jd - 2457000
    ra = np.unwrap(np.radians(np.array(eph["RA"], float)))
    dec = np.array(eph["DEC"], float)
    return np.degrees(np.interp(btjd, tj, ra)) % 360, np.interp(btjd, tj, dec)


def moving_cutout(number, sector, cam, ccd):
    m = cube_meta(sector, cam, ccd)
    t, q, nt, nx, ny = m["t"], m["q"], m["nt"], m["nx"], m["ny"]
    ok_t = np.isfinite(t)
    ra, dec = np.full(nt, np.nan), np.full(nt, np.nan)
    ra[ok_t], dec[ok_t] = track(number, t[ok_t])
    x, y = m["wcs"].all_world2pix(ra, dec, 0)
    # science columns 44..2091, rows 0..2047 on a TESS CCD; keep frames with the full window on silicon
    inside = ok_t & (x >= 44 + HALF) & (x <= 2091 - HALF) & (y >= HALF) & (y <= 2047 - HALF)
    fr = np.nonzero(inside)[0]
    if len(fr) < 50:
        return None
    cx, cy = np.rint(x[fr]).astype(int), np.rint(y[fr]).astype(int)
    # per pixel: first and last frame index (into fr) at which it is inside the window
    lo, hi = {}, {}
    for k in range(len(fr)):
        for r in range(cy[k] - HALF, cy[k] + HALF + 1):
            for c in range(cx[k] - HALF, cx[k] + HALF + 1):
                key = (r, c)
                if key not in lo:
                    lo[key] = k
                hi[key] = k
    keys = list(lo)
    starts, ends = [], []
    for (r, c) in keys:
        a, b = fr[lo[(r, c)]], fr[hi[(r, c)]]
        off = m["datloc"] + ((r * nx + c) * nt + a) * 8
        starts.append(off)
        ends.append(off + (b - a + 1) * 8)
    p = cube_path(sector, cam, ccd)
    blobs = []
    B = 4000
    for i in range(0, len(keys), B):
        for attempt in range(4):
            try:
                blobs += FS.cat_ranges([p] * len(starts[i:i + B]), starts[i:i + B], ends[i:i + B], batch_size=256)
                break
            except Exception:
                time.sleep(10 * (attempt + 1))
        else:
            raise RuntimeError("s3 read failed")
    series = {}
    for key, blob in zip(keys, blobs):
        arr = np.frombuffer(blob, dtype=">f4").reshape(-1, 2)[:, 0]
        series[key] = (fr[lo[key]], arr)
    F = np.full((len(fr), 2 * HALF + 1, 2 * HALF + 1), np.nan, float)
    for k in range(len(fr)):
        for i, r in enumerate(range(cy[k] - HALF, cy[k] + HALF + 1)):
            for j, c in enumerate(range(cx[k] - HALF, cx[k] + HALF + 1)):
                a, arr = series[(r, c)]
                F[k, i, j] = arr[fr[k] - a]
    return dict(t=t[fr], F=F, q=q[fr], tx=x[fr] - (cx - HALF), ty=y[fr] - (cy - HALF), ox=cx - HALF, oy=cy - HALF,
                nbytes=int(sum(e - s for s, e in zip(starts, ends))), nreq=len(keys))
