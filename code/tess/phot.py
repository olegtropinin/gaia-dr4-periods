"""Aperture photometry of a moving asteroid in a TESScut moving-target cutout, with the static sky removed.

Each cutout frame is an 11x11 window centred on the asteroid. Using the CCD WCS stored in the APERTURE
extension, every cutout pixel is mapped back to its CCD pixel. For each CCD pixel the static sky (stars,
galaxies, fixed-pattern background) is the median of that pixel over the frames in which the asteroid
was more than SKY_MIN_DIST pixels away. Subtracting it leaves the asteroid plus a time-variable
background, which is removed per frame with the median of the residual outside BKG_MIN_DIST.
"""
import numpy as np
from astropy.io import fits
from astropy.wcs import WCS

SKY_MIN_DIST = 3.0    # px: frames used for a pixel's static sky have the asteroid at least this far away
SKY_MIN_N = 8         # a static-sky value needs at least this many frames
BKG_MIN_DIST = 3.5    # px: pixels used for the per-frame residual background
AP_RADIUS = 1.5       # px: aperture radius around the asteroid


def load(path):
    with fits.open(path) as f:
        d = f[1].data
        wcs = WCS(f[2].header)
        cols = {k: np.array(d[k]) for k in ("TIME", "FLUX", "QUALITY", "TGT_X", "TGT_Y", "TGT_RA", "TGT_DEC")}
    return cols, wcs


def corners(cols, wcs):
    """CCD pixel coordinates of the cutout origin for every frame, and the fractional mismatch."""
    cx, cy = wcs.all_world2pix(cols["TGT_RA"], cols["TGT_DEC"], 0)
    ox, oy = cx - cols["TGT_X"], cy - cols["TGT_Y"]
    return np.rint(ox).astype(int), np.rint(oy).astype(int), np.abs(ox - np.rint(ox)), np.abs(oy - np.rint(oy))


def lightcurve(path):
    """Lightcurve from a MAST moving-target cutout file."""
    cols, wcs = load(path)
    t, F, q = cols["TIME"], cols["FLUX"], cols["QUALITY"]
    good = np.isfinite(t) & (q == 0) & np.isfinite(cols["TGT_X"]) & np.all(np.isfinite(F), axis=(1, 2))
    ox, oy, fx, fy = corners({k: v[good] for k, v in cols.items()}, wcs)
    out = photometry(t[good], F[good].astype(float), cols["TGT_X"][good], cols["TGT_Y"][good], ox, oy)
    out["wcs_frac"] = float(np.median(np.hypot(fx, fy)))
    return out


def lightcurve_arrays(c):
    """Lightcurve from a cloudcut.moving_cutout() result."""
    good = (c["q"] == 0) & np.all(np.isfinite(c["F"]), axis=(1, 2))
    return photometry(c["t"][good], c["F"][good], c["tx"][good], c["ty"][good], c["ox"][good], c["oy"][good])


def photometry(t, F, tx, ty, ox, oy):
    nf, ny, nx = F.shape
    yy, xx = np.mgrid[0:ny, 0:nx]
    dist = np.hypot(xx[None] - tx[:, None, None], yy[None] - ty[:, None, None])   # (nf, ny, nx)
    gx = ox[:, None, None] + xx[None]
    gy = oy[:, None, None] + yy[None]
    key = (gy.astype(np.int64) << 20) | gx.astype(np.int64)

    # Static sky per CCD pixel from frames with the asteroid far away.
    k_flat, f_flat, far = key.ravel(), F.ravel(), dist.ravel() > SKY_MIN_DIST
    order = np.argsort(k_flat[far], kind="stable")
    ks, fs = k_flat[far][order], f_flat[far][order]
    uk, start, cnt = np.unique(ks, return_index=True, return_counts=True)
    med = np.array([np.median(fs[s:s + c]) for s, c in zip(start, cnt)])
    med[cnt < SKY_MIN_N] = np.nan
    idx = np.searchsorted(uk, k_flat)
    idx[idx >= len(uk)] = 0
    sky = np.where(uk[idx] == k_flat, med[idx], np.nan).reshape(F.shape)

    R = F - sky
    bmask = (dist > BKG_MIN_DIST) & np.isfinite(R)
    # Scattered light leaves a gradient across the window: remove a plane per frame, fitted with one
    # round of 3-sigma clipping to the pixels away from the asteroid.
    A_all = np.stack([np.ones(ny * nx), xx.ravel() - nx / 2, yy.ravel() - ny / 2], 1)
    bkg = np.full(nf, np.nan)
    for i in range(nf):
        m = bmask[i].ravel()
        if m.sum() < 10:
            continue
        A, y = A_all[m], R[i].ravel()[m]
        c = np.linalg.lstsq(A, y, rcond=None)[0]
        r = y - A @ c
        keep = np.abs(r) < 3 * 1.4826 * np.median(np.abs(r)) + 1e-9
        if keep.sum() >= 8:
            c = np.linalg.lstsq(A[keep], y[keep], rcond=None)[0]
        R[i] -= (A_all @ c).reshape(ny, nx)
        bkg[i] = c[0]
    ap = dist <= AP_RADIUS
    ap_ok = np.all(np.isfinite(np.where(ap, R, 0.0)), axis=(1, 2))
    flux = np.where(ap, np.nan_to_num(R), 0.0).sum(axis=(1, 2))
    npix = ap.sum(axis=(1, 2))
    # Per-frame noise from the scatter of background pixels.
    sig = np.array([1.4826 * np.median(np.abs(R[i][bmask[i]])) if bmask[i].sum() >= 10 else np.nan for i in range(nf)])
    err = sig * np.sqrt(npix)
    ok = ap_ok & np.isfinite(bkg) & np.isfinite(err)
    return dict(t=t[ok], flux=flux[ok], err=err[ok], bkg=bkg[ok], n_frames=int(nf))
