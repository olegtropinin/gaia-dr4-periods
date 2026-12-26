"""Period search on a TESS asteroid lightcurve.

Flux is binned to BIN_MIN minutes, normalised by a smooth trend (geometry changes over a sector), and
fitted with a second-order Fourier series over a frequency grid. The trend is a cubic polynomial per
continuous segment (TESS orbits are separated by data gaps), fitted together with the Fourier terms,
so a long period is not absorbed by the trend. Returns the best rotation period (double-peaked
convention: the fitted frequency is the rotation frequency) and its significance.
"""
import numpy as np

BIN_MIN = 20.0
F_MIN, F_MAX = 0.48, 24.0          # cycles/day: fitted periods 1 h to 50 h (100 h after doubling)
POLY_DEG = 3
GAP_D = 1.0                        # a gap longer than this starts a new trend segment


def bin_lc(t, f, e, width_d):
    k = np.floor((t - t.min()) / width_d).astype(int)
    out = []
    for b in np.unique(k):
        m = k == b
        if m.sum() < 2:
            continue
        w = 1 / e[m] ** 2
        # median-clip within the bin to drop star residual spikes
        med = np.median(f[m])
        mad = 1.4826 * np.median(np.abs(f[m] - med)) + 1e-9
        keep = np.abs(f[m] - med) < 4 * mad
        if keep.sum() < 2:
            continue
        ww = w[keep]
        out.append((np.mean(t[m][keep]), np.sum(f[m][keep] * ww) / ww.sum(), 1 / np.sqrt(ww.sum())))
    a = np.array(out)
    return a[:, 0], a[:, 1], a[:, 2]


def trend_basis(t):
    seg = np.concatenate([[0], np.cumsum(np.diff(t) > GAP_D)])
    cols = []
    for s in np.unique(seg):
        m = seg == s
        tt = np.where(m, t - t[m].mean(), 0.0)
        span = max(np.ptp(t[m]), 1e-3)
        deg = POLY_DEG if span > 3 else 1
        for d in range(deg + 1):
            cols.append(np.where(m, (tt / span) ** d, 0.0))
    return np.stack(cols, 1)


def search(t, flux, err):
    tb, fb, eb = bin_lc(t, flux, err, BIN_MIN / 1440)
    # robust per-bin error: rescale by the scatter of first differences
    d = np.diff(fb)
    scat = 1.4826 * np.median(np.abs(d - np.median(d))) / np.sqrt(2)
    eb = np.maximum(eb, scat)
    T = np.ptp(tb)
    B = trend_basis(tb)
    w = 1 / eb
    Bw, yw = B * w[:, None], fb * w
    c0 = np.linalg.lstsq(Bw, yw, rcond=None)[0]
    chi0 = np.sum((yw - Bw @ c0) ** 2)
    level = np.median(B @ c0)
    df = 0.1 / T
    freqs = np.arange(F_MIN, F_MAX, df)
    chi = np.empty_like(freqs)
    for j, fr in enumerate(freqs):
        ph = 2 * np.pi * fr * tb
        X = np.hstack([B, np.stack([np.cos(ph), np.sin(ph), np.cos(2 * ph), np.sin(2 * ph)], 1)])
        Xw = X * w[:, None]
        c = np.linalg.lstsq(Xw, yw, rcond=None)[0]
        chi[j] = np.sum((yw - Xw @ c) ** 2)
    j = int(np.argmin(chi))
    # refine
    fine = np.linspace(freqs[max(j - 2, 0)], freqs[min(j + 2, len(freqs) - 1)], 81)
    best = (np.inf, None, None)
    for fr in fine:
        ph = 2 * np.pi * fr * tb
        X = np.hstack([B, np.stack([np.cos(ph), np.sin(ph), np.cos(2 * ph), np.sin(2 * ph)], 1)])
        c = np.linalg.lstsq(X * w[:, None], yw, rcond=None)[0]
        cs = np.sum((yw - (X * w[:, None]) @ c) ** 2)
        if cs < best[0]:
            best = (cs, fr, c)
    chi1, f1, c1 = best
    n, p = len(tb), B.shape[1] + 4
    red = chi1 / (n - p)

    def fit_near(fc):
        bestc = np.inf
        for fr in np.linspace(fc - 2 * df, fc + 2 * df, 41):
            ph = 2 * np.pi * fr * tb
            X = np.hstack([B, np.stack([np.cos(ph), np.sin(ph), np.cos(2 * ph), np.sin(2 * ph)], 1)]) * w[:, None]
            c = np.linalg.lstsq(X, yw, rcond=None)[0]
            bestc = min(bestc, np.sum((yw - X @ c) ** 2))
        return bestc
    # chi2 at half the frequency (double the period), for the doubling rule calibrated on controls
    dchi_half = (fit_near(f1 / 2) - chi1) / red if f1 / 2 >= F_MIN / 2 else np.nan
    # significance: chi2 drop relative to the noise level, and against the best competing peak
    # outside +/-5/T of f1, f1/2 and 2 f1 (an independent alternative period)
    excl = np.zeros_like(freqs, bool)
    for g in (f1, f1 / 2, 2 * f1):
        excl |= np.abs(freqs - g) < 5 / T
    chi2alt = chi[~excl].min() if (~excl).any() else chi0
    four = c1[-4:]
    amp_rel = 2 * np.hypot(four[0], four[1]) + 2 * np.hypot(four[2], four[3])   # rough peak-to-peak
    return dict(period_h=24 / f1, dchi_half=float(dchi_half), n_bins=n, T_d=float(T), level=float(level),
                dchi=float((chi0 - chi1) / red), dchi_alt=float((chi2alt - chi1) / red),
                amp_rel=float(amp_rel / level) if level > 0 else np.nan, red_chi=float(red),
                freqs=freqs, chi=chi)
