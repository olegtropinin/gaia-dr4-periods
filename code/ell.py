"""Period search v4: triaxial ellipsoid with geometric scattering, linear at fixed period and pole.

For an ellipsoid seen along the phase-angle bisector e, (projected area)^2 is a quadratic form in e. In the frame of a spin
axis p, with theta the angle between e and p and phi the azimuth of e about p minus the rotation angle,
    F^2 = c0 + c1 cos^2(theta) + sin^2(theta) (c2 cos 2 phi + c3 sin 2 phi)
so for each trial pole only 4 coefficients plus one phase-slope term are fitted, over all apparitions together.
Poles cover the full sphere (rotation always positive about p), so the sense of rotation comes with the pole.
"""
import numpy as np

P_MIN_H, P_MAX_H, FLOOR, MIN_TRANSITS, LT = 2.0, 1000.0, 0.03, 25, 0.0057755183
BETA0 = 0.035          # mag/deg removed first; a linear term fits the remainder
EPS = np.radians(23.4393)


def sphere(n):
    """n roughly even directions."""
    k = np.arange(n) + .5
    z = 1 - 2 * k / n; a = np.pi * (1 + 5 ** .5) * k
    return np.column_stack([np.sqrt(1 - z * z) * np.cos(a), np.sqrt(1 - z * z) * np.sin(a), z])


def frame(p):
    u = np.cross(p, [0, 0, 1.] if abs(p[2]) < .9 else [1., 0, 0]); u /= np.linalg.norm(u)
    return u, np.cross(p, u)


def prepare(mag, rel_err, r, delta, alpha, t, bis):
    """bis: unit PAB vectors, ecliptic. Clips 5-MAD outliers around a phase line, as v3 does but without season terms."""
    y = mag - 5 * np.log10(r * delta) - BETA0 * alpha
    s = np.hypot(1.0857 * rel_err, FLOOR)
    for _ in range(2):
        A = np.column_stack([np.ones_like(y), alpha]); c = np.linalg.lstsq(A / s[:, None], y / s, rcond=None)[0]
        res = y - A @ c; k = np.abs(res - np.median(res)) < 5 * (1.4826 * np.median(np.abs(res - np.median(res))) + 1e-3)
        if k.all(): break
        y, s, alpha, t, bis = y[k], s[k], alpha[k], t[k], bis[k]
    if len(y) < MIN_TRANSITS: return None
    F2 = 10 ** (-0.8 * (y - np.median(y)))
    return dict(t=t - t.min(), F2=F2, w=1 / (s * np.sqrt(F2)), a=(alpha - alpha.mean()) / 10, e=bis, y=y, s=s)


def pole_terms(d, p):
    u, v = frame(p); c = d["e"] @ p; s2 = 1 - c * c
    phi = np.arctan2(d["e"] @ v, d["e"] @ u)
    base = np.column_stack([np.ones_like(c), c * c, d["a"]])
    return base * d["w"][:, None], s2 * d["w"], phi


def setup(d, poles, key):
    """Per-pole matrices, independent of frequency (cached: used once for the scan and once per refined minimum)."""
    if key in d: return d[key]
    b = d["F2"] * d["w"]; n, npole = len(b), len(poles)
    c = d["e"] @ poles.T; s2t = 1 - c * c                                    # (n, pole)
    U, V = map(np.array, zip(*(frame(p) for p in poles)))
    E2 = ((d["e"] @ U.T) - 1j * (d["e"] @ V.T)) ** 2                         # sin^2(theta) exp(-2 i phi)
    S = E2 * d["w"][:, None]
    A = np.stack([np.ones_like(c), c * c, np.broadcast_to(d["a"][:, None], c.shape)], 2) * d["w"][:, None, None]
    q, rr = np.linalg.qr(A.transpose(1, 0, 2))                               # (pole, n, 3)
    dg = np.abs(np.diagonal(rr, axis1=1, axis2=2)); q = q * (dg > 1e-3 * dg[:, :1])[:, None, :]
    bp = b - np.einsum("pnk,pk->pn", q, np.einsum("pnk,n->pk", q, b))
    M1 = (S.T[:, :, None] * np.concatenate([q, bp[:, :, None]], 2)).transpose(1, 0, 2).reshape(n, -1).astype(np.complex64)
    d[key] = (M1, (S * S).astype(np.complex64), np.sum((s2t * d["w"][:, None]) ** 2, 0).astype(np.float32), np.sum(bp * bp, 1).astype(np.float32))
    return d[key]


def grid_chi2(d, poles, f0, df, nf, block=256, key=None):
    """chi2[pole, freq] on f0 + k df (rotations/day)."""
    M1, M2, s2, bb = setup(d, poles, key or f"p{len(poles)}")
    t, m, npole = d["t"], min(block, nf), len(poles)
    step = np.exp(4j * np.pi * df * np.outer(np.arange(m), t)).astype(np.complex64)
    out = np.empty((npole, nf), np.float32)
    for a in range(0, nf, m):
        k = min(m, nf - a)
        z = step[:k] * np.exp(4j * np.pi * (f0 + a * df) * t).astype(np.complex64)
        R = (z @ M1).reshape(k, npole, 4); W = (z * z) @ M2
        r, i = R.real, R.imag
        g11 = (s2 + W.real) / 2 - np.einsum("kpj,kpj->kp", r[..., :3], r[..., :3])
        g22 = (s2 - W.real) / 2 - np.einsum("kpj,kpj->kp", i[..., :3], i[..., :3])
        g12 = W.imag / 2 - np.einsum("kpj,kpj->kp", r[..., :3], i[..., :3])
        x, y = r[..., 3], i[..., 3]
        det = np.maximum(g11 * g22 - g12 * g12, 1e-4 * s2 * s2)
        out[:, a:a + k] = (bb - (g22 * x * x - 2 * g12 * x * y + g11 * y * y) / det).T
    return out


def solve(d, p, f):
    A, s, phi = pole_terms(d, p); x = 2 * (phi - 2 * np.pi * f * d["t"])
    M = np.column_stack([A, s * np.cos(x), s * np.sin(x)]); b = d["F2"] * d["w"]
    c = np.linalg.lstsq(M, b, rcond=None)[0]
    return float(np.sum((b - M @ c) ** 2)), c


COARSE, FINE = sphere(24), sphere(200)


def search(d, extra=(), ntop=12, over=2.0, npole=24):
    span = d["t"].max(); poles = COARSE if npole == 24 else sphere(npole)
    df = 1 / (2 * span * over); f0, f1 = 24 / P_MAX_H, 24 / P_MIN_H; nf = int((f1 - f0) / df) + 1
    G = grid_chi2(d, poles, f0, df, nf); m = G.min(0)
    lm = np.where((m[1:-1] <= m[:-2]) & (m[1:-1] <= m[2:]))[0] + 1; lm = lm[np.argsort(m[lm])][:ntop]
    cand = []
    for i in [f0 + df * j for j in lm] + [24 / x for x in extra]:
        g = grid_chi2(d, FINE, i - 1.5 * df, df / 6, 19); k, j = np.unravel_index(g.argmin(), g.shape)
        cand.append((float(g[k, j]), i - 1.5 * df + j * df / 6, FINE[k]))
    cand.sort(key=lambda x: x[0]); chi, f, p = cand[0]
    sec = next((c for c in cand[1:] if abs(c[1] - f) > 3 / span), cand[-1])
    b = d["F2"] * d["w"]; A = np.column_stack([np.ones_like(d["a"]), d["a"]]) * d["w"][:, None]
    null = float(np.sum((b - A @ np.linalg.lstsq(A, b, rcond=None)[0]) ** 2)); n = len(b); c = solve(d, p, f)[1]
    med = float(np.median(m)); mad = float(np.median(np.abs(m - med))) * 1.4826
    return dict(n=n, span=float(span), p_best=24 / f, p_second=24 / sec[1], chi_best=chi, chi_second=sec[0], chi_null=null, gain=null / chi, unique=sec[0] / chi,
                rchi2=chi / (n - 8), depth=(med - chi) / (mad + 1e-9), beta=float(np.degrees(np.arcsin(p[2]))), lam=float(np.degrees(np.arctan2(p[1], p[0])) % 360),
                c=[float(x) for x in c], amp=float(np.hypot(c[3], c[4]) / max(abs(c[0]), 1e-6)))
