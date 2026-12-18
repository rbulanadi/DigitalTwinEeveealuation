"""Blind tip estimation (problem 5): Villarrubia's blind reconstruction plus a sphere/punch + cone fit.

Image model: an AFM image is the surface dilated by the tip, I(x) = max_d [S(x - d) + P(d)], with the tip
P(d) <= 0 and P(0) = 0 at the apex. Wherever the sample has features sharper than the tip (TipCheck's
pyramids, grating corners), the image is locally a copy of the tip, and Villarrubia's algorithm
sharpens a blunt starting tip until it is the sharpest tip still consistent with the whole image.
The result is an upper bound on the true tip (it can only be blunter, where the sample had no
sharp features), so the fit uses only the well-constrained upper part of it.
"""
import numpy as np
from numpy.lib.stride_tricks import sliding_window_view
from scipy import ndimage, optimize


def noise_sigma(img):
    """Pixel noise from the second difference along the fast axis: zero on any plane or facet, so what is
    left is noise (variance 6 sigma^2); the median ignores the peaks and edges."""
    d = img[:, 2:] - 2 * img[:, 1:-1] + img[:, :-2]
    d = d[np.isfinite(d)]
    return 1.4826 * np.median(np.abs(d - np.median(d))) / np.sqrt(6)


def candidate_points(img, h, n_max=600):
    """Image points that can sharpen the tip: local maxima (peaks image the tip apex and flanks)."""
    mx = ndimage.maximum_filter(img, size=5)
    pk = (img >= mx) & np.isfinite(img)
    pk[:2 * h, :] = pk[-2 * h:, :] = False
    pk[:, :2 * h] = pk[:, -2 * h:] = False
    ys, xs = np.nonzero(pk)
    if len(ys) == 0:
        return ys, xs
    # most prominent first: height above the local mean
    prom = img[ys, xs] - ndimage.uniform_filter(img, size=2 * h + 1)[ys, xs]
    o = np.argsort(-prom)[:n_max]
    return ys[o], xs[o]


def blind_tip(img, h, thresh, iters=8, n_max=600, tip=None):
    """Villarrubia blind estimate on a (2h+1)^2 window (apex at the centre).
    thresh guards against noise sharpening the tip (use ~2-3x the pixel noise)."""
    n = 2 * h + 1
    P = np.zeros((n, n)) if tip is None else tip.copy()
    ys, xs = candidate_points(img, h, n_max)
    for it in range(iters):
        changed = 0
        for y, x in zip(ys, xs):
            Q = img[y - 2 * h:y + 2 * h + 1, x - 2 * h:x + 2 * h + 1]
            W = sliding_window_view(Q, (n, n))[:, :, ::-1, ::-1]   # W[iu, ju, iv, jv] = I(x + u - v)
            Ix = img[y, x]
            # v allowed where the tip, placed so that v touches, does not cut the image at x
            allowed = (Ix - Q[h:3 * h + 1, h:3 * h + 1][::-1, ::-1]) <= P
            if not allowed.any():
                continue
            temp = W + P[None, None, :, :] - Ix
            temp = np.where(allowed[None, None, :, :], temp, -np.inf)
            dil = temp.reshape(n, n, -1).max(axis=2)
            upd = dil < P - thresh
            if upd.any():
                P[upd] = dil[upd] + thresh
                changed += int(upd.sum())
        P[h, h] = 0.0
        if changed == 0:
            break
    return P


# ---------------------------------------------------------------- tip models
def model_tip(X, Y, R, theta_deg, shape="sphere", tilt_deg=0.0):
    """Height (<= 0, apex 0) of a sphere-capped or flat-punch cone, optionally tilted about the y axis.
    The tilt is approximated by tilting the flank slopes along x: the +x and -x flanks get half-angles
    theta - tilt and theta + tilt (exact for the cone; the apex region barely changes for small tilts)."""
    th = np.radians(theta_deg)
    r = np.hypot(X, Y)
    if shape == "sphere":
        rt = R * np.cos(th)
        zt = R * (1 - np.sin(th))
        cap = -(R - np.sqrt(np.clip(R ** 2 - r ** 2, 0, None)))
        # cone slope along the direction of the point, with tilt only in x
        cosphi = np.divide(X, r, out=np.zeros_like(r), where=r > 0)
        th_eff = th - np.radians(tilt_deg) * cosphi
        cone = -(zt + (r - rt) / np.tan(th_eff))
        return np.where(r <= rt, cap, cone)
    else:  # flat punch: flat end of radius R, then the cone
        cosphi = np.divide(X, r, out=np.zeros_like(r), where=r > 0)
        th_eff = th - np.radians(tilt_deg) * cosphi
        return np.where(r <= R, 0.0, -(r - R) / np.tan(th_eff))


def fit_tip(P, dx, dy, depth):
    """Fit sphere and punch models to the estimated tip, down to `depth` below the apex.
    Returns the better of the two: dict(shape, radius, half_angle, tilt, rms) (SI units, degrees)."""
    n = P.shape[0]
    h = n // 2
    Y, X = np.mgrid[-h:h + 1, -h:h + 1]
    X, Y = X * dx * 1e9, Y * dy * 1e9               # fit in nm: in metres the residuals are ~1e-8 and the solver stops at once
    Pn, depth_n = P * 1e9, depth * 1e9
    m = Pn >= -depth_n
    best = None
    for shape in ("sphere", "punch"):
        def res(p):
            R, th, tl = p
            return (model_tip(X[m], Y[m], R, th, shape, tl) - Pn[m])
        fits = []
        for R0 in (5.0, 15.0, 40.0):
            for th0 in (12, 25, 38):
                try:
                    f = optimize.least_squares(res, [R0, th0, 0.0], bounds=([1, 3, -20], [150, 60, 20]))
                    fits.append(f)
                except Exception:
                    pass
        f = min(fits, key=lambda f: f.cost)
        rms = float(np.sqrt(np.mean(f.fun ** 2))) * 1e-9
        cand = dict(shape=shape, radius=float(f.x[0]) * 1e-9, half_angle=float(f.x[1]), tilt=float(f.x[2]), rms=rms)
        if best is None or rms < best["rms"]:
            best = cand
    return best


def estimate(img, dx, dy, tip_px=None, depth=None, thresh_k=2.5, log=print):
    """Full pipeline on one height image (metres): returns the fit and the reconstructed tip array."""
    img = np.asarray(img, float)
    img = img - np.nanmedian(img)
    sig = noise_sigma(img)
    rng = np.nanpercentile(img, 99.5) - np.nanpercentile(img, 0.5)
    depth = depth or min(60e-9, 0.6 * rng)
    if tip_px is None:                               # window: wide enough for a 45 deg flank to `depth`
        tip_px = int(np.clip(np.ceil(depth * np.tan(np.radians(45)) / dx) + 2, 8, 30))
    P = blind_tip(img, tip_px, thresh_k * sig)
    fit = fit_tip(P, dx, dy, depth)
    fit.update(noise_nm=sig * 1e9, depth_nm=depth * 1e9, window_px=tip_px)
    log(f"  tip estimate: {fit['shape']}, radius {fit['radius']*1e9:.1f} nm, half-angle {fit['half_angle']:.1f} deg, "
        f"tilt {fit['tilt']:.1f} deg (fit rms {fit['rms']*1e9:.2f} nm, noise {sig*1e9:.2f} nm)")
    return fit, P


# ---------------------------------------------------------------- peak-stack estimate
def ring_max(patch, r):
    """Highest value of a patch on a circle of radius r (pixels) around its centre."""
    h = patch.shape[0] // 2
    ang = np.linspace(0, 2 * np.pi, 72, endpoint=False)
    return float(np.max(ndimage.map_coordinates(patch, [h + r * np.sin(ang), h + r * np.cos(ang)], order=1)))


def peak_stack(img, h, sig, min_prom=None, pct=15, n_max=80):
    """Tip from the images of sharp peaks: around a peak far sharper than the tip, I(apex + d) - I(apex) = P(d).
    Each peak's patch is an upper bound on the tip (neighbouring grains can only raise it); the low percentile
    over many aligned peaks is a tight, noise-robust estimate. The apex is the centroid of the pixels within
    3 sigma of the peak's top, so flat (punch) tips, which image peaks as plateaus, align on the plateau centre."""
    n = 2 * h + 1
    rng = np.nanpercentile(img, 99.5) - np.nanpercentile(img, 0.5)
    min_prom = min_prom or 0.15 * rng
    min_drop = max(5e-9, 8 * sig)
    mx = ndimage.maximum_filter(img, size=h)                       # one peak per tip-sized neighbourhood
    low = ndimage.minimum_filter(img, size=2 * h + 1)
    pk = (img >= mx - 1e-15) & (img - low > min_prom)
    pk[:h + 2, :] = pk[-h - 2:, :] = False
    pk[:, :h + 2] = pk[:, -h - 2:] = False
    lab, nl = ndimage.label(pk)
    cents = ndimage.center_of_mass(pk, lab, range(1, nl + 1))
    patches = []
    for cy, cx in cents:
        iy, ix = int(round(cy)), int(round(cx))
        top = img[iy, ix]
        # plateau: connected pixels within 3 sigma of the top (sub-pixel apex)
        w = h // 2 + 1                                   # plateau may be as wide as a punch tip
        if iy - w < 0 or ix - w < 0 or iy + w + 1 > img.shape[0] or ix + w + 1 > img.shape[1]:
            continue
        win = img[iy - w:iy + w + 1, ix - w:ix + w + 1]
        plat = win >= top - 3 * sig
        lp, _ = ndimage.label(plat)
        plat = lp == lp[w, w]
        oy, ox = ndimage.center_of_mass(plat)
        ay, ax = iy - w + oy, ix - w + ox
        z0 = float(np.mean(win[plat]))
        y0, x0 = int(np.floor(ay)), int(np.floor(ax))
        if y0 - h - 1 < 0 or x0 - h - 1 < 0 or y0 + h + 2 > img.shape[0] or x0 + h + 2 > img.shape[1]:
            continue
        sub = img[y0 - h - 1:y0 + h + 3, x0 - h - 1:x0 + h + 3]
        sh = ndimage.shift(sub, (-(ay - y0), -(ax - x0)), order=1, mode="nearest")
        patch = sh[1:n + 1, 1:n + 1] - z0
        # a summit, not a ridge or plateau: the surface must drop away in EVERY direction (highest point of a
        # ring at 0.85 h at least min_drop below the apex); lamella tops and grating ridges fail this
        if ring_max(patch, 0.85 * h) > -min_drop:
            continue
        patches.append(patch)
        if len(patches) >= n_max:
            break
    if not patches:
        return None, 0
    st = np.array(patches)
    P = np.percentile(st, pct, axis=0) if len(st) >= 5 else st.min(axis=0)
    P = np.minimum(P - P[h, h], 0.0)
    return P, len(st)


def is_grating(img, frac=0.15):
    """Grooves along y: one averaged profile explains the image (the lines barely differ from each other compared
    with the profile's own range). Returns (bool, profile)."""
    img = np.asarray(img, float)
    img = img - np.nanmedian(img, axis=1, keepdims=True)
    prof = np.nanmedian(img, axis=0)
    rng = np.nanpercentile(prof, 99) - np.nanpercentile(prof, 1)
    resid = np.nanstd(img - prof[None, :])
    return bool(rng > 0 and resid < frac * rng), prof
