"""Noise-tolerant feature extraction for Nyquist plots.

Same descriptors as the original scripts (numbers of maxima and minima, then Pearson and distance
correlation of each segment); only the step that finds the turning points is changed:

1. kk_filter      Kramers-Kronig-consistent reconstruction of each spectrum: non-negative fit of
                  Z = R0 + A*w^-1/2*(1-j) + sum_k g_k/(1+j*w*tau_k), 1/|Z| weights, weak
                  second-difference penalty (lam). Real and imaginary parts are fitted together.
2. turning_points A maximum or minimum counts only if the curve then reverses by at least tau
                  (delta in the paper; a fraction of the highest -Z''). First and last points are always turning points.

Input rows: 60 values of Z' then 60 of -Z'', LOWEST frequency first, log-spaced frequencies.
Settings used in the paper: lam=1e-3, tau=0.005. For another number of frequency decades pass decades=...
Z'' must be stored as -Z'' (positive for capacitive arcs) for every spectrum.
"""
import numpy as np
import dcor
from scipy.interpolate import interp1d
from scipy.optimize import nnls


def kk_filter(z, lam=1e-3, decades=6.0, per_decade=5):
    z = np.asarray(z, float); n = z.shape[1] // 2
    lw = np.linspace(0, decades * np.log(10), n)                       # ln(omega), arbitrary origin
    lt = np.arange(-lw[-1] - 2 * np.log(10), 2 * np.log(10), np.log(10) / per_decade)
    x = np.exp(lw[:, None] + lt[None]); k = len(lt); warburg = np.exp(-lw / 2)
    a_re = np.c_[np.ones(n), warburg, 1 / (1 + x**2)]
    a_im = np.c_[np.zeros(n), warburg, x / (1 + x**2)]
    pen = np.zeros((k - 2, k + 2))
    for i in range(k - 2):
        pen[i, 2 + i:5 + i] = [1, -2, 1]
    out = np.empty_like(z)
    for i, v in enumerate(z):
        m = np.hypot(v[:n], v[n:]); w = 1 / np.maximum(m, 1e-3 * m.max())
        a = np.vstack([a_re * w[:, None], a_im * w[:, None], lam * pen * w.mean() * n**.5])
        c, _ = nnls(a, np.r_[v[:n] * w, v[n:] * w, np.zeros(k - 2)], maxiter=5000)
        out[i] = np.r_[a_re @ c, a_im @ c]
    return out


def turning_points(y, tau=0.005):
    n = len(y); piv = [0]; hi = lo = 0; d = 0
    for i in range(1, n):
        if d >= 0 and y[i] > y[hi]: hi = i
        if d <= 0 and y[i] < y[lo]: lo = i
        if d >= 0 and y[hi] - y[i] >= tau and (d or hi >= lo):
            if hi > 0: piv.append(hi)
            d = -1; lo = i
        elif d <= 0 and y[i] - y[lo] >= tau and (d or lo >= hi):
            if lo > 0: piv.append(lo)
            d = 1; hi = i
    if piv[-1] != n - 1: piv.append(n - 1)
    return piv


def extract_features(z, n_segments=5, lam=1e-3, tau=0.005, decades=6.0, n_interp=120, use_filter=True):
    """12 features for n_segments=5, 20 for n_segments=9: [#max, #min, Pearson_1, Distance_1, ...]"""
    z = kk_filter(z, lam, decades) if use_filter else np.asarray(z, float)
    n = z.shape[1] // 2; g0 = np.linspace(0, 1, n); g1 = np.linspace(0, 1, n_interp)
    re = interp1d(g0, z[:, :n], kind="quadratic", axis=1)(g1)[:, ::-1]
    im = interp1d(g0, z[:, n:], kind="quadratic", axis=1)(g1)[:, ::-1]
    im = im / im.max(1, keepdims=True)
    f = np.zeros((len(z), 2 + 2 * n_segments))
    for i in range(len(z)):
        p = turning_points(im[i], tau); up = np.diff(im[i][p]) > 0; m = len(p)
        f[i, 0] = sum((k == 0 or up[k - 1]) and (k == m - 1 or not up[k]) for k in range(m))
        f[i, 1] = m - f[i, 0]
        for k in range(min(m - 1, n_segments)):
            a, b = re[i, p[k]:p[k + 1] + 1], im[i, p[k]:p[k + 1] + 1]
            if len(a) > 2 and np.ptp(a) > 0 and np.ptp(b) > 0:
                f[i, 2 + 2 * k] = np.corrcoef(a, b)[0, 1]
                f[i, 3 + 2 * k] = dcor.distance_correlation(a, b)
    return np.nan_to_num(f)
