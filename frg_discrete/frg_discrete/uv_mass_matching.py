"""Appendix E projection of the finite-k spatial-Litim vacuum potential."""

import numpy as np


def _thresholds(x):
    if not np.isfinite(x) or x <= -1:
        raise ValueError("vacuum matching requires finite tree curvatures with 1 + m²/k² > 0")
    r = np.sqrt(1+x)
    log = np.log1p(r)
    f = x*(log-0.5) - r + 2/(3*r)
    h = log - 1/r - 1/(3*r**3)
    return f, h


def vacuum_shifts(x_h, lam_h, g1, g2, yt, *, x_s=0., lam_s=0., portal=0.):
    """Return dimensionless shifts ordered as x_H, x_S, λ_H, λ_S, λ_HS."""
    f_h, h_h = _thresholds(x_h)
    f_s, h_s = _thresholds(x_s)
    if abs(x_h-x_s) <= 1e-5 * min(1+x_h, 1+x_s):
        _, divided = _thresholds((x_h+x_s)/2)
    else:
        divided = (f_h-f_s)/(x_h-x_s)

    c_w, c_z, c_t = g2**2/2, (g1**2+g2**2)/2, yt**2
    log2 = np.log(2.)
    return np.array([
        12*lam_h*f_h + portal*f_s + 4*c_t - 2*c_w - c_z,
        4*portal*f_h + 6*lam_s*f_s,
        24*lam_h**2*h_h + portal**2*h_s/2
        + (6*c_w**2+3*c_z**2)*(log2-1)/2 - 6*c_t**2*(log2-4/3),
        2*portal**2*h_h + 18*lam_s**2*h_s,
        12*lam_h*portal*h_h + 6*lam_s*portal*h_s + 4*portal**2*divided,
    ])/(16*np.pi**2)
