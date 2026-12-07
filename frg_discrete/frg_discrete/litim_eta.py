"""One-loop static spatial projections with the Litim regulator (Appendix F)."""

import numpy as np
from scipy.special import roots_legendre


def _unit_interval(order):
    nodes, weights = roots_legendre(order)
    return (nodes+1)/2, weights/2


_radial_nodes, _radial_weights = _unit_interval(24)
_freq_nodes, _freq_weights = _unit_interval(128)
_continuum_u = _freq_nodes/(1-_freq_nodes)
_continuum_weights = _freq_weights/(np.pi*(1-_freq_nodes)**2)


def _frequencies(tau, multiples, ndim):
    tau = np.asarray(tau)
    return multiples.reshape((-1,) + (1,)*ndim) * tau


def _mode_weights(weights, ndim):
    return weights.reshape((-1,) + (1,)*ndim)


def _scalar_kernel(a, b, tau):
    if np.all(tau == 0):
        e_a, e_b = np.sqrt(a), np.sqrt(b)
        return (1/a + 1/b + 3/(e_a*e_b))/(e_a*e_b*(e_a+e_b)**3)
    u2 = _frequencies(tau, 2*np.pi*np.arange(11), max(np.ndim(a), np.ndim(b), np.ndim(tau)))**2
    terms = 1/((u2+a)**2*(u2+b)**2)
    return 4*tau*(terms[0] + 2*terms[1:].sum(axis=0))


def _radial_integrals(u):
    """A and B of Eq. (97), using quadrature where the closed forms cancel."""
    u = np.abs(u)
    small = np.minimum(u, 1.)
    angle = np.arctan2(1., small)
    a = 2/3 - small*angle/2 - small**2/(6*(1+small**2))
    b = 2/9 + small**2/3*(1-small*angle)
    large = u > 1.
    z2 = _radial_nodes**2
    ratio = z2/(z2+u[large, None]**2)
    a[large] = (ratio*(1-ratio/3)) @ _radial_weights
    b[large] = (z2*(1-ratio/3)) @ _radial_weights
    return a, b


def _top(rho, yt, tau):
    x = yt**2*rho
    if np.all(tau == 0):
        return 3*yt**2*(3-5*x-3*x**2)/(24*np.pi**2*(1+x)**3.5)
    u = _frequencies(tau, np.pi*(2*np.arange(20)+1), np.ndim(x))
    inv = 1/(u**2+1+x)
    return 3*yt**2/(6*np.pi**2) * 2*tau * np.sum(
        inv**2*(-3+8*inv-8*x*inv**2), axis=0,
    )


def _gauge(rho, gold, g1, g2, tau):
    ndim = np.ndim(gold)
    if np.all(tau == 0):
        u = _frequencies(1., _continuum_u, ndim)
        weights = _mode_weights(_continuum_weights, ndim)
    else:
        u = _frequencies(tau, 2*np.pi*np.arange(11), ndim)
        weights = tau*_mode_weights(np.r_[1., np.full(10, 2.)], ndim)
    a, b = _radial_integrals(u)
    inv_g = 1/(u**2+1+gold)
    result = 0.
    for multiplicity, g_sq in ((2, g2**2), (1, g1**2+g2**2)):
        x_v = g_sq*rho/2
        inv_v = 1/(u**2+1+x_v)
        # dbar_V² = g_V⁴ hhat²/4 = g_V² x_V.
        bubble = g_sq*x_v*inv_v**3*(inv_v+2*a)
        mixed = -2*g_sq*b*inv_v*inv_g*(inv_v+inv_g)
        result += multiplicity*np.sum(weights*(bubble+mixed), axis=0)
    return result/(2*np.pi**2)


def _matrix(hh, ss, hs):
    return np.stack((np.stack((hh, hs), axis=-1),
                     np.stack((hs, ss), axis=-1)), axis=-2)


def _scalar_projection(gold_vertex, radial_vertices, kernels):
    gold, low, high, mixed = kernels
    return (3*gold_vertex**2*gold + radial_vertices[..., 0, 0]**2*low
            + radial_vertices[..., 1, 1]**2*high
            + 2*radial_vertices[..., 0, 1]**2*mixed)/(24*np.pi**2)


def higgs_eta(rho, gold, h, gauge_yukawa, lam_h, tau):
    """Higgs-only static projection."""
    hhat = np.sqrt(2*rho)
    scalar = (3*(2*lam_h*hhat)**2*_scalar_kernel(1+gold, 1+gold, tau)
              + (6*lam_h*hhat)**2*_scalar_kernel(1+h, 1+h, tau))/(24*np.pi**2)
    g1, g2, yt = gauge_yukawa
    return scalar + _top(rho, yt, tau) + _gauge(rho, gold, g1, g2, tau)


def two_field_eta(rho, sigma, gold, h, s, mix, gauge_yukawa, quartics, tau):
    """Higgs and singlet static projections, including both mixed orderings."""
    eigenvalues, eigenvectors = np.linalg.eigh(_matrix(h, s, mix))
    low, high = 1+eigenvalues[..., 0], 1+eigenvalues[..., 1]
    kernels = (_scalar_kernel(1+gold, 1+gold, tau), _scalar_kernel(low, low, tau),
               _scalar_kernel(high, high, tau), _scalar_kernel(low, high, tau))
    lam_h, lam_s, portal = quartics
    hhat, shat = np.broadcast_arrays(np.sqrt(2*rho), np.sqrt(2*sigma))
    h_cubic = _matrix(6*lam_h*hhat, portal*hhat, portal*shat)
    s_cubic = _matrix(portal*shat, 6*lam_s*shat, portal*hhat)
    transpose = eigenvectors.swapaxes(-1, -2)
    eta_h = _scalar_projection(2*lam_h*hhat, transpose @ h_cubic @ eigenvectors, kernels)
    eta_s = _scalar_projection(portal*shat, transpose @ s_cubic @ eigenvectors, kernels)
    g1, g2, yt = gauge_yukawa
    return eta_h + _top(rho, yt, tau) + _gauge(rho, gold, g1, g2, tau), eta_s
