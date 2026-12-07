"""Higgs–singlet UV boundary from Appendices D and E."""

import numpy as np

from perturbation.config_params import tau_uv, k_IR, t_range, finite_T
from running_couplings import tree_params, get_running_couplings, get_running_quartics, get_running_masses
from litim_thermal import thermal_potential
from uv_mass_matching import vacuum_shifts

aH, aS, lamH, lamS, lamHS = tree_params


def u_tree_exact(t_phys, rho_phys, sigma_phys):
    return (
        np.exp(-2*t_phys)*(aH*rho_phys + aS*sigma_phys)
        + lamH*rho_phys**2 + lamS*sigma_phys**2 + lamHS*rho_phys*sigma_phys
    )


def tree_spectrum(t_phys, rho, sigma):
    """Unshifted running MS-bar curvatures and vertices at the scale k(t)."""
    k = k_IR*np.exp(t_phys-t_range)
    g1, g2, yt, _, _ = get_running_couplings(t_phys)
    lam_h, lam_s, portal = get_running_quartics(t_phys)
    m_h, m_s = get_running_masses(t_phys)
    gold = m_h/k**2 + 2*lam_h*rho + portal*sigma
    h = gold + 4*lam_h*rho
    s = m_s/k**2 + portal*rho + 6*lam_s*sigma
    mix = 2*portal*np.sqrt(rho*sigma)
    return gold, h, s, mix, (g1, g2, yt), (lam_h, lam_s, portal)


def u_thermal_finiteT(t_phys, rho_phys, sigma_phys, *, cutoff="full"):
    gold, h, s, mix, gauge_yukawa, _ = tree_spectrum(t_phys, rho_phys, sigma_phys)
    split = np.hypot(h-s, 2*mix)
    modes = ((3, gold), (1, (h+s-split)/2), (1, (h+s+split)/2))
    tau = tau_uv*np.exp(-t_phys) if finite_T else 0.
    return thermal_potential(rho_phys, modes, *gauge_yukawa, tau, cutoff=cutoff)


def u_seed(t_phys, rho_phys, sigma_phys, *, include_thermal=True):
    """Matched UV seed, canonically transported for nonzero t (warm starts)."""
    g1, g2, yt, _, _ = get_running_couplings(0.)
    dx_h, dx_s, dl_h, dl_s, dl_hs = vacuum_shifts(
        aH, lamH, g1, g2, yt, x_s=aS, lam_s=lamS, portal=lamHS,
    )
    u = (u_tree_exact(t_phys, rho_phys, sigma_phys)
         + np.exp(-2*t_phys)*(dx_h*rho_phys + dx_s*sigma_phys)
         + dl_h*rho_phys**2 + dl_s*sigma_phys**2 + dl_hs*rho_phys*sigma_phys)
    if include_thermal and finite_T:
        scale = np.exp(2*t_phys)
        u = u + u_thermal_finiteT(0., rho_phys*scale, sigma_phys*scale, cutoff="litim")/scale**2
    return u
