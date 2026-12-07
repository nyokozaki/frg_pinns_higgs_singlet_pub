"""Singlet-free UV boundary from Appendices D and E."""

import numpy as np

from perturbation.config_params import tau_uv, k_IR, t_range, finite_T
from running_couplings_higgs_only import (
    tree_params, get_running_couplings, get_running_quartics, get_running_masses,
)
from litim_thermal import thermal_potential
from uv_mass_matching import vacuum_shifts

aH, lamH = tree_params


def u_tree_exact(t_phys, rho_phys):
    return aH*np.exp(-2*t_phys)*rho_phys + lamH*rho_phys**2


def tree_spectrum(t_phys, rho):
    """Unshifted running MS-bar curvatures and vertices at the scale k(t)."""
    k = k_IR*np.exp(t_phys-t_range)
    lam_h = get_running_quartics(t_phys)
    gold = get_running_masses(t_phys)/k**2 + 2*lam_h*rho
    return gold, gold+4*lam_h*rho, get_running_couplings(t_phys), lam_h


def u_thermal_finiteT(t_phys, rho_phys, *, cutoff="full"):
    gold, h, gauge_yukawa, _ = tree_spectrum(t_phys, rho_phys)
    tau = tau_uv*np.exp(-t_phys) if finite_T else 0.
    return thermal_potential(rho_phys, ((3, gold), (1, h)), *gauge_yukawa, tau, cutoff=cutoff)


def u_seed(t_phys, rho_phys, *, include_thermal=True):
    """Matched UV seed, canonically transported for nonzero t (warm starts)."""
    dx_h, _, dl_h, _, _ = vacuum_shifts(aH, lamH, *get_running_couplings(0.))
    u = u_tree_exact(t_phys, rho_phys) + np.exp(-2*t_phys)*dx_h*rho_phys + dl_h*rho_phys**2
    if include_thermal and finite_T:
        scale = np.exp(2*t_phys)
        u = u + u_thermal_finiteT(0., rho_phys*scale, cutoff="litim")/scale**2
    return u
