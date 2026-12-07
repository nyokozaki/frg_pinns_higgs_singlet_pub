"""Higgs-only PINN inputs for the spatial Litim prescription in Appendices D–F."""

from functools import lru_cache
from pathlib import Path
import sys

import numpy as np
from scipy.interpolate import CubicSpline
import torch

import hyperparams as hp
from perturbation import config_params as physics
from running_couplings import running_values, tree_params

# Share only the numerical kernels, leaving the PINN's local physics config in use.
repo_root = str(Path(__file__).resolve().parents[1])
if repo_root not in sys.path:
    sys.path.append(repo_root)
from frg_discrete.frg_discrete.litim_eta import higgs_eta
from frg_discrete.frg_discrete.litim_thermal import thermal_potential
from frg_discrete.frg_discrete.uv_mass_matching import vacuum_shifts


def tree_spectrum(t, rho):
    g1, g2, yt, lam, mass_sq = running_values(t)
    k = physics.k_UV*np.exp(t)
    gold = mass_sq/k**2 + 2*lam*rho
    return gold, gold + 4*lam*rho, (g1, g2, yt), lam


def uv_potential(rho, *, tau_uv=None):
    """Matched UV potential at t=0, including the field-independent term."""
    rho = np.asarray(rho, dtype=float)
    mass, lam = tree_params
    couplings = running_values(0.)[:3]
    gold, higgs = mass + 2*lam*rho, mass + 6*lam*rho
    dx, _, dl, _, _ = vacuum_shifts(mass, lam, *couplings)
    tau = physics.tau_uv if tau_uv is None else tau_uv
    thermal = thermal_potential(rho, ((3, gold), (1, higgs)), *couplings, tau, cutoff="litim")
    return (mass + dx)*rho + (lam + dl)*rho**2 + thermal


@lru_cache(maxsize=1)
def _uv_slope_spline(tau_uv, rho_max, matching, k_ir):
    # The fixed target is smooth on this domain. Differentiate its spline
    # once instead of repeating the shell quadrature at every training step.
    rho = np.linspace(0., rho_max, 1025)
    return CubicSpline(rho, uv_potential(rho, tau_uv=tau_uv)).derivative()


def uv_slope(rho):
    spline = _uv_slope_spline(physics.tau_uv, hp.rho_max, physics.ir_matching, physics.k_IR)
    return spline(rho)


@torch.no_grad()
def flow_inputs(t, rho, truncation):
    """Return the running gauge/Yukawa couplings and the local Higgs eta."""
    t_np, rho_np = torch.stack((t, rho)).cpu().numpy().astype(np.float64, copy=False)
    if truncation == "lpa":
        couplings = running_values(t_np)[:3]
        eta = np.zeros_like(rho_np)
    elif truncation == "lpa-prime":
        gold, higgs, couplings, lam = tree_spectrum(t_np, rho_np)
        tau = physics.tau_uv*np.exp(-t_np)
        eta = higgs_eta(rho_np, gold, higgs, couplings, lam, tau)
    else:
        raise ValueError(f"unknown truncation: {truncation}")
    return torch.as_tensor(np.stack((*couplings, eta)), dtype=t.dtype, device=t.device)
