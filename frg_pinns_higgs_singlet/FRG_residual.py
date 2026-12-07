"""Differentiable spatial-Litim potential flow for the two-field PINN."""

import torch
import torch.autograd as autograd

from litim_matching import flow_inputs
from perturbation import config_params as physics
from running_couplings import get_running_couplings


def get_eta_rho(t):
    with torch.no_grad():
        g1, g2, yt, _, _ = get_running_couplings(t)
    gamma = (1.0 / (16.0 * torch.pi**2)) * (
        3.0 * yt**2
        - 3.0 * g1**2 / 4.0
        - 9.0 * g2**2 / 4.0
    )
    return 2.0 * gamma

def get_eta_sigma(t):
    with torch.no_grad():
        _, _, _, lamS_t, lamHS_t = get_running_couplings(t)
    # gamma_S from PyR@TE3 for this model (matches frg_pinn.tex Sec. 2.3):
    #   gamma_S = (16 pi^2)^-2 (lambda_HS^2 + 3 lambda_S^2),  eta_S = 2 gamma_S.
    # Runs before 2026-09 used (18 lamS^2 + 2 lamHS^2) -- the 1-loop beta_lamS
    # coefficient reused as a proxy; eta_S ~ 1e-4 either way and its effect on the
    # flow is ~1e-5, so existing trained snapshots are unaffected.
    gamma = (1.0 / (16.0 * torch.pi**2))**2 * (3.0 * lamS_t**2 + 1.0 * lamHS_t**2)
    return 2.0 * gamma


def flow_rhs(t, rho, sigma, u, u_rho, u_sigma, u_rhorho, u_sigmasigma, u_rhosigma,
             *, matching=None, epoch_ratio=0.0, legacy_eta_scale=1.0):
    """Return the RHS and loop term, with thresholds from the evolving potential."""
    if matching is None:
        # The legacy rho/sigma slice runs and their saved models use MS-bar etas.
        eta_h = legacy_eta_scale * get_eta_rho(t)
        eta_s = legacy_eta_scale * get_eta_sigma(t)
        g1, g2, yt, _, _ = get_running_couplings(t)
        tau_uv = physics.tau_uv if physics.finite_T else 0.0
    else:
        g1, g2, yt, eta_h, eta_s = flow_inputs(t, rho, sigma, matching)
        tau_uv = matching.tau_uv

    eps = 1e-10
    gold = u_rho
    higgs = u_rho + 2.0*rho*u_rhorho
    singlet = u_sigma + 2.0*sigma*u_sigmasigma
    mix = 2.0*torch.sqrt(torch.clamp(rho*sigma, min=eps))*u_rhosigma
    split = torch.sqrt(torch.clamp((higgs-singlet)**2 + 4.0*mix**2, min=eps))
    low = (higgs+singlet-split)/2.0
    high = (higgs+singlet+split)/2.0

    if epoch_ratio > 0.6:
        for channel, mass in (("Goldstone", gold), ("lower radial", low)):
            bad = (mass < -1.0).nonzero(as_tuple=True)
            if bad[0].numel():
                i = tuple(axis[0] for axis in bad)
                raise RuntimeError(
                    f"1 + m² < 0 for {channel} at t={t[i].item():.6f}, "
                    f"rho={rho[i].item():.6f}, sigma={sigma[i].item():.6f}, m²={mass[i].item():.6e}"
                )

    rho_external = rho.detach()
    masses = (
        gold, low, high, 0.5*g2**2*rho_external,
        0.5*(g1**2+g2**2)*rho_external, yt**2*rho_external,
    )
    energies = tuple(torch.sqrt(torch.clamp(1.0 + mass, min=eps)) for mass in masses)
    if tau_uv > 0.0:
        tau = tau_uv*torch.exp(-t.detach())
        g, r_low, r_high, w, z = (1.0/(e*torch.tanh(e/(2.0*tau))) for e in energies[:-1])
        top = torch.tanh(energies[-1]/(2.0*tau))/energies[-1]
    else:
        g, r_low, r_high, w, z, top = (energy.reciprocal() for energy in energies)

    loop = (3.0*g + r_low + r_high + 6.0*w + 3.0*z - 12.0*top)/(12.0*torch.pi**2)
    loop = loop.clamp(-2.0, 2.0)
    rhs = -4.0*u + (2.0+eta_h)*rho*u_rho + (2.0+eta_s)*sigma*u_sigma + loop
    return rhs, loop


def R_FRG_in(model, t_in, rho_in, sigma_in, loop=1.0, epoch_ratio=0.0):
    u, *derivs = model(t_in, rho_in, sigma_in)
    u_tin = autograd.grad(u, t_in, grad_outputs=torch.ones_like(u), create_graph=True)[0]
    t = model.unscale_t(t_in)
    rho = model.unscale_rho(rho_in)
    sigma = model.unscale_sigma(sigma_in)
    rhs, _ = flow_rhs(t, rho, sigma, u, *derivs, matching=getattr(model, "matching", None),
                      epoch_ratio=epoch_ratio)
    return model.A_T*u_tin - rhs
