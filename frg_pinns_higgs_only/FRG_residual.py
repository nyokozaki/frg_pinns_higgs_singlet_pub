"""Differentiable spatial-Litim flow for the Higgs-only PINN."""

import torch
import torch.autograd as autograd

import hyperparams as hp
from litim_matching import flow_inputs
from perturbation import config_params as physics


def flow_rhs(t, rho, u, u_rho, u_rhorho, *, epoch_ratio=0.0, truncation=None):
    """Return the full RHS and its loop term at each collocation point."""
    g1, g2, yt, eta = flow_inputs(t, rho, hp.truncation if truncation is None else truncation)
    mG2 = u_rho
    mH2 = u_rho + 2.0*rho*u_rhorho

    if epoch_ratio > 0.6:
        for channel, mass in (("Goldstone", mG2), ("Higgs", mH2)):
            if (mass < -1.0).any():
                bad = (mass < -1.0).nonzero(as_tuple=True)
                i = tuple(axis[0] for axis in bad)
                raise RuntimeError(
                    f"1 + m² < 0 for {channel} at t={t[i].item():.6f}, "
                    f"rho={rho[i].item():.6f}, m²={mass[i].item():.6e}"
                )

    rho_external = rho.detach()
    masses = (
        mG2, mH2,
        0.5*g2**2*rho_external,
        0.5*(g2**2 + g1**2)*rho_external,
        yt**2*rho_external,
    )
    energies = tuple(torch.sqrt(torch.clamp(1.0 + mass, min=1e-10)) for mass in masses)
    if physics.finite_T:
        tau = physics.tau_uv*torch.exp(-t.detach())
        g, h, w, z = (1.0/(energy*torch.tanh(energy/(2.0*tau))) for energy in energies[:-1])
        top = torch.tanh(energies[-1]/(2.0*tau))/energies[-1]
    else:
        g, h, w, z, top = (energy.reciprocal() for energy in energies)

    loop = (3.0*g + h + 6.0*w + 3.0*z - 12.0*top)/(12.0*torch.pi**2)
    loop = loop.clamp(-2.0, 2.0)
    return -4.0*u + (2.0 + eta)*rho*u_rho + loop, loop


def R_FRG_in(model, t_in, rho_in, loop=1.0, epoch_ratio=0.0):
    u, u_rho, u_rhorho = model(t_in, rho_in)
    u_tin = autograd.grad(u, t_in, grad_outputs=torch.ones_like(u), create_graph=True)[0]
    t = model.unscale_t(t_in)
    rho = model.unscale_rho(rho_in)
    rhs, _ = flow_rhs(t, rho, u, u_rho, u_rhorho, epoch_ratio=epoch_ratio)
    return model.A_T*u_tin - rhs
