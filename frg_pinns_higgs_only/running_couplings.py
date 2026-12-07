import torch
import numpy as np
import hyperparams as hp

from pathlib import Path
import sys

from perturbation import config_params as physics
from perturbation.rges import make_running_couplings

repo_root = str(Path(__file__).resolve().parents[1])
if repo_root not in sys.path:
    sys.path.append(repo_root)

from frg_discrete.frg_higgs_only import running_couplings_higgs_only as backend

MU_REF = backend.k_IR
K_UV = MU_REF * np.exp(-backend.t_range)
MATCHING = "fixed-150-v1"

_legacy_rc = make_running_couplings(mu0=MU_REF, mu_end=2000.0)
rc = _legacy_rc
tree_params = [
    rc["mhsq"](np.log(K_UV))/K_UV**2,
    rc["lam"](np.log(K_UV)),
]
_legacy_tree = tuple(tree_params)


def configure_run(k_ir, temperature, matching=MATCHING, *, rho_block_count=hp.DEFAULT_RHO_BLOCKS):
    """Configure the shared physics before training or restoring the run."""
    if not np.isfinite(k_ir) or not 0 < k_ir < K_UV:
        raise ValueError(f"k_IR must be finite and between 0 and {K_UV:.6f} GeV")
    t_end = backend.t_range if k_ir == MU_REF else float(np.log(k_ir / K_UV))
    if matching == MATCHING:
        backend.configure_ir_scale(min(k_ir, MU_REF))
        new_rc, new_tree = backend.rc, backend.tree_params
    elif matching == "legacy" and k_ir == MU_REF:
        new_rc, new_tree = _legacy_rc, _legacy_tree
        t_end = -2.0
    else:
        raise ValueError(f"unsupported matching {matching!r} for k_IR={k_ir:g}")

    physics.set_temperature(temperature)
    physics.k_IR = k_ir
    physics.t = physics.t_range = t_end
    physics.ir_matching = matching
    hp.configure_domain((MU_REF/k_ir)**2, t_end, rho_block_count=rho_block_count)
    global rc
    rc = new_rc
    tree_params[:] = new_tree


def _torch_from_rc(arr, ref):
    with torch.no_grad():
        t = torch.as_tensor(arr, dtype=ref.dtype, device=ref.device).reshape_as(ref)
    return t

def running_values(t):
    """Evaluate the two-loop RGE at mu=k(t), for a scalar or NumPy array."""
    t = np.asarray(t, dtype=float)
    t_rge = np.log(physics.k_UV) + t.reshape(-1)
    edge_offset = 1e-8 if physics.k_IR >= MU_REF else 0.
    t_rge = np.maximum(t_rge, rc["t_min"] + edge_offset)
    g1, g2, _, yt, lam, mass_sq = rc["vec"](t_rge).reshape((6, *t.shape))
    return g1, g2, yt, lam, mass_sq

def get_running_couplings(t):
    return tuple(_torch_from_rc(value, t) for value in running_values(t.detach().cpu().numpy())[:3])

def get_running_quartics(t):
    return _torch_from_rc(running_values(t.detach().cpu().numpy())[3], t)

def get_running_masses(t):
    return _torch_from_rc(running_values(t.detach().cpu().numpy())[4], t)
