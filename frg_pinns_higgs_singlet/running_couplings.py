from functools import lru_cache
from pathlib import Path
import sys

import numpy as np
import torch

from perturbation.config_params import k_IR, t_range, finite_T

from perturbation.rges import PARAM_ORDER, make_running_couplings, solve_rge

repo_root = str(Path(__file__).resolve().parents[1])
if repo_root not in sys.path:
    sys.path.append(repo_root)
from frg_discrete.frg_discrete.perturbation.rges import extend_running_couplings

K_IR_REF = k_IR
K_UV = K_IR_REF * np.exp(-t_range)
rc = make_running_couplings(mu0=k_IR, mu_end=2000.0)

_tuv=0.
_trge=np.log(k_IR) + (-t_range) + _tuv
lamS = rc["lamS"](_trge)
lamHS = rc["lamHS"](_trge)
lamH = rc["lam"](_trge)
_mssq = rc["mssq"](_trge)
_mhsq = rc["mhsq"](_trge)
aS = (_mssq/k_IR**2)*np.exp(2.0*t_range)
aH = (_mhsq/k_IR**2)*np.exp(2.0*t_range)

print('lamS,lamHS,lamH, mssq, mhsq at UV scale',lamS,lamHS,lamH,_mssq, _mhsq)
print('finite_T=', finite_T)

tree_params=[aH,aS,lamH,lamS,lamHS]

def _torch_from_rc(arr, ref):
    with torch.no_grad():
        t = torch.as_tensor(arr, dtype=ref.dtype, device=ref.device).reshape_as(ref)
    return t

@lru_cache(maxsize=8)
def running_for_endpoint(k_ir):
    """Extend the 150 GeV matched trajectory down without changing the UV data."""
    return extend_running_couplings(rc, min(k_ir, K_IR_REF), solve_rge, PARAM_ORDER)


def running_values(t, *, k_ir=K_IR_REF):
    """Evaluate the two-loop MS-bar RGE at mu=k(t)."""
    trajectory = running_for_endpoint(k_ir)
    t = np.asarray(t, dtype=float)
    edge_offset = 1e-8 if trajectory is rc else 0.
    t_rge = np.maximum(np.log(K_UV) + t.reshape(-1), trajectory["t_min"] + edge_offset)
    g1, g2, _, yt, lam_h, lam_s, portal, mass_h, mass_s = trajectory["vec"](t_rge).reshape((9, *t.shape))
    return g1, g2, yt, lam_h, lam_s, portal, mass_h, mass_s


def get_running_couplings(t):
    g1, g2, yt, _, lam_s, portal, _, _ = running_values(t.detach().cpu().numpy())
    return tuple(_torch_from_rc(value, t) for value in (g1, g2, yt, lam_s, portal))


def get_running_quartics(t):
    return tuple(_torch_from_rc(value, t) for value in running_values(t.detach().cpu().numpy())[3:6])


def get_running_masses(t):
    return tuple(_torch_from_rc(value, t) for value in running_values(t.detach().cpu().numpy())[6:])
