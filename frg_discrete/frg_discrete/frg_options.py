"""Options shared by the discrete solvers."""

import numpy as np

from perturbation.config_params import k_IR, t_range


def add_truncation_argument(parser):
    parser.add_argument("--truncation", choices=("lpa", "lpa-prime"), default="lpa-prime",
                        help="LPA with η=0 or LPA′ with the background-dependent Litim projection")


def configure_temperature(temperature, seed, flow):
    """Apply the same physical temperature to the seed and flow."""
    if not np.isfinite(temperature) or temperature < 0:
        raise ValueError("temperature must be finite and non-negative")
    tau = float(temperature/k_IR*np.exp(t_range))
    seed.tau_uv = flow.tau_uv = tau
    seed.finite_T = flow.finite_T = temperature > 0
    return tau
