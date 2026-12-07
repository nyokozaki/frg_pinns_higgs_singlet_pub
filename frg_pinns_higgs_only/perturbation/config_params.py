# config_params.py

import numpy as np

# FRG / potential physical parameters

k_IR = 150.0
t = -2.0    # range of t from 0
t_range = t
ir_matching = "legacy"

# thermal
T_RAW = 200.0
fixed_tau = False
k_UV = k_IR*np.exp(-t_range)


def set_temperature(temperature):
    """Set T in GeV before importing the flow and training modules."""
    if not np.isfinite(temperature) or temperature < 0:
        raise ValueError("temperature must be finite and nonnegative")
    global T_RAW, tau_uv, finite_T
    T_RAW = temperature
    tau_uv = T_RAW/k_UV
    finite_T = T_RAW > 0


set_temperature(T_RAW)

mh = 125.2
vew = 174.1 # <H>

lamH = 0.25*mh**2/vew**2
mhsq = -vew**2 * 2.0 * lamH

# Tree level values at UV scale
#aH     = (mhsq/k_IR**2) * np.exp(2.0*t)
