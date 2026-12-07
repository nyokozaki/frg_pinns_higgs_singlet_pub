"""Check the finite-k 2D PINN teacher against independent thermal shells."""

from pathlib import Path
import sys

import numpy as np
from scipy.integrate import quad

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"frg_pinns_higgs_singlet"))

from litim_matching import LitimMatching, uv_potential, vacuum_shifts
from perturbative_pretraining import FIELD_DERIVATIVES, _teacher_tables
from running_couplings import K_UV, running_values


def direct_potential(t, rho, sigma, matching):
    k = K_UV*np.exp(t)
    g1, g2, yt, lh, ls, portal, mh, ms = running_values(t, k_ir=matching.k_ir)
    xh, xs = mh/k**2, ms/k**2
    coefficients = np.array([xh, xs, lh, ls, portal])
    coefficients += vacuum_shifts(xh, lh, g1, g2, yt, x_s=xs, lam_s=ls, portal=portal)
    vacuum = coefficients @ [rho, sigma, rho**2, sigma**2, rho*sigma]
    if matching.temperature == 0:
        return vacuum

    gold = xh + 2*lh*rho + portal*sigma
    mix = 2*portal*np.sqrt(rho*sigma)
    radials = np.linalg.eigvalsh([[gold + 4*lh*rho, mix], [mix, xs + portal*rho + 6*ls*sigma]])
    bosons = ((3, gold), (1, radials[0]), (1, radials[1]),
              (6, g2**2*rho/2), (3, (g1**2 + g2**2)*rho/2), (1, 0.0))
    fermions = ((12, yt**2*rho),)
    tau = matching.temperature/k

    def shell(p, mass, statistics):
        energy = np.sqrt(p**2 + mass)
        boltzmann = np.exp(-energy/tau)
        return p**4*boltzmann/(energy*(1 + statistics*boltzmann))

    thermal = sum(
        n*quad(shell, 1.0, np.inf, args=(mass, stats), epsabs=1e-13, epsrel=1e-12)[0]
        for modes, stats in ((bosons, -1), (fermions, 1)) for n, mass in modes
    )
    return vacuum - thermal/(6*np.pi**2)


def verify_derivatives(t, spline, matching):
    d = 2e-4
    for rho, sigma in ((0.004, 0.007), (0.3, 0.2)):
        f = np.array([[direct_potential(t, rho + i*d, sigma + j*d, matching)
                       for j in (-1, 0, 1)] for i in (-1, 0, 1)])
        np.testing.assert_allclose(spline.ev(rho, sigma), f[1, 1], atol=2e-8, rtol=0)
        expected = [(f[2, 1] - f[0, 1])/(2*d), (f[1, 2] - f[1, 0])/(2*d),
                    (f[2, 1] + f[0, 1] - 2*f[1, 1])/d**2,
                    (f[1, 2] + f[1, 0] - 2*f[1, 1])/d**2,
                    (f[2, 2] - f[0, 2] - f[2, 0] + f[0, 0])/(4*d**2)]
        actual = [spline.ev(rho, sigma, dx=dx, dy=dy) for dx, dy in FIELD_DERIVATIVES]
        np.testing.assert_allclose(actual[:2], expected[:2], atol=2e-6, rtol=0)
        np.testing.assert_allclose(actual[2:], expected[2:], atol=1e-3, rtol=0)


def verify_teacher(temperature, k_ir):
    matching = LitimMatching(temperature=temperature, k_ir=k_ir)
    tables = _teacher_tables(matching)
    assert len(tables) == 33
    rho = np.array([0.0, 0.0, 0.29, 0.377])
    sigma = np.array([0.0, 0.31, 0.0, 0.259])
    np.testing.assert_allclose(tables[0.0].ev(rho, sigma), uv_potential(rho, sigma, matching.tau_uv),
                               atol=1e-10, rtol=0)
    axis = np.linspace(0.0, matching.field_max, 41)
    for spline in tables.values():
        for dx, dy in FIELD_DERIVATIVES:
            assert np.isfinite(spline(axis, axis, dx=dx, dy=dy)).all()
    for t in (matching.t_ir, matching.t_ir/2, 0.0):
        verify_derivatives(t, tables[t], matching)
    print(f"PASS: 2D teacher with T={temperature} GeV, k_IR={k_ir} GeV")


if __name__ == "__main__":
    for case in ((0, 150), (100, 150), (200, 150), (100, 100), (200, 100)):
        verify_teacher(*case)
