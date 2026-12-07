"""Independent checks of the discrete Appendix D–F formulas and RHS paths."""

from pathlib import Path
import sys

import mpmath as mp
import numpy as np
from scipy.integrate import quad

root = Path(__file__).resolve().parents[1]/"frg_discrete"
sys.path[:0] = [str(root/"frg_discrete"), str(root/"frg_higgs_only")]

import flow_equation as two_flow
import flow_equation_higgs_only as higgs_flow
from frg_options import configure_temperature
from grid_fd import Grid2D
from grid_fd_higgs_only import Grid1D
from litim_eta import higgs_eta, two_field_eta
from perturbation.config_params import k_IR, t_range
import running_couplings as two_running
import running_couplings_higgs_only as higgs_running
import seed_potential as two_seed
import seed_potential_higgs_only as higgs_seed
from uv_mass_matching import vacuum_shifts


def verify_vacuum():
    """Forward differences of Eq. (81), including the equal-mass case."""
    mp.mp.dps = 55
    lh, ls, portal, g1, g2, yt, xh = map(mp.mpf, (".13", ".28", ".71", ".36", ".64", ".88", "-.16"))

    def j(x, c):
        r = mp.sqrt(1+x)
        return (r*(2-3*x) + 3*x*x*mp.log1p(r) - 3*c*x*x/2)/6

    for xs in (mp.mpf(".17"), xh+mp.mpf("1e-8"), xh):
        def exact(r, s):
            g = xh+2*lh*r+portal*s
            h, a = g+4*lh*r, xs+portal*r+6*ls*s
            split = mp.sqrt((h-a)**2 + 16*portal**2*r*s)
            scalar = 3*j(g, mp.mpf("1.5")) + sum(
                j((h+a+sign*split)/2, mp.mpf("1.5")) for sign in (-1, 1))
            vector = 6*j(g2**2*r/2, mp.mpf(5)/6) + 3*j((g1**2+g2**2)*r/2, mp.mpf(5)/6)
            top = -12*j(yt**2*r, mp.mpf("1.5"))
            return (scalar+vector+top)/(16*mp.pi**2)

        d = mp.mpf("1e-10")
        origin, rh, sh = exact(0, 0), exact(d, 0), exact(0, d)
        expected = np.array([
            (rh-origin)/d, (sh-origin)/d,
            (exact(2*d, 0)-2*rh+origin)/(2*d*d),
            (exact(0, 2*d)-2*sh+origin)/(2*d*d),
            (exact(d, d)-rh-sh+origin)/(d*d),
        ], dtype=float)
        actual = vacuum_shifts(*map(float, (xh, lh, g1, g2, yt)),
                               x_s=float(xs), lam_s=float(ls), portal=float(portal))
        np.testing.assert_allclose(actual, expected, atol=5e-11, rtol=1e-8)


def verify_seed():
    for temperature in (100., 200.):
        for seed, flow, fields in ((higgs_seed, higgs_flow, (.27,)),
                                   (two_seed, two_flow, (.27, .39))):
            tau = configure_temperature(temperature, seed, flow)
            spectrum = seed.tree_spectrum(0., *fields)
            r = fields[0]
            if len(fields) == 1:
                gold, higgs, (g1, g2, yt), _ = spectrum
                scalars = [(3, gold), (1, higgs)]
            else:
                gold, h, s, mix, (g1, g2, yt), _ = spectrum
                scalars = [(3, gold), *((1, eigen) for eigen in np.linalg.eigvalsh([[h, mix], [mix, s]]))]
            bosons = scalars + [(6, g2*g2*r/2), (3, (g1*g1+g2*g2)*r/2), (1, 0)]
            fermions = [(12, yt*yt*r)]
            shell = 0.
            for modes, sign in ((bosons, -1), (fermions, 1)):
                for n, x in modes:
                    def weight(p):
                        energy = np.sqrt(p*p+x)
                        boltzmann = np.exp(-energy/tau)
                        return p**4*boltzmann/(energy*(1+sign*boltzmann))
                    shell -= n/(6*np.pi**2)*quad(weight, 1., np.inf, epsabs=1e-15)[0]
            delta = seed.u_seed(0., *fields)-seed.u_seed(0., *fields, include_thermal=False)
            np.testing.assert_allclose(delta, shell, atol=1e-12, rtol=1e-9)


def verify_eta():
    g1, g2, yt = .35, .64, .90
    lh, ls, portal = .14, .27, .63
    for tau in (0.09, 0.18, 0.71):
        u = 2*np.pi*tau*np.arange(-10, 11)
        freq = np.pi*tau*(2*np.arange(-20, 20)+1)
        a, b = (np.array([quad(function, 0., 1., args=(q,), epsabs=2e-13)[0] for q in u])
                for function in (
                    lambda z, q: z*z/(z*z+q*q)*(1-z*z/(3*(z*z+q*q))),
                    lambda z, q: z*z*(1-z*z/(3*(z*z+q*q))),
                ))

        def kernel(x, y):
            return 4*tau*np.sum(1/((1+x+u*u)*(1+y+u*u))**2)

        for r, s, xh, xs in ((.31, .42, -.04, .05), (.53, 0., -.07, .08),
                              (0., .3, -.06, .06), (0., 0., .1, .1)):
            hhat, shat = np.sqrt(2*r), np.sqrt(2*s)
            gold = xh+2*lh*r+portal*s
            h, singlet, mix = gold+4*lh*r, xs+6*ls*s+portal*r, portal*hhat*shat
            vals, rot = np.linalg.eigh([[h, mix], [mix, singlet]])

            def scalar(cg, matrix):
                c = rot.T@matrix@rot
                total = 3*cg*cg*kernel(gold, gold)
                total += sum(c[i, j]**2*kernel(x, y)
                             for i, x in enumerate(vals) for j, y in enumerate(vals))
                return total/(24*np.pi**2)

            h_scalar = scalar(2*lh*hhat, [[6*lh*hhat, portal*shat], [portal*shat, portal*hhat]])
            s_scalar = scalar(portal*shat, [[portal*shat, portal*hhat], [portal*hhat, 6*ls*shat]])
            xt = yt**2*r
            lt = freq**2+1+xt
            top = yt**2*tau/(2*np.pi**2)*np.sum(-3/lt**2+8/lt**3-8*xt/lt**4)
            lg = u*u+1+gold
            gauge = 0.
            for n, coupling in ((2, g2), (1, np.hypot(g1, g2))):
                lv = u*u+1+coupling**2*r/2
                gauge += n*np.sum((coupling**2*hhat/2)**2*(1/lv**4+2*a/lv**3)
                                  -2*coupling**2*b/(lv*lg)*(1/lv+1/lg))
            gauge *= tau/(2*np.pi**2)
            actual = two_field_eta(r, s, gold, h, singlet, mix, (g1, g2, yt), (lh, ls, portal), tau)
            np.testing.assert_allclose(actual, (h_scalar+top+gauge, s_scalar), atol=1e-13, rtol=1e-12)
            if s == 0:
                axis = 2*portal**2*hhat**2*kernel(h, singlet)/(24*np.pi**2)
                np.testing.assert_allclose(actual[1], axis, atol=1e-15)
            if r == 0:
                axis = shat**2*(4*portal**2*kernel(gold, gold)
                                +36*ls**2*kernel(singlet, singlet))/(24*np.pi**2)
                np.testing.assert_allclose(actual[1], axis, atol=1e-15)
            uncoupled = two_field_eta(r, s, xh+2*lh*r, xh+6*lh*r, xs+6*ls*s, 0.,
                                      (g1, g2, yt), (lh, ls, 0.), tau)
            alone = higgs_eta(r, xh+2*lh*r, xh+6*lh*r, (g1, g2, yt), lh, tau)
            np.testing.assert_allclose(uncoupled[0], alone, atol=1e-14)
    massless = higgs_eta(0., 0., 0., (g1, g2, yt), lh, 0.)
    np.testing.assert_allclose(massless, (3*yt**2-9*g2**2/4-3*g1**2/4)/(8*np.pi**2), atol=1e-14)


def verify_rhs():
    from copy import copy

    cases = ((Grid1D(1.75, 11), higgs_flow, higgs_seed),
             (Grid2D(1.75, 1.75, 11, 11), two_flow, two_seed))
    times = np.array([0., -.7, -2.])
    for grid, flow, seed in cases:
        configure_temperature(200., seed, flow)
        fields = (grid.RHO, grid.SIGMA) if hasattr(grid, "SIGMA") else (grid.RHO,)
        for truncation in ("lpa", "lpa-prime"):
            trees = [seed.u_tree_exact(t, *fields) for t in times]
            corrections = [0.001*sum(x*x for x in fields) for t in times]
            states = np.stack([u+w for u, w in zip(trees, corrections)], axis=-1)
            batch = copy(grid)
            batch.RHO = grid.RHO[..., None]
            if len(fields) == 2:
                batch.SIGMA = grid.SIGMA[..., None]
            all_rhs = flow.flow_rhs(times, states, batch, scheme="central", truncation=truncation)
            for index, (t, w) in enumerate(zip(times, corrections)):
                kwargs = dict(scheme="central", truncation=truncation)
                full = flow.flow_rhs(t, states[..., index], grid, **kwargs)
                residual = flow.flow_rhs_w(t, w, grid, **kwargs)
                # Only the linear part of the tree polynomial depends on t.
                masses = seed.aH*fields[0] + (seed.aS*fields[1] if len(fields) == 2 else 0.)
                d_tree_dt = -2*np.exp(-2*t)*masses
                np.testing.assert_allclose(full, residual+d_tree_dt, atol=3e-12, rtol=0.)
                np.testing.assert_allclose(full, all_rhs[..., index], atol=3e-12, rtol=0.)
                if truncation == "lpa":
                    zero = (0., 0.) if len(fields) == 2 else 0.
                    np.testing.assert_array_equal(flow.evaluate_eta(t, *fields, truncation), zero)
                    np.testing.assert_array_equal(full, flow.flow_rhs(t, states[..., index], grid,
                                                                      scheme="central", eta=zero))


def verify_ir_extension():
    """Changing the flow endpoint leaves the matched UV inputs intact."""
    k_uv = k_IR*np.exp(-t_range)
    t_end = np.log(100./k_uv)
    fields = np.array([.00225, .27, 1.75, 3.9375])
    for running, seed, flow, coordinates in (
        (higgs_running, higgs_seed, higgs_flow, (fields,)),
        (two_running, two_seed, two_flow, (fields[:, None], fields[None, :])),
    ):
        for temperature in (100., 200.):
            tau = configure_temperature(temperature, seed, flow)
            uv = seed.u_seed(0., *coordinates)
            times = np.array([0., -1.])
            upper = running.get_running_couplings(times)
            try:
                running.configure_ir_scale(100.)
                np.testing.assert_array_equal(seed.u_seed(0., *coordinates), uv)
                np.testing.assert_array_equal(running.get_running_couplings(times), upper)
                np.testing.assert_allclose(tau*np.exp(-t_end), temperature/100.)
                results = running.get_running_couplings(np.r_[times, t_end])
                np.testing.assert_array_equal(np.asarray(results)[:, :2], upper)
                np.testing.assert_array_equal(np.asarray(results)[:, -1],
                                              running.get_running_couplings(t_end))
                assert not np.array_equal(running.get_running_couplings(t_end),
                                          running.get_running_couplings(t_range))
            finally:
                running.configure_ir_scale(k_IR)


if __name__ == "__main__":
    verify_vacuum()
    verify_seed()
    verify_eta()
    verify_rhs()
    verify_ir_extension()
    print("PASS: Appendix D thermal shells, E Taylor projection, F direct sums, solver RHS and fixed-UV IR extension")
