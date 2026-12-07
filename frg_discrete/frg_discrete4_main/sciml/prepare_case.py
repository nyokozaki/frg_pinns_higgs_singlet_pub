"""Export the Higgs–singlet CN problem in a format readable by Julia."""

import argparse
import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory

import numpy as np

MODEL = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(MODEL))
import _pathsetup  # noqa: F401
import flow_equation as flow
from frg_options import configure_temperature
from grid_fd import Grid2D
from perturbation.config_params import k_IR
import seed_potential as seed


def rhs_sequence(states, grid, times, eta, scheme):
    return np.stack([
        flow.flow_rhs(t, u, grid, scheme=scheme, eta=tuple(e))
        for t, u, e in zip(times, states, eta, strict=True)
    ])


def cn_residual(states, grid, times, eta, scheme):
    rhs = rhs_sequence(states, grid, times, eta, scheme)
    return np.diff(states, axis=0) - np.diff(times)[:, None, None] / 2 * (rhs[:-1] + rhs[1:])


def grid_from_axes(rho, sigma):
    grid = Grid2D(rho[-1], sigma[-1], rho.size, sigma.size, rho_min=rho[0], sigma_min=sigma[0])
    np.testing.assert_array_equal(grid.rho, rho)
    np.testing.assert_array_equal(grid.sigma, sigma)
    return grid


def stencil_matrices(grid, scheme):
    r, s = np.eye(grid.n_rho), np.eye(grid.n_sigma)
    return dict(dr=grid.d_drho(r, scheme=scheme), ds=grid.d_dsigma(s, scheme=scheme).T,
                drr=grid.d2_drho2(r, scheme=scheme), dss=grid.d2_dsigma2(s, scheme=scheme).T)


def eta_sequence(grid, times, truncation):
    return np.array([
        [np.broadcast_to(e, grid.shape) for e in flow.evaluate_eta(t, grid.RHO, grid.SIGMA, truncation)]
        for t in times
    ])


def sparse_time_march(grid, times, boundary, scheme, truncation, tau_uv, *, flow_module=flow):
    """March with the Julia sparse Jacobian and check the result with the Python RHS."""
    higgs_only = boundary.ndim == 1
    count = boundary.size
    inputs = dict(rho=grid.rho, times=times, boundary=boundary.reshape(1, count),
                  couplings=np.array([flow_module.get_running_couplings(t)[:3] for t in times]))
    if higgs_only:
        eta = np.array([np.broadcast_to(flow_module.evaluate_eta(t, grid.rho, truncation),
                                        grid.rho.shape) for t in times])
        basis = np.eye(count)
        dr = np.column_stack([grid.d_drho(v, scheme) for v in basis])
        drr = np.column_stack([grid.d2_drho2(v, scheme) for v in basis])
        inputs.update(sigma=[0.], ds=[[0.]], dss=[[0.]], dr=dr, drr=drr,
                      eta_h=eta, eta_s=np.zeros_like(eta))
    else:
        eta = eta_sequence(grid, times, truncation)
        inputs.update(sigma=grid.sigma, eta_h=eta[:, 0].reshape(-1, count),
                      eta_s=eta[:, 1].reshape(-1, count), **stencil_matrices(grid, scheme))
    with TemporaryDirectory(prefix="frg-sparse-cn-") as tmp:
        case = Path(tmp)
        for name, values in inputs.items():
            np.savetxt(case/f"{name}.txt", values, fmt="%.17g")
        (case/"case.toml").write_text(f"tau_uv = {tau_uv}\n"
                                     f"finite_T = {str(flow_module.finite_T).lower()}\n"
                                     f"higgs_only = {str(higgs_only).lower()}\n"
                                     "tol = 5e-11\nmaxiter = 40\n")
        script = Path(__file__).with_name("solve.jl")
        subprocess.run(["julia", "--startup-file=no", str(script), "--march", str(case)], check=True)
        states = np.loadtxt(case/"julia_solution.txt").reshape(times.size, *boundary.shape)
    np.testing.assert_array_equal(states[0], boundary)
    if higgs_only:
        rhs = np.stack([flow_module.flow_rhs(t, u, grid, scheme=scheme, eta=e)
                        for t, u, e in zip(times, states, eta, strict=True)])
        cn = np.diff(states, axis=0) - np.diff(times)[:, None]/2 * (rhs[:-1] + rhs[1:])
    else:
        cn = cn_residual(states, grid, times, eta, scheme)
    residual = np.max(np.abs(cn))
    if not np.isfinite(residual) or residual > 1e-10:
        raise RuntimeError(f"{scheme}: Python-recomputed CN residual {residual:.3e}")
    return states, residual


def export(reference, output, schemes):
    with np.load(reference) as data:
        rho, sigma, times = (data[k] for k in ("rho", "sigma", "t"))
        temperature, truncation = float(data["T_raw"]), str(data["truncation"])
        expected_uv = data["U0"]
    tau_uv = configure_temperature(temperature, seed, flow)
    grid = grid_from_axes(rho, sigma)
    fields = grid.RHO, grid.SIGMA
    boundary = seed.u_seed(times[0], *fields)
    np.testing.assert_array_equal(boundary, expected_uv)
    eta = eta_sequence(grid, times, truncation)
    initial = np.stack([
        seed.u_seed(t, *fields, include_thermal=False)
        + (0.2 * grid.RHO + 0.1 * grid.SIGMA) * (tau_uv * np.exp(-t))**2
        for t in times[1:]
    ])
    nr, ns, nt = rho.size, sigma.size, times.size - 1
    # Smooth, nonseparable probes exercise the mixed derivative without
    # amplifying grid-scale oscillations at the one-sided boundary stencils.
    phase = 0.53 * np.arange(nt)[:, None, None]
    r, s = fields
    probe = initial + 1e-4 * np.sin(2.3*r + 0.9*s + phase) * np.cos(1.1*s - phase)
    direction = np.cos(3.7*r - 2.4*s + phase) * np.sin(2.9*s + 0.9*r - 0.7*phase)

    def flat(values):
        return values.reshape(-1, nr * ns)

    common = dict(rho=rho, sigma=sigma, times=times, boundary=flat(boundary),
                  initial=flat(initial), probe=flat(probe), direction=flat(direction),
                  eta_h=flat(eta[:, 0]), eta_s=flat(eta[:, 1]),
                  couplings=np.array([flow.get_running_couplings(t)[:3] for t in times]))
    for scheme in schemes:
        name = f"{reference.stem.removeprefix('singlet_')}_{scheme}"
        case = output / name
        case.mkdir(parents=True, exist_ok=True)
        stencils = stencil_matrices(grid, scheme)
        dr, ds, drr, dss = (stencils[name] for name in ("dr", "ds", "drr", "dss"))
        for matrix, axis, derivative in ((dr, rho, 1), (ds, sigma, 1),
                                          (drr, rho, 2), (dss, sigma, 2)):
            for power in range(3):
                factor = power if derivative == 1 else power * (power - 1)
                np.testing.assert_allclose(matrix @ axis**power,
                                           factor * axis**max(0, power - derivative), atol=1e-10)
        def residual(u):
            return cn_residual(np.concatenate((boundary[None], u)), grid, times, eta, scheme)

        def centered_difference(epsilon):
            return (residual(probe + epsilon*direction) - residual(probe - epsilon*direction)) / (2*epsilon)

        difference, half_difference = centered_difference(2e-5), centered_difference(1e-5)
        probe_jvp = (4*half_difference - difference) / 3
        arrays = dict(common, **stencils,
                      probe_residual=flat(residual(probe)), probe_jvp=flat(probe_jvp))
        for key, array in arrays.items():
            np.savetxt(case / f"{key}.txt", array, fmt="%.17e")
        metadata = dict(n_rho=nr, n_sigma=ns, n_t=nt, temperature=temperature,
                        k_ir=float(k_IR), tau_uv=tau_uv, finite_T=bool(flow.finite_T),
                        truncation=truncation, spatial_scheme=scheme, tol=1e-10,
                        maxiter=40, reference=str(reference.resolve()))
        (case / "case.toml").write_text("".join(f"{key} = {json.dumps(value)}\n" for key, value in metadata.items()))
        print(case, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reference", type=Path, nargs="+", help="saved Python benchmark NPZ files")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--schemes", nargs="+", choices=("central", "central4"), default=("central", "central4"))
    args = parser.parse_args()
    for path in args.reference:
        export(path, args.out, args.schemes)
