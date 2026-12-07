"""Run and compare a tensor-product Chebyshev discretization of the matched FRG."""
import argparse
import json
from pathlib import Path
import subprocess
import tomllib

import numpy as np
from numpy.polynomial import chebyshev as cheb
from numpy.polynomial.polynomial import polyvander
from scipy.interpolate import BarycentricInterpolator

from prepare_case import configure_temperature, flow, seed
import running_couplings as running

HERE = Path(__file__).resolve().parent
RESULTS = HERE.parents[1] / "results_appendix_def"
REFERENCE = RESULTS/"julia_march"/"singlet_T100_lpa-prime_n41_nt80.npz"
ORDER = 3


def field_operators(lower, upper, count):
    x = -np.cos(np.pi*np.arange(count)/(count-1))
    points = lower + (upper-lower)*(x+1)/2
    basis = np.eye(count)
    vander = cheb.chebvander(x, count-1)
    operators = []
    for derivative in (1, 2):
        dbasis = cheb.chebder(basis, m=derivative, scl=2/(upper-lower), axis=0)
        values = cheb.chebval(x, dbasis).T
        op = np.linalg.solve(vander.T, values.T).T
        for degree in range(4):
            expected = (np.prod(np.arange(degree-derivative+1, degree+1))
                        * points**(degree-derivative) if degree >= derivative else 0.)
            np.testing.assert_allclose(op @ points**degree, expected, atol=1e-9, rtol=0.)
        operators.append(op)
    return points, *operators


def radau():
    nodes = np.sort((1+np.cos(2*np.pi*np.arange(ORDER)/(2*ORDER-1)))/2)
    powers = np.arange(1, ORDER+1)
    integrals = nodes[:,None]**powers/powers
    vander = polyvander(nodes, ORDER-1)
    weights = np.linalg.solve(vander.T, integrals.T).T
    np.testing.assert_allclose(weights @ vander, integrals, atol=1e-14, rtol=0.)
    return nodes, weights


def export(directory, reference, count, slabs):
    temperature = float(reference["T_raw"])
    truncation = str(reference["truncation"])
    running.configure_ir_scale(float(reference["k_IR"]))
    tau_uv = configure_temperature(temperature, seed, flow)
    rho, dr, drr = field_operators(*reference["rho"][[0,-1]], count)
    sigma, ds, dss = field_operators(*reference["sigma"][[0,-1]], count)
    r, s = np.meshgrid(rho, sigma, indexing="ij")
    knots = np.linspace(*reference["t"][[0,-1]], slabs+1)
    nodes, quadrature = radau()
    times = np.r_[knots[0], (knots[:-1,None]+np.diff(knots)[:,None]*nodes).ravel()]
    times[ORDER::ORDER] = knots[1:]
    boundary = seed.u_seed(times[0], r, s)
    eta = np.array([[np.broadcast_to(e, r.shape) for e in flow.evaluate_eta(t, r, s, truncation)]
                    for t in times])
    arrays = dict(rho=rho, sigma=sigma, times=times, dr=dr, drr=drr, ds=ds, dss=dss,
                  nodes=nodes, quadrature=quadrature, boundary=boundary.ravel(),
                  eta_h=eta[:,0].reshape(len(times), -1), eta_s=eta[:,1].reshape(len(times), -1),
                  couplings=np.array([flow.get_running_couplings(t)[:3] for t in times]))
    directory.mkdir(parents=True, exist_ok=True)
    for name, data in arrays.items():
        np.savetxt(directory/f"{name}.txt", data, fmt="%.17g")
    (directory/"case.toml").write_text(f"tau_uv = {tau_uv}\n"
                                      f"finite_T = {str(flow.finite_T).lower()}\n"
                                      "tol = 5e-13\nmaxiter = 40\n")
    return arrays, eta


def check(directory, reference, slabs, inputs, eta):
    times = inputs["times"]
    r, s = np.meshgrid(inputs["rho"], inputs["sigma"], indexing="ij")
    states = np.loadtxt(directory/"spectral_solution.txt").reshape(times.size, *r.shape)
    stats = tomllib.loads((directory/"spectral_stats.toml").read_text())
    np.testing.assert_array_equal(states[0].ravel(), inputs["boundary"])
    for i, j in ((0,0), (0,-1), (-1,0), (-1,-1)):
        np.testing.assert_array_equal(states[0,i,j], reference["U0"][i,j])
    dr, drr, ds, dss = (inputs[name] for name in ("dr","drr","ds","dss"))
    rhs = []
    for t, u, (eh, es) in zip(times, states, eta, strict=True):
        ur, us = dr @ u, u @ ds.T
        loop = flow._rloop_from_derivs(t, r, s, ur, us, drr @ u, u @ dss.T, ur @ ds.T)
        rhs.append(-4*u+(2+eh)*r*ur+(2+es)*s*us+loop)
    rhs = np.array(rhs[1:]).reshape(slabs,ORDER,*r.shape)
    knots = times[::ORDER]
    delta = states[1:].reshape(slabs,ORDER,*r.shape)-states[::ORDER][:-1,None]
    integrated = np.diff(knots)[:,None,None,None] * np.einsum("ij,sjkl->sikl", inputs["quadrature"], rhs)
    residual = float(np.max(np.abs(delta-integrated)))
    assert np.isfinite(residual) and residual < 1e-10
    stats["python_residual_inf"] = residual
    rx = BarycentricInterpolator(inputs["rho"], np.eye(r.shape[0]))(reference["rho"])
    sx = BarycentricInterpolator(inputs["sigma"], np.eye(s.shape[1]))(reference["sigma"])
    target_t = reference["t"]
    indices = np.clip(np.searchsorted(-knots, -target_t, side="right")-1, 0, slabs-1)
    along_t = np.empty((len(target_t), *r.shape))
    for slab in np.unique(indices):
        selected = indices == slab
        offset = slab*ORDER
        pos = (target_t[selected]-knots[slab])/(knots[slab+1]-knots[slab])
        polynomial = BarycentricInterpolator(
            np.r_[0., inputs["nodes"]], states[offset:offset+ORDER+1], axis=0)
        along_t[selected] = polynomial(pos)
    sampled = rx @ along_t @ sx.T
    stats["uv_difference_inf"] = float(np.max(np.abs(sampled[0]-reference["U0"])))
    for stencil in ("central", "central4"):
        if stencil in reference:
            error = sampled-reference[stencil]
            stats[f"{stencil}_trajectory_inf"] = float(np.max(np.abs(error)))
            stats[f"{stencil}_ir_inf"] = float(np.max(np.abs(error[-1]-error[-1,0,0])))
    np.savez_compressed(directory/"comparison.npz", spectral=sampled, t=target_t,
                        rho=reference["rho"], sigma=reference["sigma"])
    (directory/"comparison.json").write_text(json.dumps(stats, indent=2)+"\n")
    print(directory.name, json.dumps(stats), flush=True)


def plot_comparison(directory, reference, output):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    with np.load(directory/"comparison.npz") as data:
        for axis in ("t", "rho", "sigma"):
            np.testing.assert_array_equal(data[axis], reference[axis])
        spectral = data["spectral"][-1]
    cn = reference["central4"][-1]
    spectral, cn = spectral-spectral[0,0], cn-cn[0,0]
    fig, axes = plt.subplots(2, 2, figsize=(7.4, 4.2), sharex="col",
                             height_ratios=(2, 1), layout="constrained")
    cuts = ((0, slice(None)), (slice(None), 0))
    titles = (r"Singlet cut at $\rho=10^{-3}$", r"Higgs cut at $\sigma=10^{-3}$")
    for col, (axis, cut, title) in enumerate(zip(("sigma", "rho"), cuts, titles, strict=True)):
        field = reference[axis]
        potential, difference = axes[:,col]
        potential.plot(field, cn[cut], color="#164e79", label="Fourth-order CN")
        potential.plot(field[::4], spectral[cut][::4], "o", ms=4.1, mfc="none",
                       color="#a94c24", label="Chebyshev")
        potential.set_title(title)
        difference.axhline(0, color="#555555", lw=.7)
        difference.plot(field, 1e3*(spectral-cn)[cut], color="#a94c24")
        difference.set_xlabel(rf"$\{axis}$")
        for panel in (potential, difference):
            panel.grid(alpha=.2)
    axes[0,0].set_ylabel(r"$u-u_{\rm ref}$")
    axes[1,0].set_ylabel(r"$10^3\,\Delta u$")
    axes[0,0].legend(frameon=False, fontsize=9)
    fig.savefig(output)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference", type=Path, default=REFERENCE)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--case", nargs=2, type=int, action="append", default=[],
                        metavar=("N_FIELD", "N_SLABS"))
    parser.add_argument("--plot-case", nargs=2, type=int, metavar=("N_FIELD", "N_SLABS"))
    parser.add_argument("--figure", type=Path)
    args = parser.parse_args()
    if bool(args.plot_case) != bool(args.figure) or not (args.case or args.figure):
        parser.error("provide --case or both --plot-case and --figure")
    if any(count < 4 or slabs < 1 for count, slabs in args.case):
        parser.error("require at least four field nodes and one time interval")
    with np.load(args.reference) as data:
        reference = dict(data)
    cases = []
    for count, slabs in args.case:
        directory = args.out/f"n{count}_slabs{slabs}"
        cases.append((directory, slabs, *export(directory, reference, count, slabs)))
    if cases:
        subprocess.run(["julia", "--startup-file=no", "-O1", str(HERE/"spectral.jl"),
                        *(str(case[0]) for case in cases)], check=True)
    for directory, slabs, inputs, eta in cases:
        check(directory, reference, slabs, inputs, eta)
    if args.figure:
        count, slabs = args.plot_case
        plot_comparison(args.out/f"n{count}_slabs{slabs}", reference, args.figure)


if __name__ == "__main__":
    main()
