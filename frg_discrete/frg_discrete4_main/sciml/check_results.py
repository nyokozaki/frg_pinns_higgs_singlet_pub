"""Compare Julia trajectories to the saved Python Higgs–singlet benchmarks."""

import argparse
import json
from pathlib import Path
import sys
import tomllib

import numpy as np

from prepare_case import cn_residual, configure_temperature, flow, grid_from_axes, seed


def max_abs(values):
    return float(np.max(np.abs(values)))


def compare(case, output):
    cfg = tomllib.loads((case / "case.toml").read_text())
    stats = tomllib.loads((case / "julia_stats.toml").read_text())
    scheme = cfg["spatial_scheme"]
    with np.load(cfg["reference"]) as reference:
        rho, sigma, times = (reference[key] for key in ("rho", "sigma", "t"))
        expected = reference[scheme]
        python_residual = float(reference[f"{scheme}_max_residual"])
    grid = grid_from_axes(rho, sigma)
    tau_uv = configure_temperature(cfg["temperature"], seed, flow)
    if tau_uv != cfg["tau_uv"] or flow.finite_T != cfg["finite_T"]:
        raise ValueError(f"Flow configuration changed since export of {case.name}")
    boundary = np.loadtxt(case / "boundary.txt").reshape(grid.shape)
    np.testing.assert_array_equal(boundary, seed.u_seed(times[0], grid.RHO, grid.SIGMA))
    np.testing.assert_array_equal(boundary, expected[0])
    np.testing.assert_array_equal(np.loadtxt(case / "times.txt"), times)
    shape = (times.size, *grid.shape)
    eta = np.stack([np.loadtxt(case / f"eta_{field}.txt").reshape(shape) for field in ("h", "s")], axis=1)
    recomputed_eta = np.array([
        [np.broadcast_to(component, grid.shape) for component in
         flow.evaluate_eta(t, grid.RHO, grid.SIGMA, cfg["truncation"])] for t in times
    ])
    np.testing.assert_array_equal(eta, recomputed_eta)
    if cfg["truncation"] == "lpa":
        np.testing.assert_array_equal(eta, 0.)
    julia = np.concatenate((boundary[None], np.loadtxt(case / "julia_solution.txt").reshape(expected[1:].shape)))
    residual = max_abs(cn_residual(julia, grid, times, eta, scheme))
    np.testing.assert_allclose(residual, stats["residual_inf"], atol=1e-11, rtol=0)
    if stats["status"] == "Success" and residual > cfg["tol"]:
        raise ValueError(f"Python-recomputed CN residual exceeds tolerance for {case.name}")
    delta = julia - expected
    difference = delta[-1] - delta[-1, 0, 0]
    details = dict(configuration=cfg, julia=stats,
                   python_saved_residual_inf=python_residual,
                   python_reevaluated_julia_residual_inf=residual,
                   uv_difference_inf=max_abs(delta[0]), all_states_difference_inf=max_abs(delta),
                   ir_normalized_difference_inf=max_abs(difference),
                   ir_rho_cut_difference_inf=max_abs(difference[:, 0]),
                   ir_sigma_cut_difference_inf=max_abs(difference[0, :]))
    np.savez_compressed(output / f"{case.name}.npz", rho=rho, sigma=sigma, t=times,
                        julia=julia, python=expected)
    return details, (rho, sigma, times[-1], julia[-1], expected[-1], difference)


def plot_cases(cases, output, *, truncation, n_field, n_t, stem):
    selected = {}
    for temperature in (100, 200):
        for scheme in ("central4", "central"):
            case = cases.get(f"T{temperature}_{truncation}_n{n_field}_nt{n_t}_{scheme}")
            if case and case[0]["julia"]["status"] == "Success":
                selected[temperature] = case
                break
    if not selected:
        return

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import cw_thermal as cw

    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    from plot_matched_benchmarks import gauge_ring, references

    fig, axes = plt.subplots(len(selected), 3, squeeze=False, figsize=(12, 3.2*len(selected)+.65),
                             gridspec_kw={"width_ratios": [1, 1, 1.13]})
    for (temperature, (details, arrays)), (sigma_ax, rho_ax, map_ax) in zip(selected.items(), axes, strict=True):
        configure_temperature(temperature, seed, flow)
        cw.set_T_raw(temperature)
        rho, sigma, time, julia, python, delta = arrays
        correction = gauge_ring(cw, time, rho)[:, None]
        julia, python = julia + correction, python + correction
        for ax, x, cut, fixed, label in (
            (sigma_ax, sigma, (0, slice(None)), rho[0], r"$\sigma$"),
            (rho_ax, rho, (slice(None), 0), sigma[0], r"$\rho$"),
        ):
            dense = np.linspace(x[0], x[-1], 321)
            anchor = np.full_like(dense, fixed)
            fields = (anchor, dense) if ax is sigma_ax else (dense, anchor)
            references(ax, dense, fields, time, seed, cw)
            ax.plot(x, python[cut]-python[0, 0], color="#175a93", label="Python FRG")
            ax.plot(x, julia[cut]-julia[0, 0], "o", color="#bd4d18", mfc="none", ms=3.4, label="Julia FRG")
            ax.set_xlabel(label)
            ax.grid(alpha=.18)
        sigma_ax.set(ylabel=r"$u-u(10^{-3},10^{-3})$", title=rf"{temperature} GeV, $\rho=10^{{-3}}$")
        rho_ax.set_title(rf"{temperature} GeV, $\sigma=10^{{-3}}$")
        limit = max(max_abs(delta), np.finfo(float).eps)
        image = map_ax.pcolormesh(rho, sigma, delta.T, cmap="RdBu_r", vmin=-limit, vmax=limit, shading="auto")
        order = 4 if details["configuration"]["spatial_scheme"] == "central4" else 2
        map_ax.set(xlabel=r"$\rho$", ylabel=r"$\sigma$", title=f"Julia − Python, order {order}")
        fig.colorbar(image, ax=map_ax, format="%.1e")
    handles, labels = axes[0, 0].get_legend_handles_labels()
    labels[-2:] = ["Python FRG + gauge ring", "Julia FRG + gauge ring"]
    fig.legend(handles, labels, loc="lower center", ncol=5, frameon=False)
    mode = "LPA′" if truncation == "lpa-prime" else "LPA"
    fig.suptitle(f"Higgs–singlet IR potential · Litim {mode} · {n_field} × {n_field} field points, {n_t} RG steps")
    fig.tight_layout(rect=(0, .07, 1, .96))
    fig.savefig(output / f"{stem}.png", dpi=180)
    fig.savefig(output / f"{stem}.pdf")
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("case", type=Path, nargs="+")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    cases = {case.name: compare(case, args.out) for case in args.case}
    summary = {name: details for name, (details, _) in cases.items()}
    (args.out / "comparison.json").write_text(json.dumps(summary, indent=2) + "\n")
    for name, details in summary.items():
        print(name, details["julia"]["status"],
              *(f"{details[key]:.3e}" for key in ("python_reevaluated_julia_residual_inf",
                  "all_states_difference_inf", "ir_normalized_difference_inf")))
    plot_cases(cases, args.out, truncation="lpa-prime", n_field=41, n_t=80, stem="ir_comparison")
    plot_cases(cases, args.out, truncation="lpa", n_field=21, n_t=40, stem="ir_comparison_lpa")
