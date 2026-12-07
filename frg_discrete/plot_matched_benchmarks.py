"""Compute and plot the Appendix D–F discrete FRG benchmarks."""

import argparse
from functools import partial
from pathlib import Path
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.optimize import NoConvergence, newton_krylov

HERE = Path(__file__).resolve().parent
RESULTS = HERE/"results_appendix_def"
REFERENCE_N_FIELD = 41


def gauge_ring(cw, t, rho):
    bare, screened, *_ = cw.gauge_masses_bare_and_longitudinal_debye(t, rho)
    pieces = [np.maximum(e, 0)**1.5 - np.maximum(b, 0)**1.5
              for b, e in zip(bare, screened)]
    return -cw.tau_uv*np.exp(-t)*(2*pieces[0]+pieces[1]+pieces[2])/(12*np.pi)


def plot(ax, x, y, label, style, color, *, linewidth=1.6):
    ax.plot(x, y-y[0], style, color=color, label=label, lw=linewidth, ms=3.2)


def plot_frg(ax, x, y):
    # Draw the full solution and spread the markers over the field range.
    indices = np.linspace(0, x.size-1, min(x.size, REFERENCE_N_FIELD)).round().astype(int)
    ax.plot(x, y-y[0], "o-", color="#175a93", label="FRG + longitudinal gauge ring", lw=1.6, ms=3.2,
            markevery=indices.tolist())


def references(ax, x, fields, t, seed, cw):
    vacuum = cw.u_tree_rgerun(t, *fields) + cw.u_CW_zeroT(t, *fields)
    plot(ax, x, seed.u_tree_exact(t, *fields), "Tree", "--", "#222222")
    plot(ax, x, vacuum, "Running tree + CW", "-.", "#777777")
    plot(ax, x, vacuum+cw.u_thermal_finiteT_ring(t, *fields),
         "Arnold–Espinosa", ":", "#20803a", linewidth=2.2)


def time_march(grid, fields, times, u0, flow, scheme, truncation):
    """Solve each Crank–Nicolson slice with the previous slice fixed."""
    states = np.empty((times.size, *u0.shape))
    states[0] = u0
    rhs = flow.flow_rhs(times[0], u0, grid, scheme=scheme, truncation=truncation)
    max_residual = 0.
    for i, (previous, current) in enumerate(zip(times, times[1:]), start=1):
        u = states[i-1]
        dt = current-previous
        evaluate = partial(flow.flow_rhs, current, grid=grid, scheme=scheme,
                           eta=flow.evaluate_eta(current, *fields, truncation))

        def residual(v):
            return v-u-0.5*dt*(rhs+evaluate(v))

        try:
            v = newton_krylov(residual, u+dt*rhs, f_tol=1e-11, maxiter=100)
        except NoConvergence as exc:
            norm = np.max(np.abs(residual(exc.args[0])))
            raise RuntimeError(f"{scheme}: step {i} at t={current:.8f}, CN residual {norm:.3e}") from exc
        max_residual = max(max_residual, np.max(np.abs(residual(v))))
        states[i] = v
        rhs = evaluate(v)
    return states, max_residual


def draw_higgs_panel(ax, data, cw, seed, *, field_scale=None):
    rho, t = data["rho"], data["t"][-1]
    dense = np.linspace(rho[0], rho[-1], 321)
    scale = 1. if field_scale is None else field_scale
    references(ax, scale*dense, (dense,), t, seed, cw)
    corrected = data["central"][-1]+gauge_ring(cw, t, rho)
    plot_frg(ax, scale*rho, corrected)
    if field_scale is None:
        ax.set(xlabel=r"$\rho$", ylabel=r"$u(\rho)-u(0)$")
    else:
        ax.set(xlabel=r"$\rho'$", ylabel=r"$u-u(0)$")


def draw_singlet_panels(axes, data, cw, seed, *, field_scale=None, show_second_order=True,
                        higgs_first=False):
    rho, sigma, t = data["rho"], data["sigma"], data["t"][-1]
    scale = 1. if field_scale is None else field_scale
    prime = "'" if field_scale is not None else ""
    slices = (
        (rho, sigma, (0, slice(None)), rf"$\rho{prime}=10^{{-3}}$", rf"$\sigma{prime}$"),
        (sigma, rho, (slice(None), 0), rf"$\sigma{prime}=10^{{-3}}$", rf"$\rho{prime}$"),
    )
    if higgs_first:
        slices = slices[::-1]
    for ax, (fixed, x, cut, title, xlabel) in zip(axes, slices, strict=True):
        rho_fixed = cut[0] == 0
        dense = np.linspace(x[0], x[-1], 321)
        anchor = np.full_like(dense, fixed[0])
        fields = (anchor, dense) if rho_fixed else (dense, anchor)
        references(ax, scale*dense, fields, t, seed, cw)
        ring = gauge_ring(cw, t, fixed[0] if rho_fixed else x)
        if show_second_order and "central" in data:
            plot(ax, scale*x, data["central"][-1][cut]+ring, "FRG, 2nd order", "s--", "#bb5f19")
        if "central4" in data:
            plot_frg(ax, scale*x, data["central4"][-1][cut]+ring)
        ax.set(xlabel=xlabel, title=title)
    ylabel = r"$u-u(10^{-3},10^{-3})$" if field_scale is None else r"$u-u_{\rm ref}$"
    axes[0].set_ylabel(ylabel)


def draw_single(data, cw, seed, model, temperature, figure_dir, field_scale):
    if model == "higgs":
        fig, ax = plt.subplots(figsize=(5.6, 3.7), layout="constrained")
        draw_higgs_panel(ax, data, cw, seed, field_scale=field_scale)
        title = rf"Higgs only, $T={temperature:g}$ GeV"
        if field_scale is not None:
            title += rf", $k_{{\rm IR}}={float(data['k_IR']):g}$ GeV"
        ax.set_title(title)
        ax.legend(frameon=False, fontsize=9)
        stem = f"higgs_only_discrete_T{scale_label(temperature)}_matched"
    else:
        fig, axes = plt.subplots(1, 2, figsize=(8.6, 4.1))
        draw_singlet_panels(axes, data, cw, seed, field_scale=field_scale)
        if field_scale is not None:
            fig.suptitle(rf"$T={temperature:g}$ GeV, $k_{{\rm IR}}={float(data['k_IR']):g}$ GeV")
        fig.legend(*axes[0].get_legend_handles_labels(), loc="lower center", ncol=3,
                   frameon=False, fontsize=8)
        fig.subplots_adjust(bottom=.24, wspace=.3)
        stem = f"relax_benchmark_T{scale_label(temperature)}_matched"
    if field_scale is not None:
        stem += "_kIR" + scale_label(data["k_IR"])
    fig.savefig(figure_dir/f"{stem}.pdf")
    plt.close(fig)


def scale_label(value):
    return np.format_float_positional(float(value), trim="-")


def benchmark_path(directory, model, temperature, truncation, n_field, n_t, k_ir):
    stem = f"{model}_T{scale_label(temperature)}_{truncation}_n{n_field}_nt{n_t}"
    if k_ir != 150:
        stem += f"_kIR{scale_label(k_ir)}"
    return directory/f"{stem}.npz"


def draw_comparison(args, temperature, cw, seed, running):
    def draw_case(k_ir, temp, draw):
        is_reference = k_ir == 150
        n_field, n_t = (REFERENCE_N_FIELD, 80) if is_reference else (args.n_field, args.n_t)
        directory = RESULTS if is_reference and not args.julia else args.out_dir
        path = benchmark_path(directory, args.model, temp, args.truncation, n_field, n_t, k_ir)
        running.configure_ir_scale(k_ir)
        cw.set_T_raw(temp)
        with np.load(path) as data:
            if args.julia and data.get("solver") != "julia":
                raise ValueError(f"Expected a Julia marching solution in {path}")
            field_scale = None if is_reference else (k_ir/150)**2
            draw(data, field_scale)

    fig, axes = plt.subplots(2, 2, figsize=(8.6, 6.3), sharex="col", layout="constrained")
    if args.model == "higgs":
        for row, temp in enumerate((100, 200)):
            for ax, k_ir in zip(axes[row], (150, 100), strict=True):
                draw_case(k_ir, temp, lambda data, scale: draw_higgs_panel(
                    ax, data, cw, seed, field_scale=scale))
                ax.set_title(rf"$T={temp}$ GeV, $k_{{\rm IR}}={k_ir}$ GeV")
        stem = "higgs_only_discrete_matched"
    else:
        for panels, k_ir in zip(axes, (150, 100), strict=True):
            draw_case(k_ir, temperature, lambda data, scale: draw_singlet_panels(
                panels, data, cw, seed, field_scale=scale, show_second_order=False,
                higgs_first=True))
            for ax in panels:
                ax.set_title(rf"$k_{{\rm IR}}={k_ir}$ GeV, {ax.get_title()}")
        fig.suptitle(rf"Higgs–singlet, $T={temperature:g}$ GeV")
        stem = f"relax_benchmark_T{scale_label(temperature)}_matched"
    for ax in axes[0]:
        ax.tick_params(labelbottom=True)
    fig.legend(*axes[0, 0].get_legend_handles_labels(), loc="outside lower center", ncol=3,
               frameon=False, fontsize=9)
    path = args.figure_dir/f"{stem}_kIR150_kIR100.pdf"
    fig.savefig(path)
    plt.close(fig)
    print(f"Saved to {path}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", choices=("higgs", "singlet"))
    parser.add_argument("--temperature", type=float)
    parser.add_argument("--k-ir", type=float, default=150.,
                        help="FRG endpoint in GeV with the reference UV inputs held fixed")
    parser.add_argument("--n-field", type=int)
    parser.add_argument("--n-t", type=int)
    parser.add_argument("--out-dir", type=Path)
    parser.add_argument("--julia", action="store_true",
                        help="use Julia for all CN steps and read Julia results in comparison plots")
    parser.add_argument("--figure-dir", type=Path,
                        help="also draw the curves in this directory")
    parser.add_argument("--compare", action="store_true",
                        help="draw a four-panel comparison from saved 150 and 100 GeV results")
    parser.add_argument("--truncation", choices=("lpa", "lpa-prime"), default="lpa-prime")
    args = parser.parse_args()
    if args.out_dir is None:
        args.out_dir = RESULTS/"julia_march" if args.julia else RESULTS
    extended = args.k_ir != 150
    if args.n_field is None:
        args.n_field = 91 if extended else 21
    if args.n_t is None:
        args.n_t = 97 if extended else 40
    if args.n_field < 5 or args.n_t < 1:
        parser.error("require at least five field points and one time step")
    if args.compare and (args.k_ir != 100 or args.figure_dir is None):
        parser.error("--compare requires --k-ir 100 and --figure-dir")
    higgs = args.model == "higgs"
    temperature = args.temperature if args.temperature is not None else (200 if higgs else 100)
    sys.path.insert(0, str(HERE/("frg_higgs_only" if higgs else "frg_discrete4_main")))
    import _pathsetup  # noqa: F401
    import cw_thermal as cw
    from frg_options import configure_temperature
    from perturbation.config_params import k_IR, t_range

    k_uv = k_IR*np.exp(-t_range)
    if not np.isfinite(args.k_ir) or not 0 < args.k_ir < k_uv:
        parser.error(f"--k-ir must be finite and between 0 and {k_uv:.6f} GeV")
    if not np.isfinite(temperature) or temperature < 0:
        parser.error("--temperature must be finite and nonnegative")
    t_end = t_range if not extended else np.log(args.k_ir/k_uv)
    field_range_scale = (k_IR/args.k_ir)**2
    field_max = 1.75*field_range_scale
    field_min = .001*field_range_scale

    if higgs:
        import flow_equation_higgs_only as flow
        import running_couplings_higgs_only as running
        import seed_potential_higgs_only as seed
        from grid_fd_higgs_only import Grid1D
        grid = Grid1D(field_max, args.n_field)
        fields, schemes = (grid.RHO,), ("central",)
    else:
        import flow_equation as flow
        import running_couplings as running
        import seed_potential as seed
        from grid_fd import Grid2D
        grid = Grid2D(field_max, field_max, args.n_field, args.n_field,
                      rho_min=field_min, sigma_min=field_min)
        fields = grid.RHO, grid.SIGMA
        schemes = ("central4",) if extended else ("central", "central4")

    if args.compare:
        args.figure_dir.mkdir(parents=True, exist_ok=True)
        draw_comparison(args, temperature, cw, seed, running)
        return

    running.configure_ir_scale(min(args.k_ir, k_IR))
    tau_uv = configure_temperature(temperature, seed, flow)
    cw.set_T_raw(temperature)
    u0 = seed.u_seed(0., *fields)
    times = np.linspace(0., t_end, args.n_t+1)
    use_julia = args.julia or (extended and not higgs)
    data = dict(t=times, rho=grid.rho, U0=u0, T_raw=temperature, truncation=args.truncation,
                k_IR=args.k_ir, k_UV=k_uv, tau_uv=tau_uv,
                solver="julia" if use_julia else "scipy")
    if not higgs:
        data["sigma"] = grid.sigma
    for scheme in schemes:
        if use_julia:
            from frg_discrete4_main.sciml.prepare_case import sparse_time_march

            states, residual = sparse_time_march(grid, times, u0, scheme, args.truncation, tau_uv,
                                                 flow_module=flow)
        else:
            states, residual = time_march(grid, fields, times, u0, flow, scheme, args.truncation)
        data[scheme] = states
        data[f"{scheme}_max_residual"] = residual
        print(f"{scheme}: max CN residual {residual:.3e}", flush=True)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    path = benchmark_path(args.out_dir, args.model, temperature, args.truncation,
                          args.n_field, args.n_t, args.k_ir)
    np.savez_compressed(path, **data)
    print(f"Saved to {path}")
    if args.figure_dir:
        args.figure_dir.mkdir(parents=True, exist_ok=True)
        scale = 1/field_range_scale if extended else None
        draw_single(data, cw, seed, args.model, temperature, args.figure_dir, scale)


if __name__ == "__main__":
    main()
