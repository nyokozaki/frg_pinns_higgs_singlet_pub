"""Render the T=100 GeV bounce-path comparison from Litim model weights.

Run with CosmoTransitions installed and use --potential-out to also plot the
two-field potential.
"""

import argparse
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from cosmoTransitions.pathDeformation import fullTunneling
from scipy.integrate import simpson, solve_bvp
from scipy.interpolate import CubicSpline, RectBivariateSpline
from scipy.optimize import minimize_scalar

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
MODELS = HERE / "data_UV_2D_litim_T100.0_lpa-prime_3x3"


def load_pinn_grid(data_dir, n_points):
    # The training and perturbative-reference modules have different top-level
    # running_couplings and perturbation modules. Evaluate them in separate processes.
    with TemporaryDirectory() as directory:
        grid_file = Path(directory) / "grid.npz"
        subprocess.run(
            [sys.executable, "-c", """
import sys
import numpy as np
import hyperparams
hyperparams.device = "cpu"
from show_UV2D import LitimMatching, stitched_grid_matched_2d
data_dir, output, resolution = sys.argv[1:]
matching = LitimMatching.load(data_dir)
if matching is None or (matching.temperature, matching.k_ir, matching.truncation) != (100., 150., "lpa-prime"):
    raise ValueError(f"Unexpected Litim model settings: {matching}")
t = matching.t_ir
rho, sigma, _, u, _ = stitched_grid_matched_2d(t, n_points=int(resolution), data_dir=data_dir)
np.savez(output, rho=rho[:, 0], sigma=sigma[0, :], u=u, t=t, k=matching.k_ir,
         blocks=(matching.n_rho_blocks, matching.n_sigma_blocks))
""", str(data_dir.resolve()), str(grid_file), str(n_points)],
            cwd=HERE, check=True,
        )
        with np.load(grid_file) as grid:
            return (grid["rho"], grid["sigma"], grid["u"], grid["t"].item(),
                    grid["k"].item(), tuple(grid["blocks"]))


def resample_arclength(path, count):
    """Sample the path uniformly to resolve the potential near the vacua."""
    distance = np.concatenate(([0.], np.cumsum(np.linalg.norm(np.diff(path, axis=0), axis=1))))
    sample = np.linspace(0., distance[-1], count)
    points = [np.interp(sample, distance, axis) for axis in path.T]
    return np.column_stack(points), sample / distance[-1]


def refine_radial_profile(seed, false_vacuum, V, gradient, k):
    """Solve the coupled O(3) equations in x = k R and fields scaled by k."""
    radius = k * seed.profile1D.R
    fields = seed.Phi / k
    if radius[0] > 0:
        radius = np.r_[0., radius]
        fields = np.vstack([fields[0], fields])
    false_fields = false_vacuum / k

    def force(fields):
        return gradient(k * fields) / k**3

    # Match the decaying linearized O(3) solution at the outer boundary.
    offset = 1e-5 * np.eye(2)
    mass_sq, axes = np.linalg.eigh((force(false_fields + offset) - force(false_fields - offset)) / 2e-5)
    if np.any(mass_sq <= 0):
        raise ValueError("The false vacuum must be a local minimum.")
    outer_radius = radius[-1] + 8 / np.sqrt(mass_sq.min())
    damping = (axes * (np.sqrt(mass_sq) + 1 / outer_radius)) @ axes.T
    mesh = np.union1d(radius, np.linspace(0, outer_radius, 360))
    spline = CubicSpline(radius, fields, bc_type=((1, [0., 0.]), "natural"))
    inside = np.minimum(mesh, radius[-1])
    guess = spline(inside)
    velocity = spline(inside, 1)
    guess[mesh > radius[-1]] = false_fields
    velocity[mesh > radius[-1]] = 0.

    def flow(_, y):
        return np.vstack((y[2:], force(y[:2].T).T))

    def boundaries(center, outer):
        return np.r_[center[2:], outer[2:] + damping @ (outer[:2] - false_fields)]

    solution = solve_bvp(
        flow, boundaries, mesh, np.vstack((guess.T, velocity.T)),
        S=np.diag([0., 0., -2., -2.]), tol=2e-6, bc_tol=1e-8, max_nodes=16000,
    )
    if not solution.success:
        raise RuntimeError(f"Coupled bounce equations: {solution.message}")

    x = np.linspace(0, outer_radius, 5000)
    y = solution.sol(x)
    path = k * y[:2].T
    if V(path[0]) >= V(false_vacuum) or np.linalg.norm(y[:2, -1] - false_fields) > 1e-5:
        raise RuntimeError("The radial profile does not connect the bubble interior to the false vacuum.")
    kinetic = simpson(0.5 * np.sum(y[2:]**2, axis=0) * x**2, x=x)
    potential = simpson((V(path) - V(false_vacuum)) / k**4 * x**2, x=x)
    action = 4 * np.pi * k * (kinetic + potential)
    virial_error = abs(kinetic + 3*potential) / kinetic if kinetic > 0 else np.inf
    if not np.isfinite(action) or action <= 0 or not virial_error <= 1e-4:
        raise RuntimeError("The radial solution failed the action or virial check.")
    print(f"Radial BVP maximum relative RMS residual: {solution.rms_residuals.max():.3g}, "
          f"relative virial error: {virial_error:.3g}")
    return path, action


def bounce_curve(rho, sigma, values, k, *, evaluate=None, refine=False):
    spline = RectBivariateSpline(rho, sigma, values)

    def invariants(fields):
        return np.moveaxis(np.asarray(fields)**2 / (2 * k**2), -1, 0)

    def V(fields):
        return k**4 * spline.ev(*invariants(fields))

    def gradient(fields):
        r, s = invariants(fields)
        slopes = np.stack([spline.ev(r, s, dx=1), spline.ev(r, s, dy=1)], axis=-1)
        return k**2 * np.asarray(fields) * slopes

    vacua = np.zeros((2, 2))
    for i, axis in enumerate((rho, sigma)):
        fields = k * np.sqrt(2 * axis)
        sampled = np.zeros((len(axis), 2))
        sampled[:, i] = fields
        index = np.argmin(V(sampled))
        if not 0 < index < len(fields) - 1:
            raise ValueError("Axis minimum lies on the boundary of the trained domain.")
        direction = np.eye(2)[i]
        minimum = minimize_scalar(
            lambda x: V(x * direction),
            bounds=(fields[index - 1], fields[index + 1]), method="bounded",
        )
        vacua[i, i] = minimum.x
        r, s = invariants(vacua[i])
        curvature = k**2 * spline.ev(r, s, dx=i, dy=1-i)
        if not minimum.success or curvature <= 0:
            raise ValueError("Axis vacuum is not a local minimum.")
    ew, singlet = vacua
    if V(ew) >= V(singlet):
        raise ValueError("Expected the electroweak vacuum to be deeper.")

    result = fullTunneling(vacua, V, gradient, maxiter=30)
    if refine:
        profile, action = refine_radial_profile(result, singlet, V, gradient, k)
    else:
        if not (np.isfinite(result.action) and result.action > 0 and result.fRatio < 0.1):
            raise RuntimeError(f"Path deformation did not converge: fRatio={result.fRatio:g}")
        profile, action = result.Phi, result.action
    # The bounce profile starts at the bubble center. Close its field-space
    # trajectory onto the two vacua as in the published figure.
    path, ell = resample_arclength(np.vstack([singlet, profile[::-1], ew]), 1201)
    r, s = invariants(path)
    if r.max() > rho[-1] or s.max() > sigma[-1]:
        raise RuntimeError("Bounce path leaves the potential grid.")
    potential = spline.ev(r, s)
    if evaluate is not None:
        direct = evaluate(r, s)
        error = np.max(np.abs(direct - potential))
        if error > 1e-4:
            raise RuntimeError(f"Potential interpolation error along path: {error:g}")
        print(f"Maximum interpolation error along path: {error:.3g}")
        potential = direct
    barrier = potential.max() - potential[0]
    if barrier <= 0:
        raise RuntimeError("The path has no barrier above the singlet vacuum.")
    print(f"h_EW={ew[0]:.4f} GeV, s_singlet={singlet[1]:.4f} GeV, "
          f"barrier={barrier:.8f}, S3/T={action / 100.:.4f}")
    return ell, potential


def draw_potential(rho, sigma, potential, blocks, output):
    fig, ax = plt.subplots(figsize=(4.75, 4.05), layout="constrained")
    levels = [-0.25, -0.2, -0.15, -0.1, -0.06, -0.03, 0, 0.06, 0.15, 0.3, 0.6, 1.2, 2.4, 3.6]
    filled = ax.contourf(rho, sigma, potential.T, levels=levels, cmap="viridis", extend="both")
    ax.contour(rho, sigma, potential.T, levels=[-0.2, -0.1, -0.03, 0, 0.15, 0.6, 2.4],
               colors="white", linewidths=0.45, alpha=0.75)
    for boundary in np.linspace(rho[0], rho[-1], blocks[0] + 1)[1:-1]:
        ax.axvline(boundary, color="white", ls=":", lw=0.7, alpha=0.7)
    for boundary in np.linspace(sigma[0], sigma[-1], blocks[1] + 1)[1:-1]:
        ax.axhline(boundary, color="white", ls=":", lw=0.7, alpha=0.7)
    ticks = [0, 0.5, 1, 1.5, 1.75]
    ax.set(xlabel=r"$\rho$", ylabel=r"$\sigma$", aspect="equal", xticks=ticks, yticks=ticks)
    fig.colorbar(filled, ax=ax, label=r"$u-u(0,0)$", ticks=[-0.2, -0.1, 0, 0.15, 0.6, 2.4])
    fig.savefig(output)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--n-points", type=int, default=107, help="grid samples per field block")
    parser.add_argument("--data-dir", "--model-dir", type=Path, default=MODELS,
                        help="trained T=100 GeV model directory")
    parser.add_argument("--out", type=Path, default=ROOT / "figures/pinn_bounce_T100_litim_kIR150.pdf")
    parser.add_argument("--potential-out", type=Path, help="also save the two-field potential PDF to this path")
    args = parser.parse_args()
    rho, sigma, pinn, t, k, blocks = load_pinn_grid(args.data_dir, args.n_points)

    sys.path[:0] = [str(ROOT / "frg_discrete/frg_discrete4_main"), str(ROOT)]
    import cw_thermal as cw
    from frg_discrete.plot_matched_benchmarks import gauge_ring

    cw.set_T_raw(100.)
    ring = gauge_ring(cw, t, rho)
    corrected = pinn + (ring - ring[0])[:, None]

    def reference(r, s):
        return (cw.u_tree_rgerun(t, r, s) + cw.u_CW_zeroT(t, r, s)
                + cw.u_thermal_finiteT_ring(t, r, s))

    origin = reference(0., 0.)

    def reference_subtracted(r, s):
        return reference(r, s) - origin

    print("PINN + longitudinal gauge ring")
    nn_curve = bounce_curve(rho, sigma, corrected, k, refine=True)
    print("Arnold–Espinosa reference")
    # Chunk the thermal quadrature to limit memory use at finer resolutions.
    ref_grid = np.concatenate([
        reference_subtracted(rows[:, None], sigma[None, :])
        for rows in np.array_split(rho, 12)
    ])
    ref_curve = bounce_curve(rho, sigma, ref_grid, k, evaluate=reference_subtracted)

    with plt.rc_context({
        "font.family": "serif", "mathtext.fontset": "cm", "font.size": 10,
        "axes.spines.top": False, "axes.spines.right": False, "pdf.fonttype": 42,
    }):
        if args.potential_out is not None:
            args.potential_out.parent.mkdir(parents=True, exist_ok=True)
            draw_potential(rho, sigma, corrected, blocks, args.potential_out)
        fig, ax = plt.subplots(figsize=(4.75, 3.25), layout="constrained")
        ax.plot(*nn_curve, color="#008a9b", ls=(0, (2.8, 1.4)), lw=1.7,
                label="PINN + longitudinal gauge ring")
        ax.plot(*ref_curve, color="#23823b", ls=":", lw=2.,
                label="Arnold–Espinosa")
        ax.set(xlim=(0, 1), xlabel=r"Normalized path length $\ell$",
               ylabel=r"$u-u(0,0)$")
        ax.grid(axis="y", color="0.92", lw=0.6)
        ax.legend(frameon=False, fontsize=9, loc="lower left")
        args.out.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(args.out)
        plt.close(fig)


if __name__ == "__main__":
    main()
