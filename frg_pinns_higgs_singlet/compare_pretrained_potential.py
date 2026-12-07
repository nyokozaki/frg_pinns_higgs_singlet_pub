"""Compare the stitched PINN potential with its finite-k perturbative teacher."""

import argparse
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
import numpy as np

from litim_matching import LitimMatching, perturbative_spline
from running_couplings import K_UV
import show_UV2D


def plot_comparison(pdf, rho, sigma, prediction, teacher, error, *, t, k, temperature):
    fig, axes = plt.subplot_mosaic([["rho", "sigma"], ["error", "error"]],
                                   figsize=(9, 7), layout="constrained")
    fig.suptitle(f"$T={temperature:g}$ GeV, $k={k:.1f}$ GeV, $t={t:.3f}$")
    cuts = (
        ("rho", rho[:, 0], (slice(None), 0), r"$\rho$ at $\sigma=0$"),
        ("sigma", sigma[0, :], (0, slice(None)), r"$\sigma$ at $\rho=0$"),
    )
    for key, field, cut, label in cuts:
        ax = axes[key]
        ax.plot(field, teacher[cut], color="black", label="Perturbative teacher")
        ax.plot(field, prediction[cut], "--", color="tab:red", label="PINN")
        ax.set(xlabel=label, ylabel=r"$u-u(0,0)$")
    axes["rho"].legend()

    ax = axes["error"]
    scale = max(float(np.max(np.abs(error))), np.finfo(float).eps)
    mesh = ax.pcolormesh(rho, sigma, error, cmap="RdBu_r", vmin=-scale, vmax=scale,
                         shading="auto", rasterized=True)
    ax.set(xlabel=r"$\rho$", ylabel=r"$\sigma$", title=r"$\Delta u_{\mathrm{PINN}}-\Delta u_{\mathrm{teacher}}$",
           aspect="equal")
    fig.colorbar(mesh, ax=ax)
    pdf.savefig(fig)
    plt.close(fig)


def compare(data_dir, matching):
    pdf_path = data_dir / "perturbative_potential_fit.pdf"
    csv_path = data_dir / "perturbative_potential_errors.csv"
    # The odd multiples of t_IR/64 lie between the pretraining time nodes.
    times = matching.t_ir * np.array([0, 15, 32, 47, 64])/64
    with PdfPages(pdf_path) as pdf, csv_path.open("w", newline="") as stream:
        rows = csv.writer(stream)
        rows.writerow(("t", "k_GeV", "potential_rmse", "potential_max_abs_error", "rmse_pct_teacher_range"))
        for t in times:
            k = K_UV*np.exp(t)
            rho, sigma, _, prediction, _ = show_UV2D.stitched_grid_matched_2d(t, data_dir=data_dir)
            reference = perturbative_spline(t, matching)
            teacher = reference.ev(rho, sigma) - reference.ev(0.0, 0.0)
            error = prediction - teacher
            rmse = np.sqrt(np.mean(error**2))
            max_error = np.max(np.abs(error))
            pct = 100*rmse/np.ptp(teacher)
            rows.writerow((t, k, rmse, max_error, pct))
            print(f"t={t:.5f}, k={k:.2f} GeV: potential RMSE={rmse:.4e}, "
                  f"max abs error={max_error:.4e}, RMSE/teacher range={pct:.3f}%")
            plot_comparison(pdf, rho, sigma, prediction, teacher, error,
                            t=t, k=k, temperature=matching.temperature)
    print(f"Saved {csv_path} and {pdf_path}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", required=True, type=Path)
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()
    matching = LitimMatching.load(args.data_dir)
    if matching is None:
        parser.error(f"missing Litim settings in {args.data_dir}")
    show_UV2D.device = args.device
    compare(args.data_dir, matching)


if __name__ == "__main__":
    main()
