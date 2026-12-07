import argparse
import gc
import json
from pathlib import Path
import torch
import numpy as np
import torch.autograd as autograd
import matplotlib.pyplot as plt

# ============================================================
# device / dtype / seed
# ============================================================
import hyperparams as hp
device = hp.device

torch.set_default_dtype(torch.float32)

def set_seed(seed=0):
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)

set_seed(1234)


# ============================================================
# UV parameters / running couplings (exactly matching the new training code)
# ============================================================

from perturbation import config_params as physics
from FRG_residual import flow_rhs
from litim_matching import uv_potential
from my_networks import u_tree_exact, BaseNet, WrappedPotentialNet

DEFAULT_DATA_DIR = Path("data_UV_default")


def finish_plot(fig, path):
    if path is None:
        plt.show()
    else:
        fig.savefig(path, dpi=150)
        plt.close(fig)


def get_time_block_info(t_val):
    for block, (left, right) in enumerate(hp.t_blocks, 1):
        if left <= t_val <= right:
            return block, left, right
    raise ValueError(f"t_val must be in [{hp.t_blocks[-1][0]}, 0].")


# ============================================================
# Plotting helpers
# ============================================================

TORCH_REAL_DTYPE = torch.get_default_dtype()

def my_to(x):
    if torch.is_tensor(x):
        return x.to(dtype=TORCH_REAL_DTYPE, device=device)
    else:
        return torch.as_tensor(x, dtype=TORCH_REAL_DTYPE, device=device)


def make_model_for_range(model_path, t0, t1, rho0, rho1):
    base_net = BaseNet().to(device)
    model = WrappedPotentialNet(
        base_net,
        T_min=t0, T_max=t1,
        Rho_min=rho0, Rho_max=rho1,
    ).to(device)
    model.load_state_dict(torch.load(model_path, map_location=device))
    model.eval()
    return model


def eval_model_slice(model, t_val, rho_np):
    rho_t = my_to(rho_np.reshape(-1, 1))
    t_t = my_to(np.full((len(rho_np), 1), t_val))

    t_in = model.scale_t(t_t)
    rho_in = model.scale_rho(rho_t)

    with torch.no_grad():
        u_pred = model(t_in, rho_in)[0].detach().cpu().numpy().flatten()

    with torch.no_grad():
        u_tree = u_tree_exact(t_t, rho_t).detach().cpu().numpy().flatten()

    return u_tree, u_pred


def eval_model_point(model, t_val, rho_val):
    t_t = my_to([[t_val]])
    rho_t = my_to([[rho_val]])

    t_in = model.scale_t(t_t)
    rho_in = model.scale_rho(rho_t)

    with torch.no_grad():
        u_pred = model(t_in, rho_in)[0].item()

    return u_pred


# ============================================================
# Stitched global rho-slice
# ============================================================

def stitched_slice_matched(
    t_val,
    n_per_block=200,
    data_dir=DEFAULT_DATA_DIR,
):
    """Stitch the learned potential using additive offsets at the window edges."""
    block_id, t0, t1 = get_time_block_info(t_val)

    n_rho_blocks = hp.n_rho_blocks
    rho_blocks = []
    u_tree_blocks = []
    u_pred_blocks = []

    model0_for_anchor = None

    for irho in range(n_rho_blocks):
        rho_start, rho_end = hp.rho_bounds(irho)
        rho_end0 = (irho + 1)*hp.d_rho
        file_model = Path(data_dir)/f"model_higgs_only_u_rho{irho}_block{block_id}.pt"

        model = make_model_for_range(
            file_model,
            t0, t1, rho_start, rho_end
        )

        if irho == 0:
            model0_for_anchor = model

        rho_np = np.linspace(rho_start, rho_end0, n_per_block)
        u_tree, u_pred = eval_model_slice(model, t_val, rho_np)

        rho_blocks.append(rho_np)
        u_tree_blocks.append(u_tree)
        u_pred_blocks.append(u_pred)

        if irho != 0:
            del model
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

    # Anchor condition: u(t, rho=0) = 0
    u_anchor = eval_model_point(model0_for_anchor, t_val, rho_val=0.0)
    shifts = [-u_anchor]

    del model0_for_anchor
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    # Continuity shifts
    for irho in range(1, n_rho_blocks):
        left_val = u_pred_blocks[irho - 1][-1] + shifts[irho - 1]
        right_val = u_pred_blocks[irho][0]
        c_i = left_val - right_val
        shifts.append(c_i)

    # Concatenate
    rho_all_list = []
    u_tree_all_list = []
    u_pred_all_list = []

    for irho in range(n_rho_blocks):
        rho_np = rho_blocks[irho]
        u_tree = u_tree_blocks[irho]
        u_pred = u_pred_blocks[irho] + shifts[irho]

        if irho == 0:
            rho_all_list.append(rho_np)
            u_tree_all_list.append(u_tree)
            u_pred_all_list.append(u_pred)
        else:
            rho_all_list.append(rho_np[1:])
            u_tree_all_list.append(u_tree[1:])
            u_pred_all_list.append(u_pred[1:])

    rho_all = np.concatenate(rho_all_list)
    u_tree_all = np.concatenate(u_tree_all_list)
    u_pred_all = np.concatenate(u_pred_all_list)

    return rho_all, u_tree_all, u_pred_all, np.array(shifts)

# ============================================================
# Plot stitched t-slices (revised)
# ============================================================

def plot_u(data_dir=DEFAULT_DATA_DIR, output=None):
    t_end = hp.t_blocks[-1][0]
    t_list = np.linspace(0.0, t_end, 5)

    fig, axes = plt.subplots(2, 3, figsize=(17, 9), sharex=True, sharey=False)
    axes = axes.flatten()

    import thermal_np as thermal
    from thermal_functions import get_u_ring, u_CW_zeroT

    for i, t_val in enumerate(t_list):
        rho_all, u_tree_all, u_pred_all, shifts = stitched_slice_matched(
            t_val=t_val,
            n_per_block=200, data_dir=data_dir,
        )

        t = np.full_like(rho_all, t_val)
        rho_zero = np.zeros_like(rho_all)
        u_pert = thermal.u_pert(t, rho_all) - thermal.u_pert(t, rho_zero)
        perturbative_label = 'Running tree'
        if t_val == t_end:
            with torch.no_grad():
                t_tensor = my_to(t)
                rho_tensor = my_to(rho_all)
                rho_zero_tensor = my_to(rho_zero)
                cw = u_CW_zeroT(t_tensor, rho_tensor) - u_CW_zeroT(t_tensor, rho_zero_tensor)
            u_pert += cw.cpu().numpy()
            perturbative_label += ' + CW'

        ax = axes[i]
        ax.plot(rho_all, u_tree_all, 'k-', lw=1.5, label='UV tree, canonically scaled')
        ax.plot(rho_all, u_pred_all, 'r--', lw=1.5, label='PINN stitched')
        if physics.finite_T and t_val == t_end:
            with torch.no_grad():
                ring = get_u_ring(t_tensor, rho_tensor) - get_u_ring(t_tensor, rho_zero_tensor)
            ax.plot(rho_all, u_pred_all + ring.cpu().numpy(), 'r:', lw=1.5, label='PINN + gauge ring')
        if t_val == 0.0:
            ax.plot(rho_all, uv_potential(rho_all) - uv_potential(0.),
                    color='tab:orange', lw=1.5, label='Matched UV target')
        ax.plot(rho_all, u_pert, color='tab:blue', linestyle='-.', lw=1.5, label=perturbative_label)
        if physics.finite_T:
            u_thermal = thermal.u_seed_finiteT(t, rho_all)
            ax.plot(rho_all, u_thermal, color='tab:green', linestyle=':', lw=1.5,
                    label='Running tree + thermal (AE)')

        # Show rho block boundaries
        for rb in hp.d_rho*np.arange(1, hp.n_rho_blocks):
            ax.axvline(rb, color='gray', lw=0.8, ls=':', alpha=0.5)

        block_id, _, _ = get_time_block_info(t_val)
        ax.set_title(f't={t_val:.2f}, block={block_id}')
        ax.set_xlabel('rho')
        ax.set_xlim(0.0, hp.rho_max)
        ax.grid(alpha=0.3)

        if i % 3 == 0:
            ax.set_ylabel('u')

        print(f"t={t_val:.2f}, block={block_id}, shifts={shifts}")

    for j in range(len(t_list), len(axes)):
        fig.delaxes(axes[j])

    axes[0].legend()
    if physics.finite_T:
        axes[4].legend()
    fig.tight_layout()
    finish_plot(fig, output)

# ============================================================
# Training history plots
# ============================================================

def plot_training_histories_all_rho(data_dir=DEFAULT_DATA_DIR, output=None):
    n_rho_blocks = hp.n_rho_blocks
    fig, axes = plt.subplots(n_rho_blocks, 1, figsize=(8, max(3.5, 10*n_rho_blocks/3)),
                             sharey=True, squeeze=False)

    for irho in range(n_rho_blocks):
        file_hist_1 = Path(data_dir)/f"history_higgs_only_u_rho{irho}_block1.npy"
        file_hist_2 = Path(data_dir)/f"history_higgs_only_u_rho{irho}_block2.npy"

        hist1 = np.load(file_hist_1)
        hist2 = np.load(file_hist_2)

        ax = axes[irho, 0]
        # The PDE and boundary losses are columns 1 and 3 of the saved history.
        ax.plot(hist1[:, 1], label=f'pde b1 {hp.t_blocks[0]}')
        ax.plot(hist1[:, 3], label=f'bc b1 {hp.t_blocks[0]}')

        ax.plot(hist2[:, 1], '--', label=f'pde b2 {hp.t_blocks[1]}')
        ax.plot(hist2[:, 3], '--', label=f'bc b2 {hp.t_blocks[1]}')

        ax.set_yscale('log')
        ax.set_title(f'irho={irho}')
        ax.set_xlabel('epoch')
        if irho % 2 == 0:
            ax.set_ylabel('loss')
        ax.grid(alpha=0.3)
        ax.set_ylim(1e-8, 0.1)

    axes[0, 0].legend(fontsize=8)
    fig.suptitle(
        'Training losses for all rho-blocks (UV->IR, block1=UV, block2=IR)',
        y=1.00
    )
    fig.tight_layout()
    finish_plot(fig, output)


def get_rho_block_index(rho_val):
    return int(np.clip(np.floor(rho_val/hp.d_rho), 0, hp.n_rho_blocks - 1))


def load_models_blockwise(rho0, rho1, data_dir=DEFAULT_DATA_DIR):
    models = []
    for block_id, (t0, t1) in enumerate(hp.t_blocks, 1):
        models.append({
            irho: make_model_for_range(
                Path(data_dir)/f"model_higgs_only_u_rho{irho}_block{block_id}.pt",
                t0, t1, *hp.rho_bounds(irho),
            )
            for irho in range(get_rho_block_index(rho0), get_rho_block_index(rho1) + 1)
        })
    return tuple(models)


def residual_check_blockwise(
    models_block1,
    models_block2,
    t0,
    t1,
    rho0,
    rho1,
    invert_t_axis=False,
    output_dir=None,
):
    Nt_check = 121
    Nrho_check = 161

    t_vals = np.linspace(t0, t1, Nt_check)
    rho_vals = np.linspace(rho0, rho1, Nrho_check)

    res_np = np.empty((Nt_check, Nrho_check))
    loop_np = np.empty_like(res_np)
    rho_indices = np.array([get_rho_block_index(rho) for rho in rho_vals])
    time_indices = np.array([get_time_block_info(t)[0] for t in t_vals])

    for block_id, models in enumerate((models_block1, models_block2), 1):
        time_mask = time_indices == block_id
        if not time_mask.any():
            continue
        for irho, model in models.items():
            rho_mask = rho_indices == irho
            if not rho_mask.any():
                continue
            t_grid, rho_grid = np.meshgrid(t_vals[time_mask], rho_vals[rho_mask], indexing='ij')
            t = my_to(t_grid.reshape(-1, 1))
            rho = my_to(rho_grid.reshape(-1, 1))
            t_in = model.scale_t(t).requires_grad_(True)
            rho_in = model.scale_rho(rho).requires_grad_(True)
            u = model(t_in, rho_in)[0]
            u_tin, u_rin = autograd.grad(u.sum(), (t_in, rho_in), create_graph=True)
            u_rrin = autograd.grad(u_rin.sum(), rho_in)[0]
            with torch.no_grad():
                rhs, loop = flow_rhs(t, rho, u, model.A_RHO*u_rin, model.A_RHO**2*u_rrin)
                residual = model.A_T*u_tin - rhs
            indices = np.ix_(time_mask, rho_mask)
            res_np[indices] = residual.cpu().numpy().reshape(t_grid.shape)
            loop_np[indices] = loop.cpu().numpy().reshape(t_grid.shape)

    abs_res = np.abs(res_np)
    abs_loop = np.abs(loop_np)

    print("max |res|   =", np.max(abs_res))
    print("mean |res|  =", np.mean(abs_res))
    print("median |res|=", np.median(abs_res))

    rel_res_loop = abs_res / (abs_loop + 1e-12)

    fig, axes = plt.subplots(1, 3, figsize=(18, 4.5))

    pcm0 = axes[0].pcolormesh(rho_vals, t_vals, abs_loop, shading='auto')
    fig.colorbar(pcm0, ax=axes[0], label='|loop|')
    axes[0].set_title('|loop(t,rho)|')
    axes[0].set_xlabel('rho')
    axes[0].set_ylabel('t')

    pcm1 = axes[1].pcolormesh(rho_vals, t_vals, abs_res, shading='auto')
    fig.colorbar(pcm1, ax=axes[1], label='|res|')
    axes[1].set_title('|residual|')
    axes[1].set_xlabel('rho')
    axes[1].set_ylabel('t')

    pcm2 = axes[2].pcolormesh(rho_vals, t_vals, rel_res_loop, shading='auto', vmax=1e-1)
    fig.colorbar(pcm2, ax=axes[2], label='|res| / |loop|')
    axes[2].set_title('relative residual vs loop')
    axes[2].set_xlabel('rho')
    axes[2].set_ylabel('t')

    for ax in axes:
        ax.axhline(hp.t_blocks[0][0], color='w', lw=1.0, ls='--', alpha=0.8)

    if invert_t_axis:
        for ax in axes:
            ax.invert_yaxis()

    fig.tight_layout()
    finish_plot(fig, None if output_dir is None else Path(output_dir)/"residual.png")

    # Line plots
    irho_list = [0, Nrho_check // 4, Nrho_check // 2, 3 * Nrho_check // 4, int(3.9 * Nrho_check / 4.0)]
    fig, ax = plt.subplots(figsize=(6.5, 4.5))
    for ir in irho_list:
        ax.plot(t_vals, rel_res_loop[:, ir], label=f"rho={rho_vals[ir]:.2f}")
    ax.axhline(1e-1, color='k', lw=1, ls='--')
    ax.axvline(hp.t_blocks[0][0], color='gray', lw=1, ls=':')
    ax.set_yscale('log')
    ax.set_title('relative residual vs t')
    ax.set_xlabel('t')
    ax.set_ylabel('|res| / |loop|')
    ax.legend()
    ax.grid(alpha=0.3)
    finish_plot(fig, None if output_dir is None else Path(output_dir)/"residual_slices.png")


def plot_residual(data_dir=DEFAULT_DATA_DIR, output_dir=None):
    models_b1, models_b2 = load_models_blockwise(0.0, hp.rho_max, data_dir)
    residual_check_blockwise(
        models_b1, models_b2, t0=hp.t_blocks[-1][0], t1=0.0, rho0=0.0, rho1=hp.rho_max,
        output_dir=output_dir,
    )


def main():
    global device
    parser = argparse.ArgumentParser(description="Plot a completed Higgs-only PINN run.")
    parser.add_argument('--tag', default='default')
    parser.add_argument('--device', default='cpu')
    args = parser.parse_args()
    device = args.device
    data_dir = Path(f"data_UV_{args.tag}")
    from running_couplings import MATCHING, configure_run

    try:
        config = json.loads((data_dir/"run_config.json").read_text())
        if config.get("ir_matching") != MATCHING:
            raise ValueError(f"{data_dir} must contain a matched Litim run ({MATCHING})")
        configure_run(config["k_IR"], config["temperature"], MATCHING,
                      rho_block_count=len(config["rho_blocks"]))
    except (ValueError, FileNotFoundError) as exc:
        parser.error(str(exc))
    if (config["rho_blocks"] != [list(hp.rho_bounds(i)) for i in range(hp.n_rho_blocks)]
            or config["t_blocks"] != [list(bounds) for bounds in hp.t_blocks]
            or config["k_IR"] != physics.k_IR or config["k_UV"] != physics.k_UV):
        parser.error("the run must use the current field and time domains and scales")
    hp.truncation = config["truncation"]
    plot_u(data_dir, data_dir/"potential.png")
    plot_training_histories_all_rho(data_dir, data_dir/"losses.png")
    plot_residual(data_dir, data_dir)


if __name__ == "__main__":
    main()
