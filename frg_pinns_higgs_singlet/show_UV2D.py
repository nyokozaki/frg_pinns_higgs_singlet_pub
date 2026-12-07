import gc
from pathlib import Path
import torch
import torch.nn as nn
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

from perturbation.config_params import finite_T
from FRG_residual import flow_rhs
from litim_matching import (
    FIELD_MAX, LEGACY_FIELD_BLOCKS, LitimMatching,
    field_block_bounds, uv_potential,
)
from thermal_functions import get_u_ring
from my_networks import u_tree_exact, BaseNet, WrappedPotentialNet


def get_time_block_info(t_val, matching=None):
    matching = LitimMatching() if matching is None else matching
    for block, (left, right) in enumerate(matching.t_blocks, 1):
        if left <= t_val <= right:
            return block, left, right
    raise ValueError(f"t_val must be in [{matching.t_ir}, 0].")


# ============================================================
# Plotting helpers
# ============================================================

TORCH_REAL_DTYPE = torch.get_default_dtype()

def my_to(x):
    if torch.is_tensor(x):
        return x.to(dtype=TORCH_REAL_DTYPE, device=device)
    else:
        return torch.as_tensor(x, dtype=TORCH_REAL_DTYPE, device=device)



def make_model_for_range(model_path, t0, t1, rho0, rho1, sigma0, sigma1):
    base_net = BaseNet().to(device)
    model = WrappedPotentialNet(
        base_net,
        T_min=t0, T_max=t1,
        Rho_min=rho0, Rho_max=rho1,
        Sigma_min=sigma0, Sigma_max=sigma1,
        matching=LitimMatching.load(Path(model_path).parent),
    ).to(device)
    model.load_state_dict(torch.load(model_path, map_location=device))
    model.eval()
    return model

def eval_model_point(model, t_val, rho_val, sigma_val):
    t_t = my_to([[t_val]])
    rho_t = my_to([[rho_val]])
    sigma_t = my_to([[sigma_val]])

    t_in = model.scale_t(t_t)
    rho_in = model.scale_rho(rho_t)
    sigma_in = model.scale_sigma(sigma_t)

    with torch.no_grad():
        u_pred = model(t_in, rho_in, sigma_in)[0].item()

    return u_pred


# ============================================================
# 2D Stitched Grid
# ============================================================

def _geometry(data_dir):
    matching = LitimMatching.load(data_dir)
    if matching is None:
        raise FileNotFoundError(f"Matched PINN settings are required in {Path(data_dir) / 'litim_settings.json'}")
    return matching


def finish_plot(fig, output):
    if output is None:
        plt.show()
    else:
        fig.savefig(output, dpi=180)
        plt.close(fig)


def stitched_grid_matched_2d(
    t_val,
    n_rho_blocks=None,
    n_sigma_blocks=None,
    drho=None,
    dsigma=None,
    rho_overlap=None,
    sigma_overlap=None,
    n_points=40,  # resolution per block
    *, data_dir="./data_UV_2D",
):
    """
    Load the models of all blocks on the 2D grid, compute the shifts that
    guarantee continuity at the boundaries, and merge them into one large 2D
    array (RHO, SIGMA, U_PRED).
    """
    geometry = _geometry(data_dir)
    block_id, t0, t1 = get_time_block_info(t_val, geometry)
    rho_overlap = geometry.field_overlap if rho_overlap is None else rho_overlap
    sigma_overlap = geometry.field_overlap if sigma_overlap is None else sigma_overlap
    n_rho_blocks = geometry.n_rho_blocks if n_rho_blocks is None else n_rho_blocks
    n_sigma_blocks = geometry.n_sigma_blocks if n_sigma_blocks is None else n_sigma_blocks
    drho = geometry.rho_width if drho is None else drho
    dsigma = geometry.sigma_width if dsigma is None else dsigma
    shifts = np.zeros((n_rho_blocks, n_sigma_blocks))
    models = [[None]*n_sigma_blocks for _ in range(n_rho_blocks)]

    # 1. load the model of each block
    for irho in range(n_rho_blocks):
        rho_start, rho_end = field_block_bounds(irho, n_rho_blocks, drho, rho_overlap)
        for isigma in range(n_sigma_blocks):
            sigma_start, sigma_end = field_block_bounds(isigma, n_sigma_blocks, dsigma, sigma_overlap)
            
            file_model = f"{data_dir}/model_higgs_singlet_u_rho{irho}_sig{isigma}_block{block_id}.pt"
            models[irho][isigma] = make_model_for_range(
                file_model, t0, t1, rho_start, rho_end, sigma_start, sigma_end
            )

    # 2. compute the shift (constant term) that keeps continuity at the boundaries
    # anchor condition: u(t, rho=0, sigma=0) = 0
    u_anchor = eval_model_point(models[0][0], t_val, rho_val=0.0, sigma_val=0.0)
    shifts[0, 0] = -u_anchor

    # compute the shift along the rho axis (sigma=0)
    for irho in range(1, n_rho_blocks):
        rho_bound = irho * drho
        left_val = eval_model_point(models[irho-1][0], t_val, rho_bound, 0.0) + shifts[irho-1, 0]
        right_val = eval_model_point(models[irho][0], t_val, rho_bound, 0.0)
        shifts[irho, 0] = left_val - right_val

    # for each rho block, compute the shift going up along the sigma axis
    for irho in range(n_rho_blocks):
        rho_mid = irho * drho + drho / 2.0  # evaluate at the rho of the block center
        for isigma in range(1, n_sigma_blocks):
            sigma_bound = isigma * dsigma
            bot_val = eval_model_point(models[irho][isigma-1], t_val, rho_mid, sigma_bound) + shifts[irho, isigma-1]
            top_val = eval_model_point(models[irho][isigma], t_val, rho_mid, sigma_bound)
            shifts[irho, isigma] = bot_val - top_val

    # 3. build the global grid for plotting (a clean mesh, assuming overlap regions get overwritten)
    rho_global = np.linspace(0, n_rho_blocks * drho, n_rho_blocks * n_points)
    sigma_global = np.linspace(0, n_sigma_blocks * dsigma, n_sigma_blocks * n_points)
    RHO, SIGMA = np.meshgrid(rho_global, sigma_global, indexing='ij')
    
    U_PRED = np.zeros_like(RHO)
    U_TREE = np.zeros_like(RHO)

    # fill in the values over each block's region
    for irho in range(n_rho_blocks):
        for isigma in range(n_sigma_blocks):
            r_mask = (rho_global >= irho * drho) & (rho_global <= (irho + 1) * drho)
            s_mask = (sigma_global >= isigma * dsigma) & (sigma_global <= (isigma + 1) * dsigma)
            
            # prevent dropping the trailing boundary
            if irho == n_rho_blocks - 1: r_mask[-1] = True
            if isigma == n_sigma_blocks - 1: s_mask[-1] = True

            idx_r = np.where(r_mask)[0]
            idx_s = np.where(s_mask)[0]

            if len(idx_r) == 0 or len(idx_s) == 0:
                continue

            r_sub, s_sub = np.meshgrid(rho_global[idx_r], sigma_global[idx_s], indexing='ij')
            
            # evaluate all at once with PyTorch
            r_t = my_to(r_sub.flatten().reshape(-1, 1))
            s_t = my_to(s_sub.flatten().reshape(-1, 1))
            t_t = my_to(np.full((len(r_t), 1), t_val))

            model = models[irho][isigma]
            t_in = model.scale_t(t_t)
            rho_in = model.scale_rho(r_t)
            sigma_in = model.scale_sigma(s_t)

            with torch.no_grad():
                u_pred_flat = model(t_in, rho_in, sigma_in)[0].detach().cpu().numpy().flatten()
                u_tree_flat = u_tree_exact(t_t, r_t, s_t).detach().cpu().numpy().flatten()

            U_PRED[np.ix_(idx_r, idx_s)] = u_pred_flat.reshape(len(idx_r), len(idx_s)) + shifts[irho, isigma]
            U_TREE[np.ix_(idx_r, idx_s)] = u_tree_flat.reshape(len(idx_r), len(idx_s))

            del model # free memory
            
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    # Use the batched grid value to remove rounding from the pointwise anchor.
    grid_origin = U_PRED[0, 0]
    U_PRED -= grid_origin
    shifts -= grid_origin
    return RHO, SIGMA, U_TREE, U_PRED, shifts


# ============================================================
# 2D Colormap Visualization
# ============================================================

def plot_u_2d_colormap(t_vals=None, *, data_dir="./data_UV_2D", output=None):
    """Plot a 2D color map of U(rho, sigma) at a specific time t."""
    geometry = _geometry(data_dir)
    rho_boundaries = np.arange(1, geometry.n_rho_blocks)*geometry.rho_width
    sigma_boundaries = np.arange(1, geometry.n_sigma_blocks)*geometry.sigma_width

    if t_vals is None:
        t_vals = (0.0, geometry.t_ir / 2, geometry.t_ir)
    n_plots = len(t_vals)
    fig, axes = plt.subplots(1, n_plots, figsize=(6 * n_plots, 5), sharey=True)
    if n_plots == 1: axes = [axes]

    for i, t_val in enumerate(t_vals):
        RHO, SIGMA, U_TREE, U_PRED, shifts = stitched_grid_matched_2d(t_val, data_dir=data_dir)
        
        ax = axes[i]
        # plot the NN prediction
        pcm = ax.pcolormesh(RHO, SIGMA, U_PRED, shading='auto', cmap='viridis')
        fig.colorbar(pcm, ax=ax, label='U_pred')
        
        # draw the block boundary lines
        for rb in rho_boundaries:
            ax.axvline(rb, color='white', lw=1.0, ls=':', alpha=0.7)
        for sb in sigma_boundaries:
            ax.axhline(sb, color='white', lw=1.0, ls=':', alpha=0.7)

        block_id, _, _ = get_time_block_info(t_val, geometry)
        ax.set_title(f'U_pred at t={t_val:.2f} (Block {block_id})')
        ax.set_xlabel('rho')
        if i == 0: ax.set_ylabel('sigma')

        ax.set_xlim(0.0, geometry.field_max)
        ax.set_ylim(0.0, geometry.field_max)

    fig.tight_layout()
    finish_plot(fig, output)


# ============================================================
# 1D Slice Plots from 2D Grid
# ============================================================

def plot_u_1d_cuts(t_vals=None, *, data_dir="./data_UV_2D", output=None):
    """Extract a specific slice (sigma=0 fixed, rho=0 fixed, etc.) from the 2D prediction and make a 1D plot."""
    geometry = _geometry(data_dir)
    rho_boundaries = np.arange(1, geometry.n_rho_blocks)*geometry.rho_width
    sigma_boundaries = np.arange(1, geometry.n_sigma_blocks)*geometry.sigma_width

    matching = LitimMatching.load(data_dir)
    if matching is None:
        import thermal_np as thermal

    if t_vals is None:
        t_vals = (0.0, geometry.t_ir / 2, geometry.t_ir)
    fig, axes = plt.subplots(2, len(t_vals), figsize=(6 * len(t_vals), 8))
    if len(t_vals) == 1: axes = axes[:, None] # match the shape

    if matching is not None:
        uv_origin = uv_potential(0., 0., matching.tau_uv)

    for i, t_val in enumerate(t_vals):
        # get the 2D grid data
        RHO, SIGMA, U_TREE, U_PRED, _ = stitched_grid_matched_2d(t_val, data_dir=data_dir)
        
        # --- (A) Cut along sigma = 0 ---
        ax_rho = axes[0, i]
        # extract index 0 of sigma_global
        idx_sigma0 = 0 
        rho_1d = RHO[:, idx_sigma0]
        u_pred_1d_rho = U_PRED[:, idx_sigma0]
        u_tree_1d_rho = U_TREE[:, idx_sigma0]
        
        sigma_np_zeros = np.zeros_like(rho_1d)
        t_np_rho = np.full_like(rho_1d, t_val)

        ax_rho.plot(rho_1d, u_tree_1d_rho, 'k-', lw=1.5, label='Tree')
        if matching is None:
            if finite_T:
                with torch.no_grad():
                    u_ring = get_u_ring(my_to(t_np_rho), my_to(rho_1d)) - get_u_ring(
                        my_to(t_np_rho), my_to(sigma_np_zeros)
                    )
                u_pred_1d_rho = u_pred_1d_rho + u_ring.cpu().numpy().flatten()
            u_pert_rho = thermal.u_pert(t_np_rho, rho_1d, sigma_np_zeros) - thermal.u_pert(
                t_np_rho, sigma_np_zeros, sigma_np_zeros
            )
            u_finiteT_rho = thermal.u_seed_finiteT(t_np_rho, rho_1d, sigma_np_zeros)
            ax_rho.plot(rho_1d, u_pert_rho, color='tab:blue', ls='-.', label='RGE (T=0)')
            ax_rho.plot(rho_1d, u_finiteT_rho, color='tab:green', ls=':', label='Finite T')
            label = 'NN+ring (Stitched)'
        else:
            if t_val == 0.0:
                uv = uv_potential(rho_1d, 0., matching.tau_uv) - uv_origin
                ax_rho.plot(rho_1d, uv, color='tab:green', ls=':', label='Litim UV boundary')
            label = 'NN (Stitched)'
        ax_rho.plot(rho_1d, u_pred_1d_rho, 'r--', lw=1.5, label=label)

        for rb in rho_boundaries: ax_rho.axvline(rb, color='gray', lw=0.8, ls=':', alpha=0.5)
        ax_rho.set_title(f't={t_val:.2f} (Cut at sigma=0.0)')
        ax_rho.set_xlabel('rho')
        if i == 0: ax_rho.set_ylabel('u')
        ax_rho.grid(alpha=0.3)
        if i == 0: ax_rho.legend()

        ax_rho.set_xlim(0.0, geometry.field_max)


        # --- (B) Cut along rho = 0 ---
        ax_sig = axes[1, i]
        # extract index 0 of rho_global
        idx_rho0 = 0
        sigma_1d = SIGMA[idx_rho0, :]
        u_pred_1d_sig = U_PRED[idx_rho0, :]
        u_tree_1d_sig = U_TREE[idx_rho0, :]

        rho_np_zeros = np.zeros_like(sigma_1d)
        t_np_sig = np.full_like(sigma_1d, t_val)

        ax_sig.plot(sigma_1d, u_tree_1d_sig, 'k-', lw=1.5, label='Tree')
        ax_sig.plot(sigma_1d, u_pred_1d_sig, 'r--', lw=1.5, label='NN (Stitched)')
        if matching is None:
            u_pert_sig = thermal.u_pert(t_np_sig, rho_np_zeros, sigma_1d) - thermal.u_pert(
                t_np_sig, rho_np_zeros, rho_np_zeros
            )
            u_finiteT_sig = thermal.u_seed_finiteT(t_np_sig, rho_np_zeros, sigma_1d)
            ax_sig.plot(sigma_1d, u_pert_sig, color='tab:blue', ls='-.', label='RGE (T=0)')
            ax_sig.plot(sigma_1d, u_finiteT_sig, color='tab:green', ls=':', label='Finite T')
        elif t_val == 0.0:
            uv = uv_potential(0., sigma_1d, matching.tau_uv) - uv_origin
            ax_sig.plot(sigma_1d, uv, color='tab:green', ls=':', label='Litim UV boundary')

        for sb in sigma_boundaries: ax_sig.axvline(sb, color='gray', lw=0.8, ls=':', alpha=0.5)
        ax_sig.set_title(f't={t_val:.2f} (Cut at rho=0.0)')
        ax_sig.set_xlabel('sigma')
        if i == 0: ax_sig.set_ylabel('u')
        ax_sig.grid(alpha=0.3)

        ax_sig.set_xlim(0.0, geometry.field_max)

    fig.tight_layout()
    finish_plot(fig, output)


# ============================================================
# Potential Along the Straight Line Connecting the Two Vacua
# (0, sigma_vs) -- (rho_v, 0), typical of two-step EWPT barrier plots
# ============================================================
def plot_potential_vacuum_line(t_val=-2.0, n_points=40, n_line=200):
    """
    From the 2D stitched grid of the NN(+gauge/top ring) prediction, find the
    vacuum in the rho direction on sigma=0 (rho_v, 0) and the vacuum in the sigma
    direction on rho=0 (0, sigma_vs), and plot the potential along the
    straight-line path connecting the two points.
    """
    import thermal_np as thermal
    from scipy.interpolate import RegularGridInterpolator

    RHO, SIGMA, U_TREE, U_PRED, shifts = stitched_grid_matched_2d(t_val, n_points=n_points)
    rho_axis = RHO[:, 0]
    sigma_axis = SIGMA[0, :]

    # Gauge/top ring correction depends on rho only (sigma=0 baseline cancels)
    if finite_T:
        t_tensor = my_to(np.full_like(rho_axis, t_val))
        rho_tensor = my_to(rho_axis)
        rho_zero_tensor = my_to(np.zeros_like(rho_axis))
        with torch.no_grad():
            u_ring_1d = (
                get_u_ring(t_tensor, rho_tensor) - get_u_ring(t_tensor, rho_zero_tensor)
            ).detach().cpu().numpy().flatten()
        U_FULL = U_PRED + u_ring_1d[:, None]
    else:
        U_FULL = U_PRED

    # Locate the two axis vacua
    irho_min = np.argmin(U_FULL[:, 0])
    isig_min = np.argmin(U_FULL[0, :])
    rho_v = rho_axis[irho_min]
    sigma_vs = sigma_axis[isig_min]
    print(f"[t={t_val:.2f}] rho_v    = {rho_v:.4f}  (h_v = {np.sqrt(2.0*rho_v):.4f})")
    print(f"[t={t_val:.2f}] sigma_vs = {sigma_vs:.4f}  (s_v = {np.sqrt(2.0*sigma_vs):.4f})")

    # Straight line in (rho, sigma): x=0 -> (0, sigma_vs), x=1 -> (rho_v, 0)
    x = np.linspace(0.0, 1.0, n_line)
    rho_line = x * rho_v
    sigma_line = (1.0 - x) * sigma_vs
    pts = np.stack([rho_line, sigma_line], axis=-1)

    interp_pred = RegularGridInterpolator((rho_axis, sigma_axis), U_FULL)
    interp_tree = RegularGridInterpolator((rho_axis, sigma_axis), U_TREE)
    u_line_pred = interp_pred(pts)
    u_line_tree = interp_tree(pts)

    t_np_line = np.full_like(rho_line, t_val)
    u_line_pert = thermal.u_pert(t_np_line, rho_line, sigma_line) - thermal.u_pert(
        t_np_line, np.zeros_like(rho_line), np.zeros_like(sigma_line)
    )
    u_line_finiteT = thermal.u_seed_finiteT(t_np_line, rho_line, sigma_line)

    fig, ax = plt.subplots(figsize=(7, 5))
    ax.plot(x, u_line_tree, 'k-', lw=1.5, label='Tree')
    ax.plot(x, u_line_pred, 'r--', lw=1.5, label='NN+ring (Stitched)')
    ax.plot(x, u_line_pert, color='tab:blue', ls='-.', lw=1.5, label='RGE (T=0)')
    ax.plot(x, u_line_finiteT, color='tab:green', ls=':', lw=1.5, label='Finite T')

    ax.set_xlabel(r'path fraction $x$   [$x{=}0:(\rho,\sigma)=(0,\sigma_{vs})$'
                  r'  $\to$  $x{=}1:(\rho,\sigma)=(\rho_v,0)$]')
    ax.set_ylabel('u')
    ax.set_title(f'Potential along the vacuum-connecting line, t={t_val:.2f}')
    ax.grid(alpha=0.3)
    ax.legend()
    fig.tight_layout()
    savefig(fig, f"potential_vacuum_line_t{t_val:.2f}")
    plt.show()

    return rho_v, sigma_vs


# ============================================================
# Helper: Block Indexing
# ============================================================
def get_grid_block_index(val, dval=FIELD_MAX / LEGACY_FIELD_BLOCKS, max_blocks=LEGACY_FIELD_BLOCKS):
    """Get the corresponding block index from a value (0 to max_blocks-1)."""
    idx = int(np.floor(val / dval))
    return max(0, min(idx, max_blocks - 1))

# ============================================================
# Core: Local Residual Computation
# (the inner loop of the 1D code factored out as a shared function)
# ============================================================
def compute_local_residual(model, t_val, rho_val, sigma_val, LPAp=1.0):
    """
    Function that computes the partial derivatives and the PDE residual at one
    point (t, rho, sigma) using autograd. Does exactly the same processing as the
    original residual computation logic.
    """
    t_grid = my_to([[t_val]])
    rho_grid = my_to([[rho_val]])
    sigma_grid = my_to([[sigma_val]])

    t_in = model.scale_t(t_grid)
    rho_in = model.scale_rho(rho_grid)
    sigma_in = model.scale_sigma(sigma_grid)

    t_in.requires_grad_(True)
    rho_in.requires_grad_(True)
    sigma_in.requires_grad_(True)

    u_tuple = model(t_in, rho_in, sigma_in)
    u = u_tuple[0]

    # --- 1st derivatives ---
    u_t_in = autograd.grad(outputs=u, inputs=t_in, grad_outputs=torch.ones_like(u), create_graph=True, retain_graph=True)[0]
    u_rho_in = autograd.grad(outputs=u, inputs=rho_in, grad_outputs=torch.ones_like(u), create_graph=True, retain_graph=True)[0]
    u_sigma_in = autograd.grad(outputs=u, inputs=sigma_in, grad_outputs=torch.ones_like(u), create_graph=True, retain_graph=True)[0]

    # --- 2nd derivatives ---
    u_rhorho_in = autograd.grad(outputs=u_rho_in, inputs=rho_in, grad_outputs=torch.ones_like(u_rho_in), create_graph=True, retain_graph=True)[0]
    u_sigmasigma_in = autograd.grad(outputs=u_sigma_in, inputs=sigma_in, grad_outputs=torch.ones_like(u_sigma_in), create_graph=True, retain_graph=True)[0]
    u_rhosigma_in = autograd.grad(outputs=u_rho_in, inputs=sigma_in, grad_outputs=torch.ones_like(u_rho_in), create_graph=True, retain_graph=True)[0]

    # --- Unscaling ---
    u_t = model.A_T * u_t_in
    u_rho = model.A_RHO * u_rho_in
    u_sigma = model.A_SIGMA * u_sigma_in
    u_rhorho = model.A_RHO * model.A_RHO * u_rhorho_in
    u_sigmasigma = model.A_SIGMA * model.A_SIGMA * u_sigmasigma_in
    u_rhosigma = model.A_RHO * model.A_SIGMA * u_rhosigma_in

    rho_phys = model.unscale_rho(rho_in)
    sigma_phys = model.unscale_sigma(sigma_in)
    t_phys_lp = model.unscale_t(t_in).detach()

    rhs, loop_term = flow_rhs(
        t_phys_lp, rho_phys, sigma_phys, u, u_rho, u_sigma, u_rhorho, u_sigmasigma, u_rhosigma,
        matching=getattr(model, "matching", None), legacy_eta_scale=LPAp,
    )
    res = u_t - rhs

    return u.item(), u_t.item(), rhs.item(), res.item(), loop_term.item()


# ============================================================
# Plot 1: 2D Plane Residual Map (rho vs sigma at fixed t)
# ============================================================
def plot_residual_2d_plane(t_val, rho_max=None, sigma_max=None, n_pts=61, *, data_dir="./data_UV_2D"):
    """Plot the residual map over the whole (rho, sigma) plane at a specific time t."""
    geometry = _geometry(data_dir)
    rho_boundaries = np.arange(1, geometry.n_rho_blocks)*geometry.rho_width
    sigma_boundaries = np.arange(1, geometry.n_sigma_blocks)*geometry.sigma_width

    block_id, t0, t1 = get_time_block_info(t_val, geometry)
    
    
    # load all models of the relevant block
    models = [[None]*geometry.n_sigma_blocks for _ in range(geometry.n_rho_blocks)]
    for irho in range(geometry.n_rho_blocks):
        for isigma in range(geometry.n_sigma_blocks):
            r_start, r_end = geometry.rho_bounds(irho)
            s_start, s_end = geometry.sigma_bounds(isigma)
            f_model = f"{data_dir}/model_higgs_singlet_u_rho{irho}_sig{isigma}_block{block_id}.pt"
            models[irho][isigma] = make_model_for_range(f_model, t0, t1, r_start, r_end, s_start, s_end)

    rho_vals = np.linspace(0.0, geometry.field_max if rho_max is None else rho_max, n_pts)
    sigma_vals = np.linspace(0.0, geometry.field_max if sigma_max is None else sigma_max, n_pts)
    
    res_np = np.zeros((n_pts, n_pts))
    loop_np = np.zeros((n_pts, n_pts))

    # evaluate each grid point
    for ir, r_val in enumerate(rho_vals):
        irho = get_grid_block_index(r_val, geometry.rho_width, geometry.n_rho_blocks)
        for isig, s_val in enumerate(sigma_vals):
            isigma = get_grid_block_index(s_val, geometry.sigma_width, geometry.n_sigma_blocks)
            model = models[irho][isigma]
            
            _, _, _, res_val, loop_val = compute_local_residual(model, t_val, r_val, s_val)
            res_np[ir, isig] = res_val
            loop_np[ir, isig] = loop_val

    abs_res = np.abs(res_np)
    abs_loop = np.abs(loop_np)
    rel_res = abs_res / (abs_loop + 1e-12)

    print(f"[2D Plane Map at t={t_val}] max |res| = {np.max(abs_res):.2e}, mean |res| = {np.mean(abs_res):.2e}")

    RHO, SIGMA = np.meshgrid(rho_vals, sigma_vals, indexing='ij')

    fig, axes = plt.subplots(1, 3, figsize=(18, 5))
    
    # |loop|
    pcm0 = axes[0].pcolormesh(RHO, SIGMA, abs_loop, shading='auto')
    fig.colorbar(pcm0, ax=axes[0])
    axes[0].set_title(f'|loop| at t={t_val}')
    
    # |residual|
    pcm1 = axes[1].pcolormesh(RHO, SIGMA, abs_res, shading='auto')
    fig.colorbar(pcm1, ax=axes[1])
    axes[1].set_title(f'|residual| at t={t_val}')
    
    # Relative residual
    pcm2 = axes[2].pcolormesh(RHO, SIGMA, rel_res, shading='auto', vmax=1e-1)
    fig.colorbar(pcm2, ax=axes[2])
    axes[2].set_title(f'|res| / |loop| at t={t_val}')

    for ax in axes:
        ax.set_xlabel('rho')
        ax.set_ylabel('sigma')
        # Draw block boundaries
        for b in rho_boundaries:
            ax.axvline(b, color='white', lw=1.0, ls='--', alpha=0.5)
        for b in sigma_boundaries:
            ax.axhline(b, color='white', lw=1.0, ls='--', alpha=0.5)

    fig.tight_layout()
    plt.show()


# ============================================================
# Plot 2: Time-Evolution Slice Residual Map (t vs rho at fixed sigma)
# ============================================================
def plot_residual_t_rho_slice(sigma_fixed=0.0, t0=None, t1=0.0, rho_max=None, Nt=41, Nrho=61,
                              *, data_dir="./data_UV_2D", output=None):
    """Residual map of the (t, rho) slice on a specific sigma plane (an extension of the 1D version)."""
    geometry = _geometry(data_dir)
    rho_boundaries = np.arange(1, geometry.n_rho_blocks)*geometry.rho_width

    t_vals = np.linspace(geometry.t_ir if t0 is None else t0, t1, Nt)
    rho_vals = np.linspace(0.0, geometry.field_max if rho_max is None else rho_max, Nrho)
    
    
    isigma = get_grid_block_index(sigma_fixed, geometry.sigma_width, geometry.n_sigma_blocks)
    
    res_np = np.zeros((Nt, Nrho))
    loop_np = np.zeros((Nt, Nrho))
    
    # loop over t, rho
    for it, t_val in enumerate(t_vals):
        block_id, tb_start, tb_end = get_time_block_info(t_val, geometry)
        for ir, r_val in enumerate(rho_vals):
            irho = get_grid_block_index(r_val, geometry.rho_width, geometry.n_rho_blocks)
            
            # load from the file path of the required model
            r_start, r_end = geometry.rho_bounds(irho)
            s_start, s_end = geometry.sigma_bounds(isigma)
            f_model = f"{data_dir}/model_higgs_singlet_u_rho{irho}_sig{isigma}_block{block_id}.pt"
            
            model = make_model_for_range(f_model, tb_start, tb_end, r_start, r_end, s_start, s_end)
            
            _, _, _, res_val, loop_val = compute_local_residual(model, t_val, r_val, sigma_fixed)
            res_np[it, ir] = res_val
            loop_np[it, ir] = loop_val
            
            # save memory
            del model
            
    abs_res = np.abs(res_np)
    abs_loop = np.abs(loop_np)
    rel_res = abs_res / (abs_loop + 1e-12)

    print(f"[Time Slice Map at sigma={sigma_fixed}] max |res| = {np.max(abs_res):.2e}, mean |res| = {np.mean(abs_res):.2e}")

    RHO, T_GRID = np.meshgrid(rho_vals, t_vals, indexing='xy')

    fig, axes = plt.subplots(1, 3, figsize=(18, 4.5))
    
    pcm0 = axes[0].pcolormesh(RHO, T_GRID, abs_loop, shading='auto')
    fig.colorbar(pcm0, ax=axes[0])
    axes[0].set_title('|loop|')
    
    pcm1 = axes[1].pcolormesh(RHO, T_GRID, abs_res, shading='auto')
    fig.colorbar(pcm1, ax=axes[1])
    axes[1].set_title('|residual|')
    
    pcm2 = axes[2].pcolormesh(RHO, T_GRID, rel_res, shading='auto', vmax=1e-1)
    fig.colorbar(pcm2, ax=axes[2])
    axes[2].set_title(f'|res| / |loop| (sigma={sigma_fixed})')

    for ax in axes:
        ax.set_xlabel('rho')
        ax.set_ylabel('t')
        ax.axhline(geometry.t_ir / 2, color='white', lw=1.0, ls='--', alpha=0.8) # time block boundary
        for b in rho_boundaries:
            ax.axvline(b, color='white', lw=1.0, ls=':', alpha=0.5) # rho block boundary

    fig.tight_layout()
    finish_plot(fig, output)

# ============================================================
# example test run
# ============================================================
if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", type=Path, default=Path(LitimMatching().data_dir()))
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--out-dir", type=Path, help="save figures to this directory")
    args = parser.parse_args()
    device = args.device

    try:
        geometry = _geometry(args.data_dir)
    except (ValueError, FileNotFoundError) as exc:
        parser.error(str(exc))
    if args.out_dir is not None:
        args.out_dir.mkdir(parents=True, exist_ok=True)

    def output(name):
        return args.out_dir / name if args.out_dir is not None else None

    plot_u_2d_colormap(data_dir=args.data_dir, output=output("potential.png"))
    plot_u_1d_cuts(data_dir=args.data_dir, output=output("axis_cuts.png"))
    plot_residual_t_rho_slice(sigma_fixed=0.0, data_dir=args.data_dir,
                              output=output("residual_sigma_zero.png"))
    plot_residual_t_rho_slice(sigma_fixed=geometry.sigma_width, data_dir=args.data_dir,
                              output=output("residual_sigma_first_boundary.png"))
