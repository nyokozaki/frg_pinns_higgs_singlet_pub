import gc
import json
import os
from dataclasses import replace
from pathlib import Path
from tempfile import NamedTemporaryFile
import torch
import numpy as np

from torch.optim.lr_scheduler import CosineAnnealingLR
from savon import SOAP

import functools
print = functools.partial(print, flush=True)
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

model_compile = False


from my_networks import BaseNet, WrappedPotentialNet
from litim_matching import LitimMatching
from loss_basics import loss_bc, loss_bc0, loss_interface_overlap, loss_pde
from perturbative_pretraining import pretrain_block


_epoch_ratio = 0.0
def load_trained_model(file_model, t0, t1, rho0, rho1, sigma0, sigma1, *, matching=None):
    base = BaseNet().to(device)
    model = WrappedPotentialNet(
        base,
        T_min=t0, T_max=t1,
        Rho_min=rho0, Rho_max=rho1,
        Sigma_min=sigma0, Sigma_max=sigma1, matching=matching
    ).to(device)
    model.load_state_dict(torch.load(file_model, map_location=device))
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)
    
    if model_compile:
        model = torch.compile(model, mode="default")
    
    return model


_n_epochs_base=None

def _save_torch_atomic(payload, filename):
    path = Path(filename)
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent, prefix=f".{path.name}.", delete=False) as stream:
        temporary = Path(stream.name)
        try:
            torch.save(payload, stream)
            stream.close()
            temporary.replace(path)
        finally:
            temporary.unlink(missing_ok=True)


def train_one_block_joint_2d(
    model,
    n_epochs,
    n_res,
    base_lr,
    loop=1.0,
    model_prev=None,
    model_left=None,       # neighboring model in the rho direction
    rho_ov_min=None,
    rho_ov_max=None,
    model_bottom=None,     # neighboring model in the sigma direction
    sigma_ov_min=None,
    sigma_ov_max=None,
    model_right=None,      # right-neighbor model in the rho direction (used from round 2 on)
    rho_ov_min2=None,
    rho_ov_max2=None,
    model_top=None,        # top-neighbor model in the sigma direction (used from round 2 on)
    sigma_ov_min2=None,
    sigma_ov_max2=None,
    rho_min=0.0,
    rho_max=1.0,
    t_min=None,
    t_max=None,
    sigma_min=0.0,
    sigma_max=0.5,
    n_bc=0,
    n_interface=500,
    w_pde=1.0,
    w_bc=1.0,
    w_overlap=1.0,
    w_weak=1.0,       
    w_consist=1.0,  
    save_name_model="model.pt",
    save_name_hist="history.npy",
    save_name_ckpt="checkpoint.pt",
    resume_ckpt=None,
    ckpt_every=200,
    *,
    pretrain_epochs=0,
    continuing=False,
):
    history = []
    start_epoch = 0
    has_checkpoint = (
        (continuing or not hp.non_resume)
        and resume_ckpt is not None and Path(resume_ckpt).is_file()
    )
    if pretrain_epochs and not has_checkpoint:
        pretrain_block(model, pretrain_epochs, base_lr)

    optimizer = SOAP(model.parameters(), lr=base_lr)
    scheduler = CosineAnnealingLR(
        optimizer,
        T_max=n_epochs,
        eta_min=hp.eta_min
    )

    def save_checkpoint(epoch):
        checkpoint = {
            "epoch": epoch,
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "scheduler_state_dict": scheduler.state_dict(),
            "history": history,
            "base_lr": base_lr,
            "n_epochs": n_epochs,
        }
        _save_torch_atomic(checkpoint, save_name_ckpt)
        print(f"Saved checkpoint to {save_name_ckpt}")

    if has_checkpoint:
        ckpt = torch.load(resume_ckpt, map_location=device)
        model.load_state_dict(ckpt["model_state_dict"])
        optimizer.load_state_dict(ckpt["optimizer_state_dict"])
        scheduler.load_state_dict(ckpt["scheduler_state_dict"])
        start_epoch = int(ckpt["epoch"]) + 1
        history = ckpt.get("history", [])

        if "n_epochs" in ckpt and ckpt["n_epochs"] != n_epochs:
            if pretrain_epochs or continuing:
                raise ValueError(f"FRG epoch count differs from {resume_ckpt}; use a separate run directory")
            print(f"Warning: checkpoint n_epochs={ckpt['n_epochs']} != current n_epochs={n_epochs}")

        print(f"Resume from epoch {start_epoch}/{n_epochs}: {resume_ckpt}")
    elif pretrain_epochs:
        # Completed pretraining, before the first FRG step.
        save_checkpoint(-1)

    #warmup_epochs = max(1, int(0.03 * n_epochs))
    '''
    import weekpinns as wpn
    vpinn_deg = 10
    N_t, N_r, N_s = 2, 2, 2 

    vpinn_configs = []
    for nt in range(N_t + 1):
        for nr in range(N_r + 1):
            for ns in range(N_s + 1):
                if (nt, nr, ns) != (0, 0, 0):
                    vpinn_configs.append((nt, nr, ns))

    t_in_w, rho_in_w, sig_in_w, W_3d_w, Fa_list_w, dFa_dt_w, dFa_drho_w, dFa_dsigma_w = wpn.setup_weak_pinn(
        deg=vpinn_deg,
        t_min=model.T_min, t_max=model.T_max,
        rho_min=model.Rho_min, rho_max=model.Rho_max,
        sigma_min=model.Sigma_min, sigma_max=model.Sigma_max,
        configs=vpinn_configs,
        device=device
    )
    '''

    def compute_losses():
        L_pde, L_consist = loss_pde(model, n_res, loop, _epoch_ratio)
        
        if model_prev is None:
            L_bc = loss_bc0(model, int(1.0 * n_bc))
        else:
            L_bc = loss_bc(model, model_prev, n_bc)

        # ====== 2D Overlap Loss (matching the first derivatives) ======
        L_overlap = torch.tensor(0.0, device=device)
        
        # Left (rho) Overlap
        if model_left is not None and rho_ov_min is not None and rho_ov_max is not None:
            L_overlap += loss_interface_overlap(
                model_left, model, rho_ov_min, rho_ov_max, t_min, t_max, sigma_min, sigma_max, n_interface
            )
            
        # Bottom (sigma) Overlap
        if model_bottom is not None and sigma_ov_min is not None and sigma_ov_max is not None:
            L_overlap += loss_interface_overlap(
                model_bottom, model, rho_min, rho_max, t_min, t_max, sigma_ov_min, sigma_ov_max, n_interface
            )

        # Right (rho) Overlap (round 2 on)
        if model_right is not None and rho_ov_min2 is not None and rho_ov_max2 is not None:
            L_overlap += loss_interface_overlap(
                model, model_right, rho_ov_min2, rho_ov_max2, t_min, t_max, sigma_min, sigma_max, n_interface
            )

        # Top (sigma) Overlap (round 2 on)
        if model_top is not None and sigma_ov_min2 is not None and sigma_ov_max2 is not None:
            L_overlap += loss_interface_overlap(
                model, model_top, rho_min, rho_max, t_min, t_max, sigma_ov_min2, sigma_ov_max2, n_interface
            )
        # ===================================================

        L_weak = torch.tensor(0.0, device=device)
        '''
        if w_weak > 0.0:
            L_weak = wpn.loss_weak(model, t_in_w, rho_in_w, sig_in_w, W_3d_w, Fa_list_w, dFa_dt_w, dFa_drho_w, dFa_dsigma_w, loop, epoch_ratio)
        else:
            L_weak = torch.tensor(0.0, device=device)
        '''
      
        loss = (
            w_pde * L_pde
            + w_consist * L_consist  
            + w_bc * L_bc
            + w_overlap * L_overlap
            + w_weak * L_weak 
        )

        return loss, L_pde, L_consist, L_bc, L_overlap, L_weak

    for epoch in range(start_epoch, n_epochs):
        global _epoch_ratio # keep the existing declaration
        _epoch_ratio = epoch / n_epochs

        model.train()
        optimizer.zero_grad()

        lr = optimizer.param_groups[0]["lr"]
        loss, L_pde, L_consist, L_bc, L_overlap, L_weak = compute_losses()
        loss.backward()
        optimizer.step()
        scheduler.step()

        history.append([
            loss.item(), L_pde.item(), L_consist.item(),
            L_bc.item(), L_overlap.item(),
            0.0, 0.0,  # Reserved columns in the saved history format.
            L_weak.item(),
        ])

        if (epoch + 1) % 200 == 0 or epoch == start_epoch:
            print(
                f"Epoch {epoch+1}, loss = {loss.item():.1e}, "
                f"loss_pde = {L_pde.item():.1e}, "
                f"loss_consist = {L_consist.item():.1e}, "
                f"loss_bc = {L_bc.item():.1e}, "
                f"loss_ov = {L_overlap.item():.1e}, "
                #f"loss_weak = {L_weak.item():.1e}, " 
                f"lr={lr:.1e}"
            )

            #from check_model_predictions import check_model_predictions

        if ((epoch + 1) % ckpt_every == 0) or (epoch + 1 == n_epochs):
            save_checkpoint(epoch)
            Path(save_name_hist).parent.mkdir(parents=True, exist_ok=True)
            np.save(save_name_hist, np.asarray(history))

    hist_arr = np.asarray(history).reshape(-1, 8)
    Path(save_name_hist).parent.mkdir(parents=True, exist_ok=True)
    np.save(save_name_hist, hist_arr)
    print(f"Saved history to {save_name_hist}")
    _save_torch_atomic(model.state_dict(), save_name_model)
    print(f"Saved model to {save_name_model}")

    del optimizer
    del scheduler
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    return hist_arr
######################################
#
# 2D grid
#
######################################

def train_rho_sigma_window_joint(
    irho,
    isigma,
    rho_min,
    rho_max,
    sigma_min,
    sigma_max,
    rho_ov_min=None,
    rho_ov_max=None,
    sigma_ov_min=None,
    sigma_ov_max=None,
    model_left_blocks=None,
    model_bottom_blocks=None,
    w_overlap=1.0,
    *, matching, out_dir, initial_dir=None, base_lr=3e-4,
):
    w_bc1 = hp.w_bc1
    w_bc2 = hp.w_bc2
    w_consist = hp.w_consist
    w_pde = hp.w_pde
    w_weak = hp.w_weak
    w_overlap = hp.w_overlap
    epoch_1to2 = hp.epoch_1to2

    if model_left_blocks is None:
        model_left_blocks = [None, None]
    if model_bottom_blocks is None:
        model_bottom_blocks = [None, None]

    has_left_interface = (rho_ov_min is not None) and all(m is not None for m in model_left_blocks)
    has_bottom_interface = (sigma_ov_min is not None) and all(m is not None for m in model_bottom_blocks)
    
    # enable the overlap loss if either interface is present
    w_ov_actual = w_overlap if (has_left_interface or has_bottom_interface) else 0.0

    t_blocks = matching.t_blocks

    n_epochs_blocks = [
        int(_n_epochs_base*epoch_1to2) if initial_dir is None else _n_epochs_base,
        int(_n_epochs_base),
    ]

    w_bc_blocks = [
        w_bc1,
        w_bc2,
    ]

    trained_models = []
    all_hist_local = []

    model_prev = None
    prev_model_file = None

    for iblock, ((t0, t1), n_epochs, w_bc_now) in enumerate(
        zip(t_blocks, n_epochs_blocks, w_bc_blocks), start=1
    ):
        model_name = f"higgs_singlet_u_rho{irho}_sig{isigma}_block{iblock}"
        file_model = Path(out_dir) / f"model_{model_name}.pt"
        file_hist = Path(out_dir) / f"history_{model_name}.npy"
        file_ckpt = Path(out_dir) / f"checkpoint_{model_name}.pt"
        resume_ckpt = file_ckpt if file_ckpt.is_file() else None

        base = BaseNet().to(device)
        model = WrappedPotentialNet(
            base,
            T_min=t0, T_max=t1,
            Rho_min=rho_min, Rho_max=rho_max,
            Sigma_min=sigma_min, Sigma_max=sigma_max, matching=matching
        ).to(device)

        if initial_dir is not None:
            if resume_ckpt is None:
                initial_model = initial_dir / file_model.name
                model.load_state_dict(torch.load(initial_model, map_location=device, weights_only=True))
                print(f"Initialized from {initial_model}")
        elif prev_model_file is not None:
            model.load_state_dict(torch.load(prev_model_file, map_location=device))

        if model_compile:
            model = torch.compile(model, mode="default")

        hist = train_one_block_joint_2d(
            model=model,
            n_epochs=n_epochs,
            n_res=int(7168),
            base_lr=base_lr,
            loop=1.0,
            model_prev=model_prev,
            model_left=model_left_blocks[iblock - 1] if has_left_interface else None,
            rho_ov_min=rho_ov_min,
            rho_ov_max=rho_ov_max,
            model_bottom=model_bottom_blocks[iblock - 1] if has_bottom_interface else None,
            sigma_ov_min=sigma_ov_min,
            sigma_ov_max=sigma_ov_max,
            rho_min=rho_min,     # needed when computing bottom
            rho_max=rho_max,
            t_min=t0,
            t_max=t1,
            sigma_min=sigma_min,
            sigma_max=sigma_max,
            n_bc=int(4096),
            n_interface=int(2048),
            w_pde=w_pde,
            w_bc=w_bc_now,
            w_overlap=w_ov_actual,
            w_weak=w_weak,
            w_consist=w_consist, 
            save_name_model=file_model,
            save_name_hist=file_hist,
            save_name_ckpt=file_ckpt,
            resume_ckpt=resume_ckpt,
            pretrain_epochs=matching.pretrain_epochs if initial_dir is None else 0,
            continuing=initial_dir is not None,
        )

        all_hist_local.append(hist)

        loaded_model = load_trained_model(
            file_model=file_model,
            t0=t0, t1=t1,
            rho0=rho_min, rho1=rho_max,
            sigma0=sigma_min, sigma1=sigma_max, matching=matching
        )
        trained_models.append(loaded_model)
        model_prev = loaded_model
        prev_model_file = file_model

        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    return all_hist_local, trained_models

# ============================================================
# Main 2D Loop (supports partway restart / resume)
# ============================================================
def train_rho_sigma(n_epochs=1000, rho_blocks=None, sigma_blocks=None, *,
                    matching=None, out_dir=None, initial_dir=None, base_lr=3e-4):
    matching = LitimMatching() if matching is None else matching
    if out_dir is None:
        suffix = "_only" if n_epochs == 0 else ""
        out_dir = matching.data_dir() + suffix
    out_dir = Path(out_dir)
    if initial_dir is None and (out_dir / "continuation_settings.json").exists():
        raise ValueError("use --continue-from to resume training in this directory")
    matching.save_or_check(out_dir)
    all_hist = {}

    global _n_epochs_base
    _n_epochs_base = int(n_epochs)

    n_rho_blocks = matching.n_rho_blocks
    n_sigma_blocks = matching.n_sigma_blocks

    # run all blocks if none specified in the arguments
    if rho_blocks is None:
        rho_blocks = range(n_rho_blocks)
    if sigma_blocks is None:
        sigma_blocks = range(n_sigma_blocks)

    # list holding the trained 2D models [irho][isigma]
    trained_grid_models = [[None]*n_sigma_blocks for _ in range(n_rho_blocks)]

    # --- helper: load the trained model of the given (irho, isigma) if it exists ---
    def try_load_models(r_idx, s_idx, data_dir=out_dir):
        r_start, r_end = matching.rho_bounds(r_idx)
        s_start, s_end = matching.sigma_bounds(s_idx)

        t_blocks = matching.t_blocks
        loaded = [None, None]

        for iblock, (t0, t1) in enumerate(t_blocks, start=1):
            # skip the second block if hp.skip_2nd is True
            if iblock == 2 and initial_dir is None and getattr(hp, 'skip_2nd', False):
                continue
            
            file_model = data_dir / f"model_higgs_singlet_u_rho{r_idx}_sig{s_idx}_block{iblock}.pt"
            if os.path.exists(file_model):
                loaded[iblock - 1] = load_trained_model(
                    file_model=file_model,
                    t0=t0, t1=t1,
                    rho0=r_start, rho1=r_end,
                    sigma0=s_start, sigma1=s_end, matching=matching
                )
            else:
                # if even one required block is missing, treat the load as incomplete
                return [None, None]
        return loaded
    # --------------------------------------------------------------------------

    for irho in rho_blocks:
        for isigma in sigma_blocks:
            # skip out-of-range specifications
            if not (0 <= irho < n_rho_blocks and 0 <= isigma < n_sigma_blocks):
                continue

            rho_start, rho_end = matching.rho_bounds(irho)
            rho_ov_min = rho_start if irho > 0 else None
            rho_ov_max = rho_start + matching.field_overlap if irho > 0 else None

            sigma_start, sigma_end = matching.sigma_bounds(isigma)
            sigma_ov_min = sigma_start if isigma > 0 else None
            sigma_ov_max = sigma_start + matching.field_overlap if isigma > 0 else None

            if initial_dir is None and matching.pretrain_epochs:
                epochs = (int(n_epochs * hp.epoch_1to2), n_epochs)
                for block, expected in enumerate(epochs, start=1):
                    path = out_dir / f"checkpoint_higgs_singlet_u_rho{irho}_sig{isigma}_block{block}.pt"
                    if path.is_file() and torch.load(path, map_location="cpu")["n_epochs"] != expected:
                        raise ValueError(f"FRG epoch count differs from {path}; use a separate run directory")

            # 1. skip if this block itself is already trained
            current_models = try_load_models(irho, isigma)
            if current_models[0] is not None:
                print(f"\n--- rho block {irho} | sigma block {isigma} already trained; loading and skipping ---")
                trained_grid_models[irho][isigma] = current_models
                continue

            print(f"\n===== rho block {irho}: [{rho_start:.3f}, {rho_end:.3f}] | sigma block {isigma}: [{sigma_start:.3f}, {sigma_end:.3f}] =====")

            # 2. obtain the left (irho-1) and bottom (isigma-1) boundary models, loading as needed
            left_models = [None, None]
            if irho > 0:
                left_models = trained_grid_models[irho - 1][isigma]
                if left_models is None or left_models[0] is None:
                    print(f"  --> loading the trained model of the left boundary (rho={irho-1}, sig={isigma}) from disk")
                    neighbor_dir = initial_dir if initial_dir is not None and irho - 1 not in rho_blocks else out_dir
                    left_models = try_load_models(irho - 1, isigma, neighbor_dir)
                    trained_grid_models[irho - 1][isigma] = left_models
                    if left_models[0] is None:
                        print(f"  Warning: left-boundary model not found (rho={irho-1}, sig={isigma})")

            bottom_models = [None, None]
            if isigma > 0:
                bottom_models = trained_grid_models[irho][isigma - 1]
                if bottom_models is None or bottom_models[0] is None:
                    print(f"  --> loading the trained model of the bottom boundary (rho={irho}, sig={isigma-1}) from disk")
                    neighbor_dir = initial_dir if initial_dir is not None and isigma - 1 not in sigma_blocks else out_dir
                    bottom_models = try_load_models(irho, isigma - 1, neighbor_dir)
                    trained_grid_models[irho][isigma - 1] = bottom_models
                    if bottom_models[0] is None:
                        print(f"  Warning: bottom-boundary model not found (rho={irho}, sig={isigma-1})")

            if rho_ov_min is not None:
                print(f"      Overlap Left (rho) : [{rho_ov_min:.3f}, {rho_ov_max:.3f}]")
            if sigma_ov_min is not None:
                print(f"      Overlap Bottom (sigma) : [{sigma_ov_min:.3f}, {sigma_ov_max:.3f}]")

            hist_list, trained_models = train_rho_sigma_window_joint(
                irho=irho,
                isigma=isigma,
                rho_min=rho_start,
                rho_max=rho_end,
                sigma_min=sigma_start,
                sigma_max=sigma_end,
                rho_ov_min=rho_ov_min,
                rho_ov_max=rho_ov_max,
                sigma_ov_min=sigma_ov_min,
                sigma_ov_max=sigma_ov_max,
                model_left_blocks=left_models,
                model_bottom_blocks=bottom_models,
                w_overlap=1e-2,
                matching=matching,
                out_dir=out_dir,
                initial_dir=initial_dir,
                base_lr=base_lr,
            )

            all_hist[f"rho{irho}_sig{isigma}"] = hist_list
            trained_grid_models[irho][isigma] = trained_models

    return all_hist


def continue_rho_sigma(src_dir, n_epochs, rho_blocks=None, sigma_blocks=None, *,
                       matching, out_dir=None, base_lr=3e-5):
    """Start a new FRG schedule from the saved weights of each time block."""
    import fcntl

    if n_epochs < 1:
        raise ValueError("--epochs must be positive for additional training")
    if not np.isfinite(base_lr) or base_lr < hp.eta_min:
        raise ValueError(f"--continue-lr must be finite and at least {hp.eta_min:g}")
    source = Path(src_dir).resolve()
    output = Path(out_dir or source.with_name(f"{source.name}_add{n_epochs}")).resolve()
    if output.is_relative_to(source):
        raise ValueError("--out-dir must be outside the source model directory")
    matching.save_or_check(source, create=False)
    rho_blocks = range(matching.n_rho_blocks) if rho_blocks is None else rho_blocks
    sigma_blocks = range(matching.n_sigma_blocks) if sigma_blocks is None else sigma_blocks

    # A selected rectangle can border cells whose weights stay fixed.
    required_cells = {(rho, sigma) for rho in rho_blocks for sigma in sigma_blocks}
    if rho_blocks.start:
        required_cells.update((rho_blocks.start - 1, sigma) for sigma in sigma_blocks)
    if sigma_blocks.start:
        required_cells.update((rho, sigma_blocks.start - 1) for rho in rho_blocks)
    for rho, sigma in sorted(required_cells):
        for block in range(1, len(matching.t_blocks) + 1):
            path = source / f"model_higgs_singlet_u_rho{rho}_sig{sigma}_block{block}.pt"
            if not path.is_file():
                raise ValueError(f"source model is missing: {path}")

    settings = {
        "source": str(source),
        "epochs": n_epochs,
        "base_lr": base_lr,
        "eta_min": hp.eta_min,
        "rho_blocks": list(rho_blocks),
        "sigma_blocks": list(sigma_blocks),
    }
    output.mkdir(parents=True, exist_ok=True)
    # Acquire the lock before the first write so simultaneous initializations
    # cannot read incomplete settings or modify each other's checkpoints.
    directory_fd = os.open(output, os.O_RDONLY)
    try:
        try:
            fcntl.flock(directory_fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise ValueError(f"another continuation is using {output}") from exc

        settings_path = output / "continuation_settings.json"
        pending_settings = settings_path.with_suffix(".tmp")
        if settings_path.exists():
            if json.loads(settings_path.read_text()) != settings:
                raise ValueError(f"continuation settings differ in {settings_path}")
        elif any(path.name not in {"litim_settings.json", pending_settings.name} for path in output.iterdir()):
            raise ValueError(f"--out-dir already contains another run: {output}")

        matching.save_or_check(output)
        if not settings_path.exists():
            pending_settings.write_text(json.dumps(settings, indent=2) + "\n")
            pending_settings.replace(settings_path)

        return train_rho_sigma(
            n_epochs, rho_blocks=rho_blocks, sigma_blocks=sigma_blocks,
            matching=matching, out_dir=output, initial_dir=source, base_lr=base_lr,
        )
    finally:
        os.close(directory_fd)


# ============================================================
# Main 2D Loop (round 2: a smoothing pass that also includes interface continuity on the right/top boundaries)
# ============================================================

def train_rho_sigma_window_joint_round2(
    irho,
    isigma,
    rho_min,
    rho_max,
    sigma_min,
    sigma_max,
    src_dir,
    out_dir,
    rho_ov_min=None,
    rho_ov_max=None,
    sigma_ov_min=None,
    sigma_ov_max=None,
    rho_ov_min2=None,
    rho_ov_max2=None,
    sigma_ov_min2=None,
    sigma_ov_max2=None,
    model_left_blocks=None,
    model_bottom_blocks=None,
    model_right_blocks=None,
    model_top_blocks=None,
    w_overlap=1.0,
    *, matching,
):
    w_bc1 = hp.w_bc1
    w_bc2 = hp.w_bc2
    w_consist = hp.w_consist
    w_pde = hp.w_pde
    w_weak = hp.w_weak
    w_overlap = hp.w_overlap
    epoch_1to2 = hp.epoch_1to2

    if model_left_blocks is None:
        model_left_blocks = [None, None]
    if model_bottom_blocks is None:
        model_bottom_blocks = [None, None]
    if model_right_blocks is None:
        model_right_blocks = [None, None]
    if model_top_blocks is None:
        model_top_blocks = [None, None]

    has_left_interface = (rho_ov_min is not None) and all(m is not None for m in model_left_blocks)
    has_bottom_interface = (sigma_ov_min is not None) and all(m is not None for m in model_bottom_blocks)
    has_right_interface = (rho_ov_min2 is not None) and all(m is not None for m in model_right_blocks)
    has_top_interface = (sigma_ov_min2 is not None) and all(m is not None for m in model_top_blocks)

    # enable the overlap loss if any interface is present
    w_ov_actual = w_overlap if (
        has_left_interface or has_bottom_interface or has_right_interface or has_top_interface
    ) else 0.0

    t_blocks = matching.t_blocks

    n_epochs_blocks = [
        int(_n_epochs_base*epoch_1to2),
        int(_n_epochs_base),
    ]

    w_bc_blocks = [
        w_bc1,
        w_bc2,
    ]

    trained_models = []
    all_hist_local = []

    model_prev = None
    prev_model_file = None

    for iblock, ((t0, t1), n_epochs, w_bc_now) in enumerate(
        zip(t_blocks, n_epochs_blocks, w_bc_blocks), start=1
    ):
        base = BaseNet().to(device)
        model = WrappedPotentialNet(
            base,
            T_min=t0, T_max=t1,
            Rho_min=rho_min, Rho_max=rho_max,
            Sigma_min=sigma_min, Sigma_max=sigma_max, matching=matching
        ).to(device)

        if prev_model_file is not None:
            model.load_state_dict(torch.load(prev_model_file, map_location=device))
        else:
            # warm-start from the trained weights of the same cell and same block from round 1 (src_dir)
            warm_file = f"{src_dir}/model_higgs_singlet_u_rho{irho}_sig{isigma}_block{iblock}.pt"
            if os.path.exists(warm_file):
                model.load_state_dict(torch.load(warm_file, map_location=device))

        if model_compile:
            model = torch.compile(model, mode="default")

        file_model = f"{out_dir}/model_higgs_singlet_u_rho{irho}_sig{isigma}_block{iblock}.pt"
        file_hist = f"{out_dir}/history_higgs_singlet_u_rho{irho}_sig{isigma}_block{iblock}.npy"
        file_ckpt = f"{out_dir}/checkpoint_higgs_singlet_u_rho{irho}_sig{isigma}_block{iblock}.pt"

        hist = train_one_block_joint_2d(
            model=model,
            n_epochs=n_epochs,
            n_res=int(7168),
            base_lr=3e-4,
            loop=1.0,
            model_prev=model_prev,
            model_left=model_left_blocks[iblock - 1] if has_left_interface else None,
            rho_ov_min=rho_ov_min,
            rho_ov_max=rho_ov_max,
            model_bottom=model_bottom_blocks[iblock - 1] if has_bottom_interface else None,
            sigma_ov_min=sigma_ov_min,
            sigma_ov_max=sigma_ov_max,
            model_right=model_right_blocks[iblock - 1] if has_right_interface else None,
            rho_ov_min2=rho_ov_min2,
            rho_ov_max2=rho_ov_max2,
            model_top=model_top_blocks[iblock - 1] if has_top_interface else None,
            sigma_ov_min2=sigma_ov_min2,
            sigma_ov_max2=sigma_ov_max2,
            rho_min=rho_min,     # needed when computing bottom
            rho_max=rho_max,
            t_min=t0,
            t_max=t1,
            sigma_min=sigma_min,
            sigma_max=sigma_max,
            n_bc=int(4096),
            n_interface=int(2048),
            w_pde=w_pde,
            w_bc=w_bc_now,
            w_overlap=w_ov_actual,
            w_weak=w_weak,
            w_consist=w_consist,
            save_name_model=file_model,
            save_name_hist=file_hist,
            save_name_ckpt=file_ckpt,
            resume_ckpt=file_ckpt if os.path.exists(file_ckpt) else None,
            ckpt_every=200
        )

        all_hist_local.append(hist)

        loaded_model = load_trained_model(
            file_model=file_model,
            t0=t0, t1=t1,
            rho0=rho_min, rho1=rho_max,
            sigma0=sigma_min, sigma1=sigma_max, matching=matching
        )
        trained_models.append(loaded_model)
        model_prev = loaded_model
        prev_model_file = file_model

        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    return all_hist_local, trained_models


def train_rho_sigma_round2(
    n_epochs=1000,
    rho_blocks=None,
    sigma_blocks=None,
    src_dir=None,
    out_dir=None,
    *, matching=None,
):
    """Round-2 pass: warm-start from the two time blocks of each field cell completed in
    round 1 (src_dir) as the initial guess, and retrain with the previously
    unimposed right/top interface-continuity loss added. The output goes to
    out_dir, separate from src_dir; the contents of src_dir are never modified.
    """
    all_hist = {}

    global _n_epochs_base
    _n_epochs_base = int(n_epochs)

    matching = LitimMatching() if matching is None else matching
    src_dir = matching.data_dir() if src_dir is None else src_dir
    source_settings = LitimMatching.load(src_dir)
    if source_settings is not None:
        matching = replace(matching, pretrain_epochs=source_settings.pretrain_epochs)
    out_dir = matching.data_dir(round_number=2) if out_dir is None else out_dir
    if Path(src_dir).resolve() == Path(out_dir).resolve():
        raise ValueError("round 2 requires a separate output directory")
    matching.save_or_check(src_dir, create=False)
    matching.save_or_check(out_dir)

    n_rho_blocks = matching.n_rho_blocks
    n_sigma_blocks = matching.n_sigma_blocks

    if rho_blocks is None:
        rho_blocks = range(n_rho_blocks)
    if sigma_blocks is None:
        sigma_blocks = range(n_sigma_blocks)

    # list holding the round-2 trained models [irho][isigma]
    trained_grid_models = [[None]*n_sigma_blocks for _ in range(n_rho_blocks)]

    def try_load_models_from(r_idx, s_idx, data_dir):
        r_start, r_end = matching.rho_bounds(r_idx)
        s_start, s_end = matching.sigma_bounds(s_idx)

        t_blocks = matching.t_blocks
        loaded = [None, None]

        for iblock, (t0, t1) in enumerate(t_blocks, start=1):
            if iblock == 2 and getattr(hp, 'skip_2nd', False):
                continue

            file_model = f"{data_dir}/model_higgs_singlet_u_rho{r_idx}_sig{s_idx}_block{iblock}.pt"
            if os.path.exists(file_model):
                loaded[iblock - 1] = load_trained_model(
                    file_model=file_model,
                    t0=t0, t1=t1,
                    rho0=r_start, rho1=r_end,
                    sigma0=s_start, sigma1=s_end, matching=matching
                )
            else:
                # if even one required block is missing, treat the load as incomplete
                return [None, None]
        return loaded

    for irho in rho_blocks:
        for isigma in sigma_blocks:
            if not (0 <= irho < n_rho_blocks and 0 <= isigma < n_sigma_blocks):
                continue

            rho_start, rho_end = matching.rho_bounds(irho)
            rho_ov_min = rho_start if irho > 0 else None
            rho_ov_max = rho_start + matching.field_overlap if irho > 0 else None
            rho_ov_min2 = rho_end - matching.field_overlap if irho < n_rho_blocks - 1 else None
            rho_ov_max2 = rho_end if irho < n_rho_blocks - 1 else None

            sigma_start, sigma_end = matching.sigma_bounds(isigma)
            sigma_ov_min = sigma_start if isigma > 0 else None
            sigma_ov_max = sigma_start + matching.field_overlap if isigma > 0 else None
            sigma_ov_min2 = sigma_end - matching.field_overlap if isigma < n_sigma_blocks - 1 else None
            sigma_ov_max2 = sigma_end if isigma < n_sigma_blocks - 1 else None

            # 1. if this cell is already trained in round 2 (out_dir), load and skip
            current_models = try_load_models_from(irho, isigma, out_dir)
            if current_models[0] is not None:
                print(f"\n--- [round2] rho block {irho} | sigma block {isigma} already trained; loading and skipping ---")
                trained_grid_models[irho][isigma] = current_models
                continue

            # 2. check that the warm-start source (round 1 src_dir) exists; skip this cell if not
            warm_file0 = f"{src_dir}/model_higgs_singlet_u_rho{irho}_sig{isigma}_block1.pt"
            if not os.path.exists(warm_file0):
                print(f"  Warning: round-1 model not found (rho={irho}, sig={isigma}). "
                      f"Skipping this cell: {warm_file0}")
                continue

            print(f"\n===== [round2] rho block {irho}: [{rho_start:.3f}, {rho_end:.3f}] | "
                  f"sigma block {isigma}: [{sigma_start:.3f}, {sigma_end:.3f}] =====")

            # 3. the left (irho-1) and bottom (isigma-1) cells should already be retrained in this round-2 pass, so take them from out_dir
            left_models = [None, None]
            if irho > 0:
                left_models = trained_grid_models[irho - 1][isigma]
                if left_models is None or left_models[0] is None:
                    print(f"  --> loading the round-2 model of the left boundary (rho={irho-1}, sig={isigma}) from disk")
                    left_models = try_load_models_from(irho - 1, isigma, out_dir)
                    trained_grid_models[irho - 1][isigma] = left_models
                    if left_models[0] is None:
                        print(f"  Warning: round-2 left-boundary model not found (rho={irho-1}, sig={isigma})")

            bottom_models = [None, None]
            if isigma > 0:
                bottom_models = trained_grid_models[irho][isigma - 1]
                if bottom_models is None or bottom_models[0] is None:
                    print(f"  --> loading the round-2 model of the bottom boundary (rho={irho}, sig={isigma-1}) from disk")
                    bottom_models = try_load_models_from(irho, isigma - 1, out_dir)
                    trained_grid_models[irho][isigma - 1] = bottom_models
                    if bottom_models[0] is None:
                        print(f"  Warning: round-2 bottom-boundary model not found (rho={irho}, sig={isigma-1})")

            # 4. the right (irho+1) and top (isigma+1) cells are not yet processed in round 2 in this sweep order, so reference the fixed round-1 (src_dir) versions
            right_models = [None, None]
            if irho < n_rho_blocks - 1:
                right_models = try_load_models_from(irho + 1, isigma, src_dir)
                if right_models[0] is None:
                    print(f"  Warning: round-1 right-boundary model not found (rho={irho+1}, sig={isigma})")

            top_models = [None, None]
            if isigma < n_sigma_blocks - 1:
                top_models = try_load_models_from(irho, isigma + 1, src_dir)
                if top_models[0] is None:
                    print(f"  Warning: round-1 top-boundary model not found (rho={irho}, sig={isigma+1})")

            if rho_ov_min is not None:
                print(f"      Overlap Left   (rho)   : [{rho_ov_min:.3f}, {rho_ov_max:.3f}]")
            if sigma_ov_min is not None:
                print(f"      Overlap Bottom (sigma) : [{sigma_ov_min:.3f}, {sigma_ov_max:.3f}]")
            if rho_ov_min2 is not None:
                print(f"      Overlap Right  (rho)   : [{rho_ov_min2:.3f}, {rho_ov_max2:.3f}]")
            if sigma_ov_min2 is not None:
                print(f"      Overlap Top    (sigma) : [{sigma_ov_min2:.3f}, {sigma_ov_max2:.3f}]")

            hist_list, trained_models = train_rho_sigma_window_joint_round2(
                irho=irho,
                isigma=isigma,
                rho_min=rho_start,
                rho_max=rho_end,
                sigma_min=sigma_start,
                sigma_max=sigma_end,
                src_dir=src_dir,
                out_dir=out_dir,
                rho_ov_min=rho_ov_min,
                rho_ov_max=rho_ov_max,
                sigma_ov_min=sigma_ov_min,
                sigma_ov_max=sigma_ov_max,
                rho_ov_min2=rho_ov_min2,
                rho_ov_max2=rho_ov_max2,
                sigma_ov_min2=sigma_ov_min2,
                sigma_ov_max2=sigma_ov_max2,
                model_left_blocks=left_models,
                model_bottom_blocks=bottom_models,
                model_right_blocks=right_models,
                model_top_blocks=top_models,
                w_overlap=1e-2,
                matching=matching,
            )

            all_hist[f"rho{irho}_sig{isigma}"] = hist_list
            trained_grid_models[irho][isigma] = trained_models

    return all_hist
