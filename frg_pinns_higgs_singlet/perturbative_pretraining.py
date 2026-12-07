"""Supervised initialization of a matched two-field model."""

from functools import lru_cache
from itertools import product
from time import perf_counter

import numpy as np
import torch

from litim_matching import perturbative_spline


FIELD_DERIVATIVES = ((1, 0), (0, 1), (2, 0), (0, 2), (1, 1))
CELL_CORNERS = np.array(list(product((0.0, 1.0), repeat=2)))


@lru_cache(maxsize=2)
def _teacher_tables(matching):
    started = perf_counter()
    tables = {}
    for t_min, t_max in matching.t_blocks:
        for t in np.linspace(t_min, t_max, 17):
            if t not in tables:
                tables[t] = perturbative_spline(t, matching)
    print(f"Built perturbative teacher at {len(tables)} RG times in {perf_counter() - started:.2f}s", flush=True)
    return tables


def _cell_dataset(model, tables, rng, points_per_time, corners):
    coords, targets = [], []
    rho_center = (model.Rho_min + model.Rho_max)/2
    sigma_center = (model.Sigma_min + model.Sigma_max)/2
    for t in np.linspace(model.T_min, model.T_max, 17):
        spline = tables[t]
        fields = np.vstack((corners, rng.random((points_per_time - len(corners), 2))))
        rho = model.Rho_min + (model.Rho_max - model.Rho_min)*fields[:, 0]
        sigma = model.Sigma_min + (model.Sigma_max - model.Sigma_min)*fields[:, 1]
        coords.append(np.column_stack((np.full(points_per_time, model.scale_t(t)), 2*fields - 1)))
        targets.append(np.column_stack((
            spline.ev(rho, sigma) - spline.ev(rho_center, sigma_center),
            *(spline.ev(rho, sigma, dx=dx, dy=dy) for dx, dy in FIELD_DERIVATIVES),
        )))
    parameter = next(model.parameters())
    return tuple(torch.as_tensor(np.concatenate(values), dtype=parameter.dtype, device=parameter.device)
                 for values in (coords, targets))


def _teacher_loss(model, coords, targets):
    t, rho, sigma = coords.split(1, dim=1)
    u, *derivatives = model(t, rho, sigma)
    center = torch.zeros_like(t)
    u_center = model(t, center, center)[0]
    predictions = torch.cat((u - u_center, *derivatives), dim=1)
    return (predictions - targets).square().mean()


def pretrain_block(model, epochs, lr):
    tables = _teacher_tables(model.matching)
    started = perf_counter()
    rng = np.random.default_rng(1234)
    coords, targets = _cell_dataset(model, tables, rng, 128, CELL_CORNERS)
    validation = _cell_dataset(model, tables, rng, 16, CELL_CORNERS[:0])
    generator = torch.Generator(device=coords.device).manual_seed(1234)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    model.train()
    with torch.no_grad():
        before = _teacher_loss(model, *validation).item()
    for _ in range(epochs):
        idx = torch.randint(len(coords), (512,), generator=generator, device=coords.device)
        optimizer.zero_grad()
        loss = _teacher_loss(model, coords[idx], targets[idx])
        loss.backward()
        optimizer.step()
    with torch.no_grad():
        after = _teacher_loss(model, *validation).item()
    if not np.isfinite(after):
        raise RuntimeError("non-finite perturbative pretraining loss")
    print(f"Pretraining {epochs} epochs on t=[{model.T_min:.5f}, {model.T_max:.5f}]: "
          f"validation MSE {before:.4e} -> {after:.4e} "
          f"in {perf_counter() - started:.2f}s", flush=True)
