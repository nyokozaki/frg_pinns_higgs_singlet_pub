"""Spatial Litim inputs for the two-field PINN (Appendices D–F)."""

from dataclasses import asdict, dataclass, field
from functools import lru_cache
import json
from pathlib import Path

import numpy as np
from scipy.interpolate import RectBivariateSpline
import torch

from perturbation import config_params as physics
from running_couplings import K_IR_REF, K_UV, running_values, tree_params

from frg_discrete.frg_discrete.litim_eta import two_field_eta
from frg_discrete.frg_discrete.litim_thermal import thermal_potential
from frg_discrete.frg_discrete.uv_mass_matching import vacuum_shifts

k_uv = K_UV

FIELD_MAX = 1.75
FIELD_OVERLAP = 0.02
N_FIELD_BLOCKS = 3
LEGACY_FIELD_BLOCKS = 5


def field_block_bounds(index, n_blocks, width=None, overlap=FIELD_OVERLAP):
    """Return the lower and upper bounds of a cell along either field axis."""
    width = FIELD_MAX / n_blocks if width is None else width
    right = (index + 1)*width
    if index < n_blocks - 1:
        right += overlap
    return index*width, right


@dataclass(frozen=True)
class LitimMatching:
    temperature: float = physics.T_RAW if physics.finite_T else 0.0
    truncation: str = "lpa-prime"
    # Common count used by older callers and saved square grids.
    field_blocks: int = field(default=N_FIELD_BLOCKS, compare=False, repr=False)
    k_ir: float = K_IR_REF
    n_rho_blocks: int | None = None
    n_sigma_blocks: int | None = None
    t_sampling: str = "mixed"
    pretrain_epochs: int = 0

    def __post_init__(self):
        if not np.isfinite(self.temperature) or self.temperature < 0:
            raise ValueError("temperature must be finite and non-negative")
        if not np.isfinite(self.k_ir) or not 0 < self.k_ir < K_UV:
            raise ValueError(f"k_IR must be finite and between 0 and {K_UV:.6f} GeV")
        if self.truncation not in ("lpa", "lpa-prime"):
            raise ValueError(f"unknown truncation: {self.truncation}")
        if self.t_sampling not in ("mixed", "uniform"):
            raise ValueError(f"unknown RG-time sampling: {self.t_sampling}")
        if not isinstance(self.pretrain_epochs, int) or self.pretrain_epochs < 0:
            raise ValueError("pretrain_epochs must be a non-negative integer")
        for name in ("n_rho_blocks", "n_sigma_blocks"):
            count = getattr(self, name)
            if count is None:
                count = self.field_blocks
            if not isinstance(count, int) or count < 1:
                raise ValueError(f"{name} must be a positive integer")
            if count > FIELD_MAX / FIELD_OVERLAP:
                raise ValueError(f"block width for {name} must be at least the overlap width")
            object.__setattr__(self, name, count)
        if self.n_rho_blocks == self.n_sigma_blocks:
            object.__setattr__(self, "field_blocks", self.n_rho_blocks)

    @property
    def tau_uv(self):
        return self.temperature/k_uv

    @property
    def t_ir(self):
        return physics.t_range if self.k_ir == K_IR_REF else float(np.log(self.k_ir / K_UV))

    @property
    def t_blocks(self):
        midpoint = self.t_ir / 2
        return ((midpoint, 0.0), (self.t_ir, midpoint))

    @property
    def field_max(self):
        return FIELD_MAX * (K_IR_REF / self.k_ir)**2

    @property
    def field_overlap(self):
        return FIELD_OVERLAP * (K_IR_REF / self.k_ir)**2

    @property
    def rho_width(self):
        return self.field_max / self.n_rho_blocks

    @property
    def sigma_width(self):
        return self.field_max / self.n_sigma_blocks

    def rho_bounds(self, index):
        return field_block_bounds(index, self.n_rho_blocks, self.rho_width, self.field_overlap)

    def sigma_bounds(self, index):
        return field_block_bounds(index, self.n_sigma_blocks, self.sigma_width, self.field_overlap)

    def field_bounds(self, index):
        return self.rho_bounds(index)

    def data_dir(self, round_number=1):
        suffix = "_round2" if round_number == 2 else ""
        grid = f"{self.n_rho_blocks}x{self.n_sigma_blocks}"
        if self.k_ir != K_IR_REF:
            grid += "_kIR" + np.format_float_positional(float(self.k_ir), trim="-")
        if self.t_sampling == "uniform":
            grid += "_tuniform"
        if self.pretrain_epochs:
            grid += f"_pretrain{self.pretrain_epochs}"
        return f"data_UV_2D_litim_T{float(self.temperature)}_{self.truncation}_{grid}{suffix}"

    def save_or_check(self, data_dir, *, create=True):
        """Check run settings before loading any model or checkpoint."""
        path = Path(data_dir) / "litim_settings.json"
        if create:
            path.parent.mkdir(parents=True, exist_ok=True)
            if not path.exists() and not any(path.parent.iterdir()):
                try:
                    with path.open("x") as stream:
                        settings = asdict(self)
                        if self.n_rho_blocks != self.n_sigma_blocks:
                            settings.pop("field_blocks")
                        if not self.pretrain_epochs:
                            settings.pop("pretrain_epochs")
                        json.dump(settings, stream, indent=2)
                        stream.write("\n")
                except FileExistsError:
                    pass
        if self.load(data_dir) != self:
            raise ValueError(
                f"{data_dir} requires matching Litim temperature, truncation, IR endpoint, "
                f"field grid, RG-time sampling and pretraining epochs in {path.name}"
            )

    @classmethod
    def load(cls, data_dir):
        path = Path(data_dir) / "litim_settings.json"
        if path.is_file():
            settings = json.loads(path.read_text())
            if "n_rho_blocks" not in settings and "n_sigma_blocks" not in settings:
                settings.setdefault("field_blocks", LEGACY_FIELD_BLOCKS)
            return cls(**settings)
        return None


def _spectrum(rho, sigma, mass_h, mass_s, lam_h, lam_s, portal):
    gold = mass_h + 2*lam_h*rho + portal*sigma
    higgs = gold + 4*lam_h*rho
    singlet = mass_s + portal*rho + 6*lam_s*sigma
    mix = 2*portal*np.sqrt(rho*sigma)
    return gold, higgs, singlet, mix


def _matched_coefficients(parameters, couplings):
    mass_h, mass_s, lam_h, lam_s, portal = parameters
    shifts = vacuum_shifts(mass_h, lam_h, *couplings, x_s=mass_s, lam_s=lam_s, portal=portal)
    return np.asarray(parameters) + shifts


def _matched_potential(rho, sigma, parameters, couplings, coefficients, tau, *, k=None):
    rho_axis = np.asarray(rho, dtype=float)
    rho, sigma = np.broadcast_arrays(rho_axis, np.asarray(sigma, dtype=float))
    x_h, x_s, l_h, l_s, l_hs = coefficients
    vacuum = x_h*rho + x_s*sigma + l_h*rho**2 + l_s*sigma**2 + l_hs*rho*sigma
    if tau == 0.0 and k is None:
        return vacuum

    gold, higgs, singlet, mix = _spectrum(rho, sigma, *parameters)
    split = np.hypot(higgs-singlet, 2*mix)
    low = (higgs+singlet-split)/2
    if k is not None:
        for name, mass in (("Goldstone", gold), ("lower radial", low)):
            invalid = np.flatnonzero(~np.isfinite(mass) | (mass <= -1.0))
            if invalid.size:
                i = invalid[0]
                raise ValueError(
                    f"Litim pretraining requires 1 + M^2/k^2 > 0 for {name} at "
                    f"k={k:.6g} GeV, rho={rho.flat[i]:.6g}, sigma={sigma.flat[i]:.6g} "
                    f"(M^2/k^2={mass.flat[i]:.6g})"
                )
    if tau == 0.0:
        return vacuum
    modes = ((3, gold), (1, low), (1, (higgs+singlet+split)/2))
    # The gauge and top masses only depend on rho. Keep their quadrature on that axis.
    return vacuum + thermal_potential(rho_axis, modes, *couplings, tau, cutoff="litim")


def uv_potential(rho, sigma, tau_uv):
    """UV seed at t=0. The thermal spectrum uses unshifted UV curvatures."""
    couplings = running_values(0.)[:3]
    coefficients = _matched_coefficients(tree_params, couplings)
    return _matched_potential(rho, sigma, tree_params, couplings, coefficients, tau_uv)


@lru_cache(maxsize=4)
def _uv_spline(tau_uv, field_max=FIELD_MAX):
    # Chunk the shell quadrature and reuse one spline across all cells.
    axis = np.linspace(0., field_max, 257)
    rows = [uv_potential(rho[:, None], axis[None, :], tau_uv) for rho in np.array_split(axis, 17)]
    return RectBivariateSpline(axis, axis, np.concatenate(rows))


def perturbative_spline(t, matching):
    """Field spline for the projected one-loop potential at a fixed RG time."""
    if t == 0.0:
        return _uv_spline(matching.tau_uv, matching.field_max)

    k = K_UV*np.exp(t)
    g1, g2, yt, lam_h, lam_s, portal, mass_h, mass_s = running_values(t, k_ir=matching.k_ir)
    parameters = (mass_h/k**2, mass_s/k**2, lam_h, lam_s, portal)
    couplings = (g1, g2, yt)
    try:
        coefficients = _matched_coefficients(parameters, couplings)
    except ValueError as exc:
        raise ValueError(f"Litim pretraining at k={k:.6g} GeV, rho=0, sigma=0: {exc}") from exc

    tau = matching.temperature/k
    axis = matching.field_max*np.linspace(0.0, 1.0, 129)**2
    rows = [
        _matched_potential(rho[:, None], axis[None, :], parameters, couplings, coefficients, tau, k=k)
        for rho in np.array_split(axis, 9)
    ]
    return RectBivariateSpline(axis, axis, np.concatenate(rows))


@torch.no_grad()
def uv_slopes(rho, sigma, matching):
    rho_np, sigma_np = torch.stack((rho, sigma)).cpu().numpy().astype(np.float64, copy=False)
    spline = _uv_spline(matching.tau_uv, matching.field_max)
    slopes = np.stack((spline.ev(rho_np, sigma_np, dx=1), spline.ev(rho_np, sigma_np, dy=1)))
    return torch.as_tensor(slopes, dtype=rho.dtype, device=rho.device)


@torch.no_grad()
def flow_inputs(t, rho, sigma, matching):
    """Return gauge/Yukawa couplings and both projected etas at each point."""
    coords = torch.stack((t, rho, sigma)).cpu().numpy().astype(np.float64, copy=False)
    t_np, rho_np, sigma_np = coords.reshape(3, -1)
    g1, g2, yt, lam_h, lam_s, portal, mass_h, mass_s = running_values(t_np, k_ir=matching.k_ir)
    if matching.truncation == "lpa":
        eta_h = eta_s = np.zeros_like(t_np)
    else:
        k_sq = (k_uv*np.exp(t_np))**2
        spectrum = _spectrum(rho_np, sigma_np, mass_h/k_sq, mass_s/k_sq, lam_h, lam_s, portal)
        tau = matching.tau_uv*np.exp(-t_np)
        eta_h, eta_s = np.empty_like(t_np), np.empty_like(t_np)
        # At T=0 the continuum quadrature uses more frequency nodes.
        for start in range(0, t_np.size, 512):
            idx = slice(start, start+512)
            eta_h[idx], eta_s[idx] = two_field_eta(
                rho_np[idx], sigma_np[idx], *(value[idx] for value in spectrum),
                (g1[idx], g2[idx], yt[idx]), (lam_h[idx], lam_s[idx], portal[idx]), tau[idx],
            )
    values = np.stack((g1, g2, yt, eta_h, eta_s)).reshape((5, *t.shape))
    return torch.as_tensor(values, dtype=t.dtype, device=t.device)
