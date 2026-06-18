"""
physics.py — Campo di velocità analitico di Lamb-Oseen (multi-vortice).

"""
from __future__ import annotations
import math
from typing import Sequence, Tuple
import numpy as np
import torch


# Versione NumPy 

def lamb_oseen_velocity_np(
    x: np.ndarray,
    y: np.ndarray,
    t: float,
    vortices: Sequence[Tuple[float, float, float]],
    nu: float,
) -> Tuple[np.ndarray, np.ndarray]:

    t_safe = max(float(t), 1e-6)
    ux = np.zeros_like(np.asarray(x, dtype=np.float64))
    uy = np.zeros_like(np.asarray(y, dtype=np.float64))
    for gamma, x0, y0 in vortices:
        dx = x - x0
        dy = y - y0
        r2 = dx * dx + dy * dy + 1e-12
        factor = gamma / (2.0 * math.pi * r2) * (1.0 - np.exp(-r2 / (4.0 * nu * t_safe)))
        ux += -dy * factor
        uy += dx * factor
    return ux, uy


# Versione con torchh
class TrueLambOseenField(torch.nn.Module):
    def __init__(self, centers: torch.Tensor, gammas: torch.Tensor, nu: float, t_eps: float = 1e-6):
        super().__init__()
        assert centers.ndim == 2 and centers.shape[1] == 2
        assert gammas.ndim == 1 and gammas.shape[0] == centers.shape[0]
        self.register_buffer("centers", centers)
        self.register_buffer("gammas", gammas)
        self.nu = float(nu)
        self.t_eps = float(t_eps)

    def forward(self, t: torch.Tensor, state: torch.Tensor) -> torch.Tensor:
        B = state.shape[0]
        r = state.view(B, 1, 2) - self.centers.view(1, -1, 2)        # [B,K,2]
        r2 = torch.sum(r * r, dim=-1).clamp_min(1e-12)               # [B,K]
        r_perp = torch.stack([-r[..., 1], r[..., 0]], dim=-1)        # [B,K,2]
        t_safe = torch.clamp(t, min=self.t_eps)
        factor = 1.0 - torch.exp(-r2 / (4.0 * self.nu * t_safe))     # [B,K]
        coeff = (self.gammas.view(1, -1) / (2.0 * math.pi)) * factor / r2
        return (coeff.unsqueeze(-1) * r_perp).sum(dim=1)             # [B,2]


def vortices_to_tensors(
    vortices: Sequence[Tuple[float, float, float]],
    device="cpu",
    dtype=torch.float32,
) -> Tuple[torch.Tensor, torch.Tensor]:
    g = torch.tensor([v[0] for v in vortices], device=device, dtype=dtype)
    c = torch.tensor([[v[1], v[2]] for v in vortices], device=device, dtype=dtype)
    return c, g


def make_random_vortex_field(
    K: int,
    domain: float,
    gamma_min: float = 1.0,
    gamma_max: float = 5.0,
    gamma_mode: str = "random_signed",
    seed: int = 0,
    device="cpu",
    dtype=torch.float32,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Genera K vortici casuali (per i benchmark al variare di K)."""
    rng = np.random.default_rng(seed)
    centers = rng.uniform(-domain, domain, size=(K, 2))
    mags = rng.uniform(gamma_min, gamma_max, size=K)
    if gamma_mode == "random_signed":
        signs = rng.choice([-1.0, 1.0], size=K)
        gammas = mags * signs
    elif gamma_mode == "alt":
        signs = np.where(np.arange(K) % 2 == 0, 1.0, -1.0)
        gammas = mags * signs
    else:  # positive
        gammas = mags
    return (
        torch.tensor(centers, device=device, dtype=dtype),
        torch.tensor(gammas, device=device, dtype=dtype),
    )
