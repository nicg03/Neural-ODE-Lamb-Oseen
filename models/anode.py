"""
models/anode.py — Augmented Neural ODE (Sez. 4.1).

"""
from __future__ import annotations
from typing import Literal
import torch
import torch.nn as nn

try:
    from torchdiffeq import odeint_adjoint as odeint
except Exception:                                      
    from torchdiffeq import odeint

import config


class ODEFuncAug(nn.Module):
    def __init__(self, hidden: int, aug_dim: int,
                 aug_dynamics: Literal["static", "learned"] = "learned"):
        super().__init__()
        in_dim = 2 + aug_dim + 1          # x, y + a + t
        self.aug_dim = aug_dim
        self.net_xy = nn.Sequential(
            nn.Linear(in_dim, hidden), nn.Tanh(),
            nn.Linear(hidden, hidden), nn.Tanh(),
            nn.Linear(hidden, 2),
        )
        if aug_dynamics == "learned":
            self.net_a = nn.Sequential(
                nn.Linear(in_dim, hidden), nn.Tanh(),
                nn.Linear(hidden, hidden), nn.Tanh(),
                nn.Linear(hidden, aug_dim),
            )
        else:
            self.net_a = None
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight, gain=nn.init.calculate_gain("tanh"))
                nn.init.zeros_(m.bias)

    def forward(self, t: torch.Tensor, state: torch.Tensor) -> torch.Tensor:
        B = state.shape[0]
        inp = torch.cat([state, t.expand(B, 1)], dim=-1)
        v_xy = self.net_xy(inp)
        if self.net_a is None:
            v_a = torch.zeros(B, self.aug_dim, device=state.device, dtype=state.dtype)
        else:
            v_a = self.net_a(inp)
        return torch.cat([v_xy, v_a], dim=-1)


class AugmentedNeuralODE(nn.Module):
    def __init__(self, hidden: int = config.HIDDEN,
                 aug_dim: int = config.ANODE_CONFIG["aug_dim"],
                 aug_init: Literal["zeros", "mlp"] = config.ANODE_CONFIG["aug_init"],
                 aug_dynamics: Literal["static", "learned"] = config.ANODE_CONFIG["aug_dynamics"],
                 rtol: float = config.ODE_SOLVER["rtol"],
                 atol: float = config.ODE_SOLVER["atol"],
                 method: str = config.ODE_SOLVER["method"]):
        super().__init__()
        self.func = ODEFuncAug(hidden=hidden, aug_dim=aug_dim, aug_dynamics=aug_dynamics)
        self.rtol, self.atol, self.method = rtol, atol, method
        self.aug_dim, self.aug_init = aug_dim, aug_init
        if aug_init == "mlp":
            self.enc = nn.Sequential(nn.Linear(2, hidden), nn.Tanh(), nn.Linear(hidden, aug_dim))
            for m in self.enc:
                if isinstance(m, nn.Linear):
                    nn.init.xavier_uniform_(m.weight, gain=nn.init.calculate_gain("tanh"))
                    nn.init.zeros_(m.bias)
        else:
            self.enc = None

    def _concat_aug(self, r0: torch.Tensor) -> torch.Tensor:
        B = r0.shape[0]
        a0 = self.enc(r0) if self.enc is not None else \
            torch.zeros(B, self.aug_dim, device=r0.device, dtype=r0.dtype)
        return torch.cat([r0, a0], dim=-1)

    def forward(self, r0: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        s0 = self._concat_aug(r0)
        traj = odeint(self.func, s0, t, rtol=self.rtol, atol=self.atol, method=self.method)
        return traj.transpose(0, 1)[..., :2]

    @torch.no_grad()
    def rollout(self, r0: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        return self.forward(r0, t)

    @torch.no_grad()
    def velocity_on_grid(self, X, Y, t: float, device="cpu"):
        """Campo (ux,uy) sulle prime 2 componenti, su griglia X,Y (numpy)."""
        import numpy as np
        pts = np.stack([X.ravel(), Y.ravel()], axis=1).astype("float32")
        r = torch.from_numpy(pts).to(device)
        s = self._concat_aug(r)
        inp = torch.cat([s, torch.full((s.shape[0], 1), float(t), device=device)], dim=-1)
        v = self.func.net_xy(inp).cpu().numpy()
        return v[:, 0].reshape(X.shape), v[:, 1].reshape(Y.shape)
