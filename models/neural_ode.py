"""
models/neural_ode.py — Neural ODE (Sez. 4 e 6).

`ODEFunc` è il campo vettoriale appreso  dr/dt = f_theta(r, t).
`NeuralODE` lo integra con torchdiffeq.odeint.
"""
from __future__ import annotations
import torch
import torch.nn as nn

try:
    from torchdiffeq import odeint_adjoint as odeint   # memoria-efficiente
except Exception:                                       # pragma: no cover
    from torchdiffeq import odeint

import config


class ODEFunc(nn.Module):
    """Campo vettoriale: input (x, y, t) -> (vx, vy)."""
    def __init__(self, hidden: int = config.HIDDEN):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(3, hidden), nn.Tanh(),
            nn.Linear(hidden, hidden), nn.Tanh(),
            nn.Linear(hidden, 2),
        )
        for m in self.net:
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight, gain=nn.init.calculate_gain("tanh"))
                nn.init.zeros_(m.bias)

    def forward(self, t: torch.Tensor, state: torch.Tensor) -> torch.Tensor:
        B = state.shape[0]
        t_feat = t.expand(B, 1)
        return self.net(torch.cat([state, t_feat], dim=-1))


class NeuralODE(nn.Module):
    def __init__(self, hidden: int = config.HIDDEN,
                 rtol: float = config.ODE_SOLVER["rtol"],
                 atol: float = config.ODE_SOLVER["atol"],
                 method: str = config.ODE_SOLVER["method"]):
        super().__init__()
        self.func = ODEFunc(hidden=hidden)
        self.rtol, self.atol, self.method = rtol, atol, method

    def forward(self, r0: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        """r0 [B,2], t [T] -> traiettoria [B,T,2]."""
        traj = odeint(self.func, r0, t, rtol=self.rtol, atol=self.atol, method=self.method)
        return traj.transpose(0, 1)

    @torch.no_grad()
    def rollout(self, r0: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        return self.forward(r0, t)
