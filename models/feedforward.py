"""
models/feedforward.py — Surrogato FeedForward (Sez. 5).
"""
from __future__ import annotations
import torch
import torch.nn as nn


class FeedForward(nn.Module):
    def __init__(self, hidden: int = 128, n_hidden: int = 3):
        super().__init__()
        layers = [nn.Linear(3, hidden), nn.Tanh()]
        for _ in range(n_hidden - 1):
            layers += [nn.Linear(hidden, hidden), nn.Tanh()]
        layers += [nn.Linear(hidden, 2)]
        self.net = nn.Sequential(*layers)

    def forward(self, xyt: torch.Tensor) -> torch.Tensor:
        """xyt: [B,3] -> [B,2]."""
        return self.net(xyt)

    @torch.no_grad()
    def velocity(self, x: torch.Tensor, y: torch.Tensor, t: float) -> torch.Tensor:
        """Comodità: valuta il campo su punti (x,y) a tempo t fissato. [N] -> [N,2]."""
        t_col = torch.full_like(x, float(t))
        return self.net(torch.stack([x, y, t_col], dim=-1))
    
if __name__ == "__main__":
    pass
