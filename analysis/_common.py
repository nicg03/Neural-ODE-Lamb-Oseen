"""
analysis/_common.py — Utility condivise dagli script di analisi.


"""
from __future__ import annotations
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

from typing import Optional, Tuple
import numpy as np
import torch

import config
from models.feedforward import FeedForward
from models.neural_ode import NeuralODE, ODEFunc
from models.anode import AugmentedNeuralODE


def load_ff(device="cpu") -> Optional[FeedForward]:
    p = config.PATHS["ff_ckpt"]
    if not p.exists():
        print("[load] FF mancante:", p); return None
    blob = torch.load(p, map_location=device)
    n_hidden = blob.get("n_hidden", config.FF_HIDDEN_LAYERS)
    m = FeedForward(hidden=config.HIDDEN, n_hidden=n_hidden).to(device)
    m.load_state_dict(blob["model_state_dict"]); m.eval()
    return m


def load_node(device="cpu") -> Optional[NeuralODE]:
    p = config.PATHS["node_ckpt"]
    if not p.exists():
        print("[load] NODE mancante:", p); return None
    m = NeuralODE().to(device)
    m.load_state_dict(torch.load(p, map_location=device)); m.eval()
    return m


def load_anode(device="cpu") -> Optional[AugmentedNeuralODE]:
    p = config.PATHS["anode_ckpt"]
    if not p.exists():
        print("[load] ANODE mancante:", p); return None
    m = AugmentedNeuralODE().to(device)
    m.load_state_dict(torch.load(p, map_location=device)); m.eval()
    return m


@torch.no_grad()
def ff_field_on_grid(ff, X, Y, t, device="cpu"):
    pts = np.stack([X.ravel(), Y.ravel(), np.full(X.size, t)], axis=1).astype("float32")
    v = ff(torch.from_numpy(pts).to(device)).cpu().numpy()
    return v[:, 0].reshape(X.shape), v[:, 1].reshape(Y.shape)


@torch.no_grad()
def node_field_on_grid(node, X, Y, t, device="cpu"):
    r = torch.from_numpy(np.stack([X.ravel(), Y.ravel()], axis=1).astype("float32")).to(device)
    v = node.func(torch.tensor(float(t), device=device), r).cpu().numpy()
    return v[:, 0].reshape(X.shape), v[:, 1].reshape(Y.shape)


def div_and_vorticity(ux: np.ndarray, uy: np.ndarray, grid: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    dx = float(grid[1] - grid[0])
    div = np.gradient(ux, dx, axis=1) + np.gradient(uy, dx, axis=0)
    vort = np.gradient(uy, dx, axis=1) - np.gradient(ux, dx, axis=0)
    return div, vort



@torch.no_grad()
def rollout_ff(ff, r0: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
    device = r0.device
    B = r0.shape[0]
    traj = torch.zeros(B, t.numel(), 2, device=device)
    traj[:, 0, :] = r0
    for i in range(t.numel() - 1):
        ti = t[i].item(); h = (t[i + 1] - t[i]).item()

        def f(ts, y):
            inp = torch.cat([y, torch.full((B, 1), ts, device=device)], dim=-1)
            return ff(inp)
        y = traj[:, i, :]
        k1 = f(ti, y)
        k2 = f(ti + 0.5 * h, y + 0.5 * h * k1)
        k3 = f(ti + 0.5 * h, y + 0.5 * h * k2)
        k4 = f(ti + h, y + h * k3)
        traj[:, i + 1, :] = y + (h / 6.0) * (k1 + 2 * k2 + 2 * k3 + k4)
    return traj
