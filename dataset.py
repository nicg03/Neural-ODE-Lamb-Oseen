"""
dataset.py — Generazione dataset.

"""
from __future__ import annotations
from typing import Optional, Tuple
import numpy as np
import torch
from torch.utils.data import Dataset

import config
from physics import lamb_oseen_velocity_np


# Traiettorie
def _rk4_step(pos: np.ndarray, t: float, dt: float, vortices, nu: float) -> np.ndarray:
    def f(p, tt):
        u, v = lamb_oseen_velocity_np(p[..., 0], p[..., 1], tt, vortices, nu)
        return np.stack([u, v], axis=-1)
    k1 = f(pos, t)
    k2 = f(pos + 0.5 * dt * k1, t + 0.5 * dt)
    k3 = f(pos + 0.5 * dt * k2, t + 0.5 * dt)
    k4 = f(pos + dt * k3, t + dt)
    return pos + (dt / 6.0) * (k1 + 2 * k2 + 2 * k3 + k4)


def simulate_trajectories(
    n_traj: int,
    steps: int,
    t0: float,
    t1: float,
    domain: float = 2.0,
    seed: Optional[int] = 0,
    vortices=config.VORTICES,
    nu: float = config.VISCOSITY,
) -> Tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    r0 = rng.uniform(-domain, domain, size=(n_traj, 2)).astype(np.float64)
    t_span = np.linspace(t0, t1, steps, dtype=np.float64)
    dt = (t1 - t0) / (steps - 1)

    traj = np.empty((n_traj, steps, 2), dtype=np.float64)
    traj[:, 0, :] = r0
    pos, t = r0.copy(), t0
    for k in range(1, steps):
        pos = _rk4_step(pos, t, dt, vortices, nu)
        traj[:, k, :] = pos
        t += dt
    return traj, t_span


class TrajectoryDataset(Dataset):

    def __init__(self, n_traj=None, steps=None, seed=0, t0=None, t1=None):
        cfg = config.TRAJ_CONFIG
        n_traj = n_traj if n_traj is not None else cfg["n_traj"]
        steps = steps if steps is not None else cfg["steps"]
        t0 = t0 if t0 is not None else cfg["t0"]
        t1 = t1 if t1 is not None else cfg["t1"]
        traj, t = simulate_trajectories(n_traj, steps, t0, t1, seed=seed)
        self.traj = torch.from_numpy(traj).float()
        self.t = torch.from_numpy(t).float()

    def __len__(self):
        return self.traj.shape[0]

    def __getitem__(self, idx):
        r_traj = self.traj[idx]
        return r_traj[0], self.t, r_traj


# Griglia
def make_grid_dataset(
    resolution: int = None,
    domain: float = None,
    t: float = None,
    vortices=config.VORTICES,
    nu: float = config.VISCOSITY,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Costruisce il dataset a griglia (x,y,t) -> (ux,uy).
    """
    g = config.GRID_CONFIG
    resolution = resolution if resolution is not None else g["resolution"]
    domain = domain if domain is not None else g["domain"]
    t = t if t is not None else g["time"]

    axis = np.linspace(-domain, domain, resolution)
    X, Y = np.meshgrid(axis, axis)
    ux, uy = lamb_oseen_velocity_np(X, Y, t, vortices, nu)

    data_in = np.stack([X.ravel(), Y.ravel(), np.full(X.size, t)], axis=1)
    data_out = np.stack([ux.ravel(), uy.ravel()], axis=1)
    return (
        torch.from_numpy(data_in).float(),
        torch.from_numpy(data_out).float(),
    )


def build_and_save_grid_dataset() -> None:
    config.ensure_dirs()
    data_in, data_out = make_grid_dataset()
    torch.save({"data_in": data_in, "data_out": data_out}, config.PATHS["grid_dataset"])
    print(f"[dataset] Griglia salvata in {config.PATHS['grid_dataset']} "
          f"({data_in.shape[0]} campioni)")


if __name__ == "__main__":
    build_and_save_grid_dataset()
