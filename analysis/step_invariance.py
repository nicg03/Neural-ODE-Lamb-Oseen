"""
analysis/step_invariance.py — Figura 10 (step-invariance, Sez. 6.4).

"""
from __future__ import annotations
import sys, pathlib, argparse
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

import numpy as np
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

try:
    from torchdiffeq import odeint
except Exception:
    odeint = None

import config
from dataset import TrajectoryDataset
from analysis._common import load_ff, load_node, load_anode, rollout_ff


def epe_vs_dt(kind, model, dts, device):
    ds = TrajectoryDataset(n_traj=128, seed=7)
    target = ds.traj.numpy()
    r0 = ds.traj[:, 0, :].to(device)
    t0, t1 = ds.t[0].item(), ds.t[-1].item()
    out = []
    for dt in dts:
        T = int(max(2, (t1 - t0) / dt)) + 1
        t_custom = torch.linspace(t0, t1, T, device=device)
        with torch.no_grad():
            if kind == "ff":
                traj = rollout_ff(model, r0, t_custom).cpu().numpy()
            elif kind == "node":
                traj = odeint(model.func, r0, t_custom).transpose(0, 1).cpu().numpy()
            else:  # anode
                traj = model.rollout(r0, t_custom).cpu().numpy()
        out.append(float(np.linalg.norm(traj[:, -1, :] - target[:, -1, :], axis=1).mean()))
    return out


def save_curve(dts, vals, out_path):
    plt.figure(figsize=(5, 4))
    plt.plot(dts, vals, marker="o")
    plt.xlabel("Δt"); plt.ylabel("EPE end-point")
    plt.grid(True); plt.tight_layout()
    plt.savefig(out_path, dpi=200); plt.close()
    print("[fig] salvata", out_path.name)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", type=str, default="cpu")
    args = ap.parse_args()

    if odeint is None:
        raise RuntimeError("...")
    config.ensure_dirs()
    device = torch.device(args.device)
    dts = [1e-3, 2e-3, 4e-3, 6e-3, 8e-3, 1e-2]

    ff, node, anode = load_ff(device), load_node(device), load_anode(device)
    figs = config.PATHS["figs"]

    if ff is not None:
        save_curve(dts, epe_vs_dt("ff", ff, dts, device), figs / "fig10_step_inv_ff.pdf")
    if node is not None:
        save_curve(dts, epe_vs_dt("node", node, dts, device), figs / "fig10_step_inv_node.pdf")
    if anode is not None:
        save_curve(dts, epe_vs_dt("anode", anode, dts, device), figs / "fig10_step_inv_anode.pdf")


if __name__ == "__main__":
    main()
