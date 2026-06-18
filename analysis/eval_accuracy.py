"""
analysis/eval_accuracy.py — Figura 14 + tabella RMSE (Sez. 6 / 7.4).

"""
from __future__ import annotations
import sys, pathlib, argparse
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

import numpy as np
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import config
from physics import lamb_oseen_velocity_np
from dataset import TrajectoryDataset
from analysis._common import load_node, load_anode


@torch.no_grad()
def endpoint_rmse(model, n=512, device="cpu"):
    ds = TrajectoryDataset(n_traj=n, seed=123)
    r0 = ds.traj[:, 0, :].to(device)
    t = ds.t.to(device)
    target = ds.traj.to(device)
    pred = model.rollout(r0, t)
    return torch.sqrt(torch.mean((pred[:, -1, :] - target[:, -1, :]) ** 2)).item()


def fig14_quiver(node, device, domain=1.0, n=22):
    t = config.TIME_SNAPSHOT
    gx = np.linspace(-domain, domain, n)
    X, Y = np.meshgrid(gx, gx)
    ux_gt, uy_gt = lamb_oseen_velocity_np(X, Y, t, config.VORTICES, config.VISCOSITY)
    with torch.no_grad():
        pts = torch.from_numpy(np.stack([X.ravel(), Y.ravel()], axis=1).astype("float32")).to(device)
        v = node.func(torch.tensor(float(t), device=device), pts).cpu().numpy()
    U, V = v[:, 0].reshape(X.shape), v[:, 1].reshape(Y.shape)

    fig, (a1, a2) = plt.subplots(1, 2, figsize=(10, 5), sharex=True, sharey=True)
    a1.quiver(X, Y, U, V); a1.set_title("Neural ODE  $f_\\theta$"); a1.set_aspect("equal")
    a2.quiver(X, Y, ux_gt, uy_gt); a2.set_title("Analitico (Lamb-Oseen)"); a2.set_aspect("equal")
    for a in (a1, a2):
        for g, x0, y0 in config.VORTICES:
            a.scatter(x0, y0, c="r", marker="x", s=60)
    plt.tight_layout()
    out = config.PATHS["figs"] / "fig14_node_vs_analytic.pdf"
    plt.savefig(out, dpi=200); plt.close()
    print("[fig] salvata", out.name)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", type=str, default="cpu")
    args = ap.parse_args()

    config.ensure_dirs()
    device = torch.device(args.device)

    node, anode = load_node(device), load_anode(device)

    print("\n--- Tabella RMSE end-point ---")
    if node is not None:
        print(f"  NODE  : {endpoint_rmse(node, device=device):.6f}")
    if anode is not None:
        print(f"  ANODE : {endpoint_rmse(anode, device=device):.6f}")

    if node is not None:
        fig14_quiver(node, device)
    else:
        print("[eval] NODE mancante: salto la Fig. 14.")


if __name__ == "__main__":
    ####### ?? aggiungi controllo
    main()
