"""
train/train_anode.py — Addestra l'Augmented Neural ODE (Sez. 4.1/6) e produce la
Fig. 5 (training loss).

"""
from __future__ import annotations
import sys, pathlib, argparse
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

import numpy as np
import torch
from torch.utils.data import DataLoader
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import config
from dataset import TrajectoryDataset
from models.anode import AugmentedNeuralODE


def trajectory_loss(pred, target):
    return torch.mean((pred - target) ** 2)


@torch.no_grad()
def endpoint_rmse(model, n_eval=512, device="cpu"):
    ds = TrajectoryDataset(n_traj=n_eval, seed=123)
    r0 = ds.traj[:, 0, :].to(device)
    t = ds.t.to(device)
    target = ds.traj.to(device)
    pred = model.rollout(r0, t)
    return torch.sqrt(torch.mean((pred[:, -1, :] - target[:, -1, :]) ** 2)).item()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=config.NODE_TRAIN["epochs"])
    ap.add_argument("--batch_size", type=int, default=config.NODE_TRAIN["batch_size"])
    ap.add_argument("--lr", type=float, default=config.NODE_TRAIN["lr"])
    ap.add_argument("--n_traj", type=int, default=config.TRAJ_CONFIG["n_traj"])
    ap.add_argument("--lambda_a0", type=float, default=1e-4,
                    help="regolarizzazione sull'encoder aumentato (aug_init=mlp)")
    ap.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()

    config.ensure_dirs()
    device = torch.device(args.device)

    ds = TrajectoryDataset(n_traj=args.n_traj, seed=config.TRAJ_CONFIG["seed"])
    dl = DataLoader(ds, batch_size=args.batch_size, shuffle=True, drop_last=True)
    t = ds.t.to(device)

    model = AugmentedNeuralODE().to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr)
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(
        opt, factor=config.NODE_TRAIN["scheduler_factor"],
        patience=config.NODE_TRAIN["scheduler_patience"])

    losses = []
    for ep in range(1, args.epochs + 1):
        model.train()
        tot = 0.0
        for r0, _, r_traj in dl:
            r0, r_traj = r0.to(device), r_traj.to(device)
            pred = model(r0, t)
            loss = trajectory_loss(pred, r_traj)
            if model.enc is not None and args.lambda_a0 > 0:
                loss = loss + args.lambda_a0 * torch.mean(model.enc(r0) ** 2)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), config.NODE_TRAIN["grad_clip"])
            opt.step()
            tot += loss.item()
        avg = tot / len(dl)
        sched.step(avg)
        losses.append(avg)
        if ep % 5 == 0 or ep == 1:
            print(f"[{ep:03d}] MSE {avg:.6f} | lr {opt.param_groups[0]['lr']:.1e}")

    torch.save(model.state_dict(), config.PATHS["anode_ckpt"])
    rmse = endpoint_rmse(model, device=device)
    print(f"[ANODE] salvato {config.PATHS['anode_ckpt']} | endpoint RMSE {rmse:.4e}")

    # Fig. 5 — training loss
    plt.figure(figsize=(8, 4.5))
    plt.plot(losses, label="Training Loss")
    plt.xlabel("Epoch"); plt.ylabel("Loss"); plt.yscale("log")
    plt.grid(True); plt.legend(); plt.tight_layout()
    out = config.PATHS["figs"] / "fig05_training_loss_anode.pdf"
    plt.savefig(out, dpi=150); plt.close()
    np.savez(config.PATHS["data"] / "metrics_anode.npz",
             train_losses=np.array(losses), endpoint_rmse=rmse)
    print(f"[ANODE] figura salvata in {out}")


if __name__ == "__main__":
    main()
