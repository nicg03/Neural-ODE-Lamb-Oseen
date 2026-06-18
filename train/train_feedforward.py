"""
train/train_feedforward.py — Addestra il surrogato FeedForward (Sez. 5.1).



"""
from __future__ import annotations
import sys, pathlib, argparse
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

import numpy as np
import torch

import config
from dataset import build_and_save_grid_dataset
from models.feedforward import FeedForward


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=config.FF_TRAIN["epochs"])
    ap.add_argument("--lr", type=float, default=config.FF_TRAIN["lr"])
    ap.add_argument("--n_hidden", type=int, default=config.FF_HIDDEN_LAYERS)
    ap.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()

    config.ensure_dirs()
    device = torch.device(args.device)

    # dataset (lo costruisce se manca)
    if not config.PATHS["grid_dataset"].exists():
        build_and_save_grid_dataset()
    blob = torch.load(config.PATHS["grid_dataset"])
    data_in = blob["data_in"].to(device)
    data_out = blob["data_out"].to(device)

    model = FeedForward(hidden=config.HIDDEN, n_hidden=args.n_hidden).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=args.lr)
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(
        opt, "min",
        patience=config.FF_TRAIN["scheduler_patience"],
        factor=config.FF_TRAIN["scheduler_factor"],
    )
    loss_fn = torch.nn.MSELoss()

    losses = []
    for epoch in range(args.epochs):
        pred = model(data_in)
        loss = loss_fn(pred, data_out)
        opt.zero_grad(); loss.backward(); opt.step(); sched.step(loss.item())
        losses.append(loss.item())
        if epoch % config.FF_TRAIN["print_every"] == 0:
            print(f"epoch {epoch:5d} | MSE {loss.item():.3e} | lr {opt.param_groups[0]['lr']:.1e}")

    torch.save({"model_state_dict": model.state_dict(),
                "n_hidden": args.n_hidden,
                "final_loss": losses[-1]},
               config.PATHS["ff_ckpt"])
    np.savez(config.PATHS["data"] / "metrics_feedforward.npz", train_losses=np.array(losses))
    print(f"[FF] salvato {config.PATHS['ff_ckpt']} | MSE finale {losses[-1]:.3e}")


if __name__ == "__main__":
    main()
