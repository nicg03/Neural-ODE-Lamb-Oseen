"""
analysis/compare_consistency.py — Figure 6, 7, 8, 9 (consistenza fisica, Sez. 6).

Confronta FeedForward / Neural ODE / Augmented Neural ODE contro il campo
analitico Lamb-Oseen su una griglia:

  Fig. 6  -> errore sul campo di velocità ||Δv||        (3 pannelli FF|NODE|ANODE)
  Fig. 7  -> modulo di vorticità |ω|                    (3 pannelli)
  Fig. 8  -> vorticità ground-truth (campo analitico)   (1 pannello)   [ricostruita]
  Fig. 9  -> modulo di divergenza |div v|               (3 pannelli)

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
from analysis._common import (
    load_ff, load_node, load_anode,
    ff_field_on_grid, node_field_on_grid, div_and_vorticity,
)


def panel3(maps, titles, out_path, domain):
    fig, axes = plt.subplots(1, 3, figsize=(13, 4.2), sharex=True, sharey=True)
    for ax, m, title in zip(axes, maps, titles):
        im = ax.imshow(m, origin="lower", extent=[-domain, domain, -domain, domain])
        ax.set_title(title, fontsize=10)
        ax.set_xlabel("x"); ax.set_ylabel("y")
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    plt.tight_layout(); plt.savefig(out_path, dpi=200); plt.close()
    print("[fig] salvata", out_path.name)


def single(m, out_path, domain, label="|ω|"):
    plt.figure(figsize=(5.2, 4.6))
    im = plt.imshow(m, origin="lower", extent=[-domain, domain, -domain, domain])
    plt.xlabel("x"); plt.ylabel("y")
    plt.colorbar(im, fraction=0.046, pad=0.04, label=label)
    plt.tight_layout(); plt.savefig(out_path, dpi=200); plt.close()
    print("[fig] salvata", out_path.name)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--grid_res", type=int, default=config.GRID_CONFIG["resolution"])
    ap.add_argument("--domain", type=float, default=config.GRID_CONFIG["domain"])
    ap.add_argument("--device", type=str, default="cpu")
    args = ap.parse_args()

    config.ensure_dirs()
    device = torch.device(args.device)
    t = config.TIME_SNAPSHOT

    grid = np.linspace(-args.domain, args.domain, args.grid_res)
    X, Y = np.meshgrid(grid, grid)

    # ground truth
    ux_gt, uy_gt = lamb_oseen_velocity_np(X, Y, t, config.VORTICES, config.VISCOSITY)

    ff, node, anode = load_ff(device), load_node(device), load_anode(device)

    def fields(model, kind):
        if model is None:
            z = np.zeros_like(ux_gt); return z, z
        if kind == "ff":
            return ff_field_on_grid(model, X, Y, t, device)
        if kind == "node":
            return node_field_on_grid(model, X, Y, t, device)
        return model.velocity_on_grid(X, Y, t, device)  # anode

    ux_ff, uy_ff = fields(ff, "ff")
    ux_no, uy_no = fields(node, "node")
    ux_an, uy_an = fields(anode, "anode")

    # ---- Fig. 6: errore sul campo ----
    e_ff = np.sqrt((ux_ff - ux_gt) ** 2 + (uy_ff - uy_gt) ** 2)
    e_no = np.sqrt((ux_no - ux_gt) ** 2 + (uy_no - uy_gt) ** 2)
    e_an = np.sqrt((ux_an - ux_gt) ** 2 + (uy_an - uy_gt) ** 2)
    panel3([e_ff, e_no, e_an],
           ["FeedForward — ||Δv||", "Neural ODE — ||Δv||", "Augmented NODE — ||Δv||"],
           config.PATHS["figs"] / "fig06_field_error.pdf", args.domain)

    # ---- divergenza / vorticità ----
    div_ff, vort_ff = div_and_vorticity(ux_ff, uy_ff, grid)
    div_no, vort_no = div_and_vorticity(ux_no, uy_no, grid)
    div_an, vort_an = div_and_vorticity(ux_an, uy_an, grid)
    _, vort_gt = div_and_vorticity(ux_gt, uy_gt, grid)

    # ---- Fig. 7: vorticità (FF|NODE|ANODE) ---- !!
    panel3([np.abs(vort_ff), np.abs(vort_no), np.abs(vort_an)],
           ["FeedForward — |ω|", "Neural ODE — |ω|", "Augmented NODE — |ω|"],
           config.PATHS["figs"] / "fig07_vorticity.pdf", args.domain)

    # ---- Fig. 8: vorticità ground-truth ----
    single(np.abs(vort_gt), config.PATHS["figs"] / "fig08_vorticity_groundtruth.pdf",
           args.domain, label="|ω| (Lamb-Oseen)")

    # ---- Fig. 9: divergenza (FF|NODE|ANODE) ------------------
    panel3([np.abs(div_ff), np.abs(div_no), np.abs(div_an)],
           ["FeedForward — |div v|", "Neural ODE — |div v|", "Augmented NODE — |div v|"],
           config.PATHS["figs"] / "fig09_divergence.pdf", args.domain)


    def rms(a): return float(np.sqrt(np.mean(a ** 2)))
    print("\n[metriche]  RMSE campo | div(L2) | max|div|")
    for name, e, d in [("FF", e_ff, div_ff), ("NODE", e_no, div_no), ("ANODE", e_an, div_an)]:
        print(f"  {name:5s}: {rms(e):.3e} | {rms(d):.3e} | {np.max(np.abs(d)):.3e}")


if __name__ == "__main__":
    main()
