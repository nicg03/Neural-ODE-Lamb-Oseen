"""
benchmarks/benchmark_ff_query_time.py — Fig. 3 + Tabella 4.

"""
from __future__ import annotations
import sys, pathlib, argparse, csv, time
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

import numpy as np
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import config
from models.feedforward import FeedForward
from physics import lamb_oseen_velocity_np


def time_analytic_query(vortices_list, nu, repeats):
    """
    Tempo medio per valutare il campo analitico in un singolo punto sommando i
    contributi degli N vortici (costo O(N)
    """
    x = np.array([0.3]); y = np.array([0.2])
    t = config.TIME_SNAPSHOT
    _ = lamb_oseen_velocity_np(x, y, t, vortices_list, nu)  # warm-up
    t0 = time.perf_counter()
    for _ in range(repeats):
        _ = lamb_oseen_velocity_np(x, y, t, vortices_list, nu)
    return (time.perf_counter() - t0) / repeats


def time_ff_query(model, repeats):
    """Tempo medio per un forward pass del FeedForward su un singolo punto."""
    xyt = torch.zeros(1, 3)
    xyt[0, 2] = config.TIME_SNAPSHOT
    with torch.no_grad():
        _ = model(xyt)  # warm-up
        t0 = time.perf_counter()
        for _ in range(repeats):
            _ = model(xyt)
        return (time.perf_counter() - t0) / repeats


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--repeats", type=int, default=config.BENCH_FF_QUERY["repeats"])
    ap.add_argument("--device", type=str, default="cpu")
    args = ap.parse_args()

    config.ensure_dirs()
    device = torch.device(args.device)

    model = FeedForward(hidden=config.HIDDEN, n_hidden=config.FF_HIDDEN_LAYERS).to(device).eval()
    if config.PATHS["ff_ckpt"].exists():
        blob = torch.load(config.PATHS["ff_ckpt"], map_location=device)
        model.load_state_dict(blob["model_state_dict"])
        print("[bench] FeedForward addestrato caricato.")
    else:
        print("[bench] ATTENZIONE: nessun checkpoint FF; uso pesi casuali "
              "(il TEMPO non dipende dall'accuratezza).")

    cfg = config.BENCH_FF_QUERY
    t_ff = time_ff_query(model, args.repeats)  # costante in N
    rng = np.random.default_rng(cfg["seed"])

    rows = []
    for N in cfg["N_list"]:
        centers = rng.uniform(-cfg["domain"], cfg["domain"], size=(N, 2))
        gammas = rng.uniform(1.0, 5.0, size=N) * rng.choice([-1.0, 1.0], size=N)
        vortices_list = [(float(g), float(c[0]), float(c[1])) for g, c in zip(gammas, centers)]
        t_ana = time_analytic_query(vortices_list, config.VISCOSITY, args.repeats)
        speedup = t_ana / t_ff if t_ff > 0 else float("nan")
        rows.append({"N": N, "analytical_s": t_ana, "feedforward_s": t_ff, "speedup": speedup})
        print(f"N={N:4d} | analitico {t_ana:.2e}s | FF {t_ff:.2e}s | speedup {speedup:6.1f}x")

    with open(config.PATHS["results"] / "table4_ff_query_time.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader(); w.writerows(rows)

    N = [r["N"] for r in rows]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.5))
    ax1.loglog(N, [r["analytical_s"] for r in rows], "o-", label="Analitico (Lamb-Oseen)")
    ax1.loglog(N, [r["feedforward_s"] for r in rows], "s-", label="Surrogato FeedForward")
    ax1.set_xlabel("Numero di vortici N"); ax1.set_ylabel("Tempo di calcolo [s]")
    ax1.grid(True, which="both"); ax1.legend()
    ax2.semilogx(N, [r["speedup"] for r in rows], "^-")
    ax2.set_xlabel("Numero di vortici N"); ax2.set_ylabel("Speedup [x]")
    ax2.set_title("Speedup = T_analitico / T_surrogato"); ax2.grid(True, which="both")
    plt.tight_layout()
    plt.savefig(config.PATHS["figs"] / "fig03_ff_query_time.pdf", dpi=200); plt.close()
    print("[bench] salvati fig03_ff_query_time.pdf e table4_ff_query_time.csv")


if __name__ == "__main__":
    main()
