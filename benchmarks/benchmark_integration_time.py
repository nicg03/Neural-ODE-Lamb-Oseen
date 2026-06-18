"""
benchmarks/benchmark_integration_time.py — Fig. 1, Fig. 2, Tabella 1, Tabella 2.

"""
from __future__ import annotations
import sys, pathlib, argparse, csv, time
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

import numpy as np
import torch
import torch.nn as nn
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

try:
    from torchdiffeq import odeint
except Exception:
    odeint = None

import config
from models.neural_ode import NeuralODE
from physics import TrueLambOseenField, make_random_vortex_field


class _CountWrapper(nn.Module):
    def __init__(self, func):
        super().__init__()
        self.func = func
        self.nfe = 0

    def reset(self):
        self.nfe = 0

    def forward(self, t, y):
        self.nfe += 1
        return self.func(t, y)


@torch.no_grad()
def time_rollout(rhs, r0, t, method, rtol, atol, repeats, step_size=None):
    #sicuro?
    counted = _CountWrapper(rhs).eval()
    opts = {"options": {"step_size": step_size}} if (method == "rk4" and step_size) else {}
    counted.reset()
    _ = odeint(counted, r0, t, rtol=rtol, atol=atol, method=method, **opts)
    times, nfes = [], []
    for _ in range(repeats):
        counted.reset()
        t0 = time.perf_counter()
        _ = odeint(counted, r0, t, rtol=rtol, atol=atol, method=method, **opts)
        times.append(time.perf_counter() - t0)
        nfes.append(counted.nfe)
    return float(np.mean(times)), float(np.mean(nfes))


def run_for_method(method, model, args, device):
    cfg = config.BENCH_INTEGRATION
    dtype = torch.float32
    t = torch.linspace(cfg["t0"], cfg["t1"], cfg["steps"], device=device, dtype=dtype)
    g = torch.Generator().manual_seed(cfg["seed"])
    r0 = (torch.rand(args.batch, 2, generator=g) * 2 * cfg["domain"] - cfg["domain"]).to(device)

    rows = []
    for K in cfg["K_list"]:
        centers, gammas = make_random_vortex_field(
            K, cfg["domain"] * 0.8, seed=cfg["seed"], device=device, dtype=dtype)
        rhs_true = TrueLambOseenField(centers, gammas, nu=config.VISCOSITY).to(device).eval()
        t_nn, nfe_nn = time_rollout(model.func, r0, t, method,
                                    config.ODE_SOLVER["rtol"], config.ODE_SOLVER["atol"],
                                    args.repeats, cfg["rk4_step_size"])
        t_true, nfe_true = time_rollout(rhs_true, r0, t, method,
                                        config.ODE_SOLVER["rtol"], config.ODE_SOLVER["atol"],
                                        args.repeats, cfg["rk4_step_size"])
        rows.append({"K": K, "neural_s": t_nn, "analytical_s": t_true, "nfe_analytical": nfe_true})
        print(f"[{method}] K={K:3d} | NODE {t_nn:.4f}s | analitico {t_true:.4f}s | NFE {nfe_true:.0f}")
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--batch", type=int, default=config.BENCH_INTEGRATION["batch"])
    ap.add_argument("--repeats", type=int, default=config.BENCH_INTEGRATION["repeats"])
    ap.add_argument("--device", type=str, default="cpu")  # paper: misure su CPU
    args = ap.parse_args()

    if odeint is None:
        raise RuntimeError("torchdiffeq non disponibile.")
    config.ensure_dirs()
    device = torch.device(args.device)

    model = NeuralODE().to(device)
    if config.PATHS["node_ckpt"].exists():
        model.load_state_dict(torch.load(config.PATHS["node_ckpt"], map_location=device))
        print("[bench] NODE addestrato caricato.")
    else:
        print("[bench] ATTENZIONE: nessun checkpoint NODE; uso pesi casuali "
              "(il TEMPO non dipende dall'accuratezza, va comunque bene).")
    model.eval()

    for method, fig_name, tab_name in [
        ("dopri5", "fig01_time_vs_K_dopri5.pdf", "table2_time_dopri5.csv"),
        ("rk4",    "fig02_time_vs_K_rk4.pdf",    "table1_time_rk4.csv"),
    ]:
        rows = run_for_method(method, model, args, device)
        # CSV
        with open(config.PATHS["results"] / tab_name, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            w.writeheader(); w.writerows(rows)
        # figura
        K = [r["K"] for r in rows]
        plt.figure(figsize=(7, 4.5))
        plt.plot(K, [r["neural_s"] for r in rows], "o-", label="Neural ODE")
        plt.plot(K, [r["analytical_s"] for r in rows], "s--", label="Lamb-Oseen")
        plt.xlabel("Vortices K"); plt.ylabel("Integration time [s]")
        plt.title(f"Time vs K  Integrator: {method}")
        plt.grid(True); plt.legend(); plt.tight_layout()
        plt.savefig(config.PATHS["figs"] / fig_name, dpi=200); plt.close()
        print(f"[bench] salvati {fig_name} e {tab_name}")


if __name__ == "__main__":
    main()
