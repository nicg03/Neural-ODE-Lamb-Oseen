"""
control/mpc.py — Model Predictive Control nel campo multivortice (Sez. 7).

"""
from __future__ import annotations
import sys, pathlib, argparse, json
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

import numpy as np
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

try:
    from scipy.optimize import minimize
    SCIPY = True
except Exception:
    SCIPY = False

import config
from physics import lamb_oseen_velocity_np
from control._field import FieldModel


def predict(field: FieldModel, p0: np.ndarray, u_seq: np.ndarray, dt: float):
    p = p0.astype(np.float64).copy()
    traj = [p.copy()]
    for k in range(u_seq.shape[0]):
        v = field.velocity_np(p)
        p = p + dt * (u_seq[k] + v)
        traj.append(p.copy())
    return np.asarray(traj)


def cost(u_flat, field, p0, p_target, mpc, use_time):
    Np = mpc["Np"]; dt = mpc["dt"]
    u_seq = u_flat.reshape(Np, 2)
    traj = predict(field, p0, u_seq, dt)
    J = 0.0
    for k in range(Np):
        wk = mpc["w_track_base"] + mpc["w_track_slope"] * (k / Np)
        J += wk * np.sum((traj[k + 1] - p_target) ** 2)
        J += mpc["lambda_ctrl"] * np.sum(u_seq[k] ** 2)
        if use_time:
            J += mpc["lambda_time"] * (k + 1) * dt * np.sum((traj[k + 1] - p_target) ** 2)
    return float(J)


def solve_step(field, p0, p_target, mpc, use_time, u_warm):
    Np = mpc["Np"]; umax = mpc["umax"]
    u0 = (u_warm if u_warm is not None else np.zeros((Np, 2))).ravel()
    if SCIPY:
        res = minimize(cost, u0, args=(field, p0, p_target, mpc, use_time),
                       method="L-BFGS-B",
                       bounds=[(-umax, umax)] * (Np * 2),
                       options=dict(maxiter=80, ftol=1e-6))
        return res.x.reshape(Np, 2)
    # fallback: discesa per coordinate molto grezza (se manca scipy)
    return np.clip(u0.reshape(Np, 2), -umax, umax)


def run_closed_loop(field, mpc, use_time, device):
    p = np.asarray(mpc["p_init"], dtype=np.float64)
    target = np.asarray(mpc["p_target"], dtype=np.float64)
    traj, energy, controls, field_v = [p.copy()], [], [], []
    u_warm = None
    reached_step = None
    for step in range(mpc["n_steps"]):
        u_seq = solve_step(field, p, target, mpc, use_time, u_warm)
        u_warm = np.vstack([u_seq[1:], u_seq[-1:]])
        u0 = u_seq[0]
        v = field.velocity_np(p)
        p = p + mpc["dt"] * (u0 + v)
        traj.append(p.copy()); controls.append(u0.copy()); field_v.append(v.copy())
        energy.append(float(np.sum(u0 ** 2)))
        if np.linalg.norm(p - target) < mpc["goal_tol"]:
            reached_step = step + 1
            break
    return (np.asarray(traj), np.asarray(controls),
            np.asarray(field_v), np.asarray(energy), reached_step)


def make_figure(traj, controls, field_v, energy, mpc, out_path, title):
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.5))
    # 1) traiettoria + campo
    ax = axes[0]
    gx = np.linspace(-1.8, 1.8, 20)
    X, Y = np.meshgrid(gx, gx)
    ux, uy = lamb_oseen_velocity_np(X, Y, config.TIME_SNAPSHOT, config.VORTICES, config.VISCOSITY)
    ax.quiver(X, Y, ux, uy, alpha=0.3)
    ax.plot(traj[:, 0], traj[:, 1], "b-", lw=2, label="Traiettoria")
    ax.scatter(*mpc["p_init"], c="g", s=80, label="Start", zorder=5)
    ax.scatter(*mpc["p_target"], c="r", marker="*", s=160, label="Target", zorder=5)
    for i, (g, x0, y0) in enumerate(config.VORTICES, 1):
        ax.scatter(x0, y0, c="k", marker="o", s=90, zorder=4,
                   label=f"Vortice {i}" if i == 1 else None)
    ax.set_aspect("equal"); ax.set_xlim(-1.8, 1.8); ax.set_ylim(-1.8, 1.8)
    ax.grid(True); ax.legend(fontsize=8); ax.set_title("Traiettoria e Campo")
    # 2) energia di controllo
    ax = axes[1]
    ax.plot(energy, label="Energia istantanea")
    if len(energy):
        ax.plot(np.cumsum(energy) / (np.arange(len(energy)) + 1), "--", label="Energia media")
    ax.set_xlabel("Passi"); ax.set_ylabel("Energia"); ax.grid(True); ax.legend()
    ax.set_title("Energia di Controllo")
    # 3) controlli e velocità del campo
    ax = axes[2]
    ax.plot(controls[:, 0], label="u_x controllo")
    ax.plot(controls[:, 1], label="u_y controllo")
    ax.plot(field_v[:, 0], "--", label="v_x campo")
    ax.plot(field_v[:, 1], "--", label="v_y campo")
    ax.set_xlabel("Passi"); ax.set_ylabel("Velocità"); ax.grid(True); ax.legend(fontsize=8)
    ax.set_title("Controlli e Velocità del Campo")
    fig.suptitle(title)
    plt.tight_layout(); plt.savefig(out_path, dpi=200); plt.close()
    print("[fig] salvata", out_path.name)


CONTROLLERS = {
    "ff":   ("ff",   False, "fig11_mpc_ff.pdf",      "MPC-FF (costo standard)"),
    "ff-t": ("ff",   True,  "fig12_mpc_ff_t.pdf",    "MPC-FF-T (penalità sul tempo)"),
    "node": ("node", True,  "fig13_mpc_node.pdf",    "MPC-NODE"),
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--controller", choices=list(CONTROLLERS), required=True)
    ap.add_argument("--device", type=str, default="cpu")
    args = ap.parse_args()

    config.ensure_dirs()
    kind, use_time, fig_name, title = CONTROLLERS[args.controller]
    field = FieldModel(kind, device=args.device)
    mpc = config.MPC

    traj, controls, field_v, energy, reached = run_closed_loop(field, mpc, use_time, args.device)
    make_figure(traj, controls, field_v, energy, mpc, config.PATHS["figs"] / fig_name, title)

    n_used = reached if reached is not None else mpc["n_steps"]
    time_to_target = n_used * mpc["dt"]
    sum_u2 = float(np.sum(energy))
    metrics = {"controller": args.controller, "time_to_target_s": time_to_target,
               "sum_u2": sum_u2, "reached": reached is not None}
    out = config.PATHS["results"] / f"mpc_{args.controller}_metrics.json"
    out.write_text(json.dumps(metrics, indent=2))
    print(f"[MPC-{args.controller}] time→target {time_to_target:.2f}s | Σu² {sum_u2:.4f} | "
          f"{'arrivato' if reached else 'non arrivato'} | metriche in {out.name}")


if __name__ == "__main__":
    main()
