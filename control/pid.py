"""
control/pid.py — Baseline PID (Sez. 7.2).

"""
from __future__ import annotations
import sys, pathlib, argparse, json
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

import numpy as np
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import config
from physics import lamb_oseen_velocity_np
from control._field import FieldModel


def run_pid(field, mpc, kp=2.0, ki=0.0, kd=0.5, device="cpu"):
    p = np.asarray(mpc["p_init"], dtype=np.float64)
    target = np.asarray(mpc["p_target"], dtype=np.float64)
    dt, umax = mpc["dt"], mpc["umax"]
    integ = np.zeros(2); prev_err = np.zeros(2)
    traj, energy, controls = [p.copy()], [], []
    reached = None
    for step in range(mpc["n_steps"]):
        err = target - p
        integ += err * dt
        deriv = (err - prev_err) / dt
        prev_err = err
        u = np.clip(kp * err + ki * integ + kd * deriv, -umax, umax)
        v = field.velocity_np(p)
        p = p + dt * (u + v)
        traj.append(p.copy()); controls.append(u.copy()); energy.append(float(np.sum(u ** 2)))
        if np.linalg.norm(p - target) < mpc["goal_tol"]:
            reached = step + 1
            break
    return np.asarray(traj), np.asarray(controls), np.asarray(energy), reached


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", type=str, default="cpu")
    ap.add_argument("--kp", type=float, default=2.0)
    ap.add_argument("--ki", type=float, default=0.0)
    ap.add_argument("--kd", type=float, default=0.5)
    args = ap.parse_args()

    config.ensure_dirs()
    field = FieldModel("node", device=args.device)   # PID usa il NODE come plant
    mpc = config.MPC

    traj, controls, energy, reached = run_pid(field, mpc, args.kp, args.ki, args.kd, args.device)

    # figura traiettoria + campo
    plt.figure(figsize=(6, 5.5))
    gx = np.linspace(-1.8, 1.8, 20); X, Y = np.meshgrid(gx, gx)
    ux, uy = lamb_oseen_velocity_np(X, Y, config.TIME_SNAPSHOT, config.VORTICES, config.VISCOSITY)
    plt.quiver(X, Y, ux, uy, alpha=0.3)
    plt.plot(traj[:, 0], traj[:, 1], "b-", lw=2)
    plt.scatter(*mpc["p_init"], c="g", s=80, label="Start")
    plt.scatter(*mpc["p_target"], c="r", marker="*", s=160, label="Target")
    for g, x0, y0 in config.VORTICES:
        plt.scatter(x0, y0, c="k", marker="o", s=90)
    plt.axis("equal"); plt.xlim(-1.8, 1.8); plt.ylim(-1.8, 1.8)
    plt.grid(True); plt.legend(); plt.title("Traiettoria PID")
    plt.tight_layout()
    out_fig = config.PATHS["figs"] / "pid_trajectory.pdf"
    plt.savefig(out_fig, dpi=200); plt.close()

    n_used = reached if reached is not None else mpc["n_steps"]
    metrics = {"controller": "pid", "time_to_target_s": n_used * mpc["dt"],
               "sum_u2": float(np.sum(energy)), "reached": reached is not None}
    (config.PATHS["results"] / "pid_metrics.json").write_text(json.dumps(metrics, indent=2))
    print(f"[PID] time→target {metrics['time_to_target_s']:.2f}s | Σu² {metrics['sum_u2']:.4f} | "
          f"figura {out_fig.name}")


if __name__ == "__main__":
    main()
