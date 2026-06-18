"""
control/compare_controllers.py — Tabella 7 (metriche dei controllori).

"""
from __future__ import annotations
import sys, pathlib, argparse, csv
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

import numpy as np

import config
from control._field import FieldModel
from control.pid import run_pid
from control.mpc import run_closed_loop


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", type=str, default="cpu")
    args = ap.parse_args()

    config.ensure_dirs()
    mpc = config.MPC
    rows = []

    # PID (plant = NODE)
    try:
        f_node = FieldModel("node", device=args.device)
        _, _, en, reached = run_pid(f_node, mpc, device=args.device)
        n = reached if reached else mpc["n_steps"]
        rows.append({"controller": "PID", "time_to_target_s": n * mpc["dt"],
                     "sum_u2": float(np.sum(en))})
    except FileNotFoundError as e:
        print("[skip] PID:", e)

    # MPC varianti
    plan = [("MPC-FF", "ff", False), ("MPC-FF-T", "ff", True), ("MPC-NODE", "node", True)]
    for name, kind, use_time in plan:
        try:
            field = FieldModel(kind, device=args.device)
            _, _, _, en, reached = run_closed_loop(field, mpc, use_time, args.device)
            n = reached if reached else mpc["n_steps"]
            rows.append({"controller": name, "time_to_target_s": n * mpc["dt"],
                         "sum_u2": float(np.sum(en))})
        except FileNotFoundError as e:
            print(f"[skip] {name}:", e)

    if not rows:
        print("Nessun controllore eseguito (mancano i checkpoint).")
        return

    print("\n=== Tabella 7 ===")
    print(f"{'Controller':12s} {'Time→target [s]':>16s} {'Σu²':>10s}")
    for r in rows:
        print(f"{r['controller']:12s} {r['time_to_target_s']:>16.2f} {r['sum_u2']:>10.4f}")

    out = config.PATHS["results"] / "table7_controllers.csv"
    with open(out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["controller", "time_to_target_s", "sum_u2"])
        w.writeheader(); w.writerows(rows)
    print(f"\nSalvato {out}")


if __name__ == "__main__":
    main()
