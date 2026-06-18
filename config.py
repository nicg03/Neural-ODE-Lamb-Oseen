"""
config.py — parametri del progetto.
"""
from __future__ import annotations
from pathlib import Path


ROOT = Path(__file__).resolve().parent

PATHS = {
    "data":        ROOT / "data",          # dataset (.pt / .npz)
    "checkpoints": ROOT / "checkpoints",   # pesi dei modelli (.pt)
    "figs":        ROOT / "figs",          # figure del paper (.pdf)
    "results":     ROOT / "results",       # output esperimenti di controllo
    # file specifici
    "grid_dataset":  ROOT / "data" / "lamb_oseen_grid.pt",      # (x,y,t)->(u,v) per il FeedForward
    "ff_ckpt":       ROOT / "checkpoints" / "feedforward.pt",
    "node_ckpt":     ROOT / "checkpoints" / "neural_ode.pt",
    "anode_ckpt":    ROOT / "checkpoints" / "anode.pt",
    "resnet_ckpt":   ROOT / "checkpoints" / "time_resnet.pt",
}

def ensure_dirs() -> None:
    """Crea le cartelle di output se non esistono."""
    for key in ("data", "checkpoints", "figs", "results"):
        PATHS[key].mkdir(parents=True, exist_ok=True)

VISCOSITY = 0.01                  # nu
TIME_SNAPSHOT = 1.0               # istante t a cui si valuta il campo statico

# (Gamma, x0, y0)
VORTICES = (
    (+1.0, -0.5,  0.0),
    (-0.8, +0.5, +0.5),
    (+0.6,  0.0, -0.5),
)
# dataset
GRID_CONFIG = {
    "resolution": 200,            # griglia 200x200  (Sez. 5.1: 40.000 campioni)
    "domain": 2.0,                # dominio [-2, 2]^2
    "time": TIME_SNAPSHOT,
}

TRAJ_CONFIG = {
    "n_traj": 8192,               # traiettorie 
    "steps": 51,
    "t0": 0.05,
    "t1": 1.05,
    "seed": 0,
}


HIDDEN = 128
FF_HIDDEN_LAYERS = 3

ANODE_CONFIG = {
    "aug_dim": 2,
    "aug_init": "mlp",           
    "aug_dynamics": "learned",   
    "lambda_a0": 1e-4,           
}

ODE_SOLVER = {"method": "dopri5", "rtol": 1e-5, "atol": 1e-6}

FF_TRAIN = {
    "epochs": 20000,
    "lr": 1e-4,
    "scheduler_patience": 100,
    "scheduler_factor": 0.5,
    "print_every": 500,
}

NODE_TRAIN = {
    "epochs": 100,
    "batch_size": 128,
    "lr": 1e-3,
    "scheduler_patience": 10,
    "scheduler_factor": 0.5,
    "grad_clip": 1.0,
}

BENCH_INTEGRATION = {
    "K_list": [5, 10, 20, 30, 40, 50, 120, 150, 200],
    "batch": 2048,
    "t0": 0.01, "t1": 1.0, "steps": 201,
    "rk4_step_size": 1e-2,
    "domain": 1.0,
    "repeats": 5,
    "seed": 0,
}
BENCH_FF_QUERY = {
    "N_list": [1, 10, 50, 100, 200, 500, 800, 1200, 2000],
    "repeats": 200,
    "domain": 2.0,
    "seed": 0,
}


PID = {
    "kp": 2.0,
    "ki": 0.0,
    "kd": 0.5,
}


MPC = {
    "p_init":   (-1.0, -1.0),
    "p_target": (+1.0, +1.5),
    "Np": 25,                
    "dt": 0.1,               
    "lambda_ctrl": 5.0,       # peso energia di controllo
    "lambda_time": 5.0,
    "umax": 0.4,             

    "n_steps": 120,          
    "w_track_base": 0.5,    
    "w_track_slope": 1.5,
    "goal_tol": 0.05,        
}