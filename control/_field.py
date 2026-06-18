"""
control/_field.py — Astrazione del campo di velocità per i controllori.

"""
from __future__ import annotations
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

import numpy as np
import torch

import config
from analysis._common import load_ff, load_node


class FieldModel:
    def __init__(self, kind: str, device="cpu"):
        self.kind = kind
        self.device = torch.device(device)
        self.t = float(config.TIME_SNAPSHOT)
        if kind == "ff":
            self.model = load_ff(device)
        elif kind == "node":
            self.model = load_node(device)
        else:
            raise ValueError("kind deve essere 'ff' o 'node'")
        if self.model is None:
            raise FileNotFoundError(
                f"Checkpoint per '{kind}' mancante: addestra prima il modello "
                f"(train/train_{'feedforward' if kind=='ff' else 'neural_ode'}.py)."
            )

    @torch.no_grad()
    def velocity(self, p: torch.Tensor) -> torch.Tensor:
        """p: [2] o [B,2] -> velocità della stessa forma."""
        single = (p.ndim == 1)
        pb = p.unsqueeze(0) if single else p
        if self.kind == "ff":
            t_col = torch.full((pb.shape[0], 1), self.t, device=self.device)
            v = self.model(torch.cat([pb, t_col], dim=-1))
        else:
            v = self.model.func(torch.tensor(self.t, device=self.device), pb)
        return v.squeeze(0) if single else v

    def velocity_np(self, p_np: np.ndarray) -> np.ndarray:
        p = torch.from_numpy(np.asarray(p_np, dtype=np.float32)).to(self.device)
        return self.velocity(p).cpu().numpy()
