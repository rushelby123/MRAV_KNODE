"""TEMPORARY models for the page, until experiments/export_models.py writes web/models/.

    .venv/bin/python web/fit_temporary.py

- MG-1.linear.json: least squares on the one-step residual of generated flights.
- MG-1.thesis.json: the thesis weights, scored on the same generated test flights as the linear fit,
  so that the two curves of the chart can be compared.
"""

import json
from pathlib import Path

import numpy as np
import torch

from knode_drone.platforms import fly_setup, make_model_dynamics
from knode_drone.residuals import HORIZONS, features, residual_function, twist_errors
from knode_drone.rigid import to_body
from knode_drone.setup import PRESETS, key, run_hash
from knode_drone.thesis import load_thesis_model

torch.set_num_threads(3)
HERE = Path(__file__).parent
SETUP = PRESETS["MG-1"]
INPUTS = [f"u{i}" for i in range(6)] + [f"vb{i}" for i in range(3)] + [f"w{i}" for i in range(3)]


def rounded(value):
    return float(f"{value:.7g}")


def main():
    dynamics = make_model_dynamics(SETUP)
    train = [fly_setup(SETUP, "random", 8.0, seed, excitation=1.0) for seed in range(100, 108)]
    test = [fly_setup(SETUP, m, 8.0, 1) for m in ("circle", "eight", "aggressive")]

    zs, rs = [], []
    for flight in train:
        x, after, u = flight.state[:-1], flight.state[1:], flight.command[:-1]
        mid = (x + after) / 2
        mid[:, 6:10] /= np.linalg.norm(mid[:, 6:10], axis=1, keepdims=True)
        acc = (after - x) / 0.004
        force = to_body(mid[:, 6:10], dynamics.mass * (acc[:, 3:6] + [0, 0, dynamics.gravity]))
        J, w = dynamics.inertia, mid[:, 10:13]
        torque = J * acc[:, 10:13] + np.cross(w, J * w)
        rs.append(np.concatenate([force, torque], 1) - u @ dynamics.allocation.T)
        zs.append(features(INPUTS, mid, u))
    z, r = np.concatenate(zs), np.concatenate(rs)
    coefficients = np.linalg.lstsq(np.column_stack([z, np.ones(len(z))]), r, rcond=None)[0]

    data = {"source": "generated", "noise": 0, "seed": 0}
    linear = {
        "format": 1,
        "setup": SETUP.to_dict(),
        "key": key(SETUP),
        "model": "linear",
        "hash": run_hash(SETUP, data, "linear", 0),
        "inputs": INPUTS,
        "linear": {
            "A": [[rounded(v) for v in row] for row in coefficients[:-1].T],
            "b": [rounded(v) for v in coefficients[-1]],
        },
        "nets": [],
        "lag": None,
    }
    thesis = load_thesis_model()
    for model in (linear, thesis):
        model["metrics"] = {
            "horizons": list(HORIZONS),
            "free": {
                "physics": twist_errors(dynamics, test),
                "model": twist_errors(dynamics, test, residual_function(model)),
            },
            "wrench": {},
        }
        model["temporary"] = True
    linear |= {"data": data, "seed": 0, "seconds": None, "commit": "temporary"}
    for model in (linear, thesis):
        path = HERE / "models" / f"MG-1.{model['model']}.json"
        path.write_text(json.dumps(model, separators=(",", ":")) + "\n")
        print(path.name, model["metrics"]["free"])


if __name__ == "__main__":
    main()
