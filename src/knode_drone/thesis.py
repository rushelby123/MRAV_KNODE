"""The network trained for the thesis, in the exported format of docs/interfaces.md.

    python -m knode_drone.thesis    # regenerate data/thesis-mg1.json from the git history

It was trained with the errors MG-1 on "recorded-5e86b7e": use it with that setup only.
Its inputs are the WORLD velocity, the body rates, the rotor thrusts and the body external wrench,
without normalisation. Its output is the missing body wrench.
"""

from __future__ import annotations

import io
import json
import subprocess
from pathlib import Path

from .platforms import make_model_dynamics
from .recorded import load_recorded
from .residuals import HORIZONS, residual_function, twist_errors
from .setup import PRESETS, key, run_hash

FILE = Path(__file__).parent / "data" / "thesis-mg1.json"
COMMIT = "5e86b7e"
WEIGHTS = "KNODE/data/models_32_128_16_M_G_D_RK4/ReLU/KNODE_training/model_alpha_1.pt"


def load_thesis_model() -> dict:
    return json.loads(FILE.read_text())


def _names(prefix, n):
    return [f"{prefix}{i}" for i in range(n)]


def convert(repo: Path) -> dict:
    import torch

    blob = subprocess.run(
        ["git", "-C", str(repo), "show", f"{COMMIT}:{WEIGHTS}"], capture_output=True, check=True
    ).stdout
    weights = torch.load(io.BytesIO(blob), weights_only=True, map_location="cpu")[
        "model_state_dict"
    ]
    inputs = _names("vw", 3) + _names("w", 3) + _names("u", 6) + _names("f", 3) + _names("t", 3)

    def net(branch, columns, outputs):
        layers = [
            # Shortest text that gives back the same float32.
            {
                "W": [
                    [float(str(v)) for v in row] for row in weights[f"{branch}.{i}.weight"].numpy()
                ],
                "b": [float(str(v)) for v in weights[f"{branch}.{i}.bias"].numpy()],
            }
            for i in (0, 2, 4, 6)
        ]
        index = [inputs.index(c) for c in columns]
        ones = [1.0] * len(index)
        return {
            "inputs": index,
            "outputs": outputs,
            "mean": [0.0] * len(index),
            "std": ones,
            "scale": [1.0] * len(outputs),
            "layers": layers,
        }

    setup = PRESETS["MG-1"]
    data = {"source": "recorded-5e86b7e", "noise": 0, "seed": 0}
    exported = {
        "format": 1,
        "setup": setup.to_dict(),
        "key": key(setup),
        "model": "thesis",
        "hash": run_hash(setup, data, "thesis", 0),
        "inputs": inputs,
        "linear": None,
        "nets": [
            net("linear_acc_layers", _names("vw", 3) + _names("u", 6) + _names("f", 3), [0, 1, 2]),
            net("angular_acc_layers", _names("w", 3) + _names("u", 6) + _names("t", 3), [3, 4, 5]),
        ],
        "lag": None,
    }
    physics, learned = make_model_dynamics(setup), residual_function(exported)
    metrics = {"horizons": list(HORIZONS)}
    for split in ("free", "wrench"):
        flights = load_recorded("recorded-5e86b7e", split)
        metrics[split] = {
            "physics": twist_errors(physics, flights),
            "model": twist_errors(physics, flights, learned),
        }
    return exported | {
        "metrics": metrics,
        "data": data,
        "seed": 0,
        "seconds": None,  # not recorded in the thesis
        "commit": COMMIT,
    }


if __name__ == "__main__":
    FILE.write_text(json.dumps(convert(Path(__file__).parents[2]), separators=(",", ":")) + "\n")
    print(FILE, f"{FILE.stat().st_size / 1e3:.0f} kB")
