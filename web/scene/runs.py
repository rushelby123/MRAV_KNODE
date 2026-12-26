"""Simulated runs drawn by the video and the camera check. No rendering here.

    .venv/bin/python web/scene/runs.py video OUT.json
    .venv/bin/python web/scene/runs.py aggressive OUT.json

Hexarotor, preset MG-1 (the model believes a wrong mass, inertia and geometry), no sensor noise.
The learned model is web/models/MG-1.linear+network.json, the one the page picks for this preset.
The video uses the maneuver and the pushes of knode_drone.trajectory_file.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from knode.residual import residual_function
from knode_drone.platforms import fly_setup, make_model_dynamics
from knode_drone.setup import PRESETS
from knode_drone.trajectory_file import PUSHES, hexarotor_file

MODEL = Path(__file__).parents[1] / "models" / "MG-1.linear+network.json"
SECONDS = 6.5
HORIZON = 2.0  # s, of the predictions without a push: the longest horizon of results/lab.md


def run(maneuver: str, horizon: float, wrench=None) -> dict:
    setup = PRESETS["MG-1"]
    physics = make_model_dynamics(setup)
    learned = residual_function(json.loads(MODEL.read_text()))
    flight = fly_setup(setup, maneuver, SECONDS, wrench=wrench)
    models = {
        "physics": ("Physics model", physics, None),
        "learned": ("Physics + learned residual", physics, learned),
    }
    # every=1: a sample for each step of 4 ms, so that video frames fall on recorded states.
    return hexarotor_file(flight, models, horizon=horizon, every=1)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("what", choices=["video", "aggressive"])
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    if args.what == "video":
        data = {
            "free": run("eight", HORIZON),
            "push": run("eight", HORIZON, PUSHES),
        }
    else:
        data = run("aggressive", 0.5)
    args.out.write_text(json.dumps(data, separators=(",", ":")) + "\n")


if __name__ == "__main__":
    main()
