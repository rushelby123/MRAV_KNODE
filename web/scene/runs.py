"""Data of the video and of the camera check. No rendering here.

    .venv/bin/python web/scene/runs.py video OUT.json
    .venv/bin/python web/scene/runs.py aggressive OUT.json

`video` writes the data of the web page: video.html flies the two flights of the page from them.
`aggressive` is a simulated run: hexarotor, preset MG-1 (the model believes a wrong mass, inertia
and geometry), no sensor noise, learned model web/models/MG-1.linear+network.json.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
from pathlib import Path

from knode.residual import residual_function
from knode_drone.platforms import fly_setup, make_model_dynamics
from knode_drone.setup import PRESETS
from knode_drone.trajectory_file import hexarotor_file

WEB = Path(__file__).parents[1]
MODEL = WEB / "models" / "MG-1.linear+network.json"
SECONDS = 6.5
HORIZON = 0.5  # s, of the predictions


def page_data() -> dict:
    spec = importlib.util.spec_from_file_location("web_build", WEB / "build.py")
    build = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(build)
    return build.lab_data()


def aggressive_run() -> dict:
    setup = PRESETS["MG-1"]
    physics = make_model_dynamics(setup)
    learned = residual_function(json.loads(MODEL.read_text()))
    flight = fly_setup(setup, "aggressive", SECONDS)
    models = {
        "physics": ("Physics model", physics, None),
        "learned": ("Physics + learned residual", physics, learned),
    }
    # every=1: a sample for each step of 4 ms, so that video frames fall on recorded states.
    return hexarotor_file(flight, models, horizon=HORIZON, every=1)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("what", choices=["video", "aggressive"])
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    data = page_data() if args.what == "video" else aggressive_run()
    args.out.write_text(json.dumps(data, separators=(",", ":")) + "\n")


if __name__ == "__main__":
    main()
