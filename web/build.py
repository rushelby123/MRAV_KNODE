"""Assemble web/index.html: one self-contained page with the parameters of the Python simulators."""

import json
from pathlib import Path

from knode_drone.controller import Gains
from knode_drone.params import DroneParams
from knode_drone.trajectories import ALTITUDE, MANEUVERS

HERE = Path(__file__).parent


def page_data() -> dict:
    return {
        "params": DroneParams().to_dict(),
        "gains": Gains().to_dict(),
        "maneuvers": MANEUVERS,
        "altitude": ALTITUDE,
        # Written by experiments/battery.py: the model named in its "kind", first seed.
        "network": json.loads((HERE / "network.json").read_text()),
    }


def build() -> str:
    page = (HERE / "template.html").read_text()
    page = page.replace("/*__DATA__*/null", json.dumps(page_data(), separators=(",", ":")))
    return page.replace("/*__PHYSICS__*/", (HERE / "physics.js").read_text())


if __name__ == "__main__":
    out = HERE / "index.html"
    out.write_text(build())
    print(f"{out} ({out.stat().st_size / 1024:.0f} kB)")
