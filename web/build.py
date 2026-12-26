"""Assemble web/index.html: one self-contained page with the 3D scene, the JavaScript physics,
the parameters of the Python simulators and every model in web/models/."""

import json
from dataclasses import asdict
from pathlib import Path

from knode_drone import hexarotor
from knode_drone.controller import Gains
from knode_drone.params import DroneParams
from knode_drone.setup import PRESETS
from knode_drone.thesis import load_thesis_model
from knode_drone.trajectories import ALTITUDE, MANEUVERS

HERE = Path(__file__).parent
SCRIPTS = ("scene/dist/scene.js", "hexarotor.js", "lab.js", "charts.js", "app.js")


def page_data() -> dict:
    """Quadrotor data. The page does not show it yet; tests/test_web.py checks it."""
    return {
        "params": DroneParams().to_dict(),
        "gains": Gains().to_dict(),
        "maneuvers": MANEUVERS,
        "altitude": ALTITUDE,
        # Written by experiments/battery.py: the model named in its "kind", first seed.
        "network": json.loads((HERE / "network.json").read_text()),
    }


def models() -> list[dict]:
    found = [json.loads(p.read_text()) for p in sorted((HERE / "models").glob("*.json"))]
    if not any(m["model"] == "thesis" for m in found):
        found.append(load_thesis_model())
    return found


def lab_data() -> dict:
    return {
        "hexarotor": {
            "params": asdict(hexarotor.HexaParams()),
            "maneuvers": hexarotor.MANEUVERS,
            "altitude": ALTITUDE,
        },
        "presets": {name: setup.to_dict() for name, setup in PRESETS.items()},
        "models": models(),
    }


def build() -> str:
    page = (HERE / "template.html").read_text()
    for name in SCRIPTS:
        code = (HERE / name).read_text().replace("</script", "<\\/script")
        page = page.replace(f"/*__{Path(name).stem.upper()}__*/", code, 1)
    data = json.dumps(lab_data(), separators=(",", ":")).replace("</", "<\\/")
    return page.replace("/*__DATA__*/null", data, 1)


if __name__ == "__main__":
    out = HERE / "index.html"
    out.write_text(build())
    print(f"{out} ({out.stat().st_size / 1024:.0f} kB)")
