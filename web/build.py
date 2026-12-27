"""Assemble web/index.html: one self-contained page with the explanation, the 3D scene, the
JavaScript physics, the parameters of the Python simulators and every model in web/models/.

The equations are rendered beforehand by web/explainer/build.mjs, which writes web/explainer/dist/.
"""

import base64
import json
import re
from dataclasses import asdict
from pathlib import Path

from knode import runs
from knode_drone import hexarotor
from knode_drone.controller import Gains
from knode_drone.params import DroneParams
from knode_drone.setup import EXPERIMENTS, PRESETS, Setup
from knode_drone.thesis import load_thesis_model
from knode_drone.trajectories import ALTITUDE, MANEUVERS

HERE = Path(__file__).parent
SCRIPTS = (
    "scene/dist/scene.js",
    "physics.js",
    "hexarotor.js",
    "quadrotor.js",
    "lab.js",
    "charts.js",
    "explainer/diagram.js",
    "explainer/drawing.js",
    "explainer/flights.js",
    "explainer/explainer.js",
    "explainer/talk.js",
    "train.js",
    "app.js",
)
# Setups to start a training from, besides the fixed experiments.
MORE_SETUPS = {
    "M": "M: mass and inertia",
    "G": "G: rotor geometry and coefficients",
    "MG-2": "MG-2: like MG-1, rotors twice as wrong",
    "D": "D: air drag and rotor friction",
    "MGD": "MGD: MG-1 with drag and friction",
    "perfect": "Hexarotor without errors",
}


def page_data() -> dict:
    """Data of the previous quadrotor page, still checked by tests/test_web.py."""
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


def experiments() -> list[dict]:
    """The fixed experiments, in the order of the page: the first one is the default. `push` is the
    root mean square of the pushes of its test flights [N]: the error of never seeing any."""
    known = json.loads((HERE.parent / "results" / "lab.json").read_text())["references"]
    return [
        {
            "id": name,
            "name": title,
            "setup": PRESETS[name].to_dict(),
            "push": known[name][0]["wrench"]["zero"]["force"],
        }
        for name, title in EXPERIMENTS.items()
    ]


def starts(shipped: list[dict]) -> list[dict]:
    """The other setups a training can start from."""
    found = [{"id": n, "name": t, "setup": PRESETS[n].to_dict()} for n, t in MORE_SETUPS.items()]
    found.append(
        {
            "id": "quadrotor-perfect",
            "name": "Quadrotor without errors",
            "setup": Setup("quadrotor").to_dict(),
        }
    )
    lagged = [m["setup"] for m in shipped if "motor_lag" in m["setup"]["effects"]]
    if lagged:
        found.append({"id": "quadrotor-lag", "name": "Battery and slow motors", "setup": lagged[0]})
    return found


def lab_data() -> dict:
    shipped = models()
    return {
        "hexarotor": {
            "params": asdict(hexarotor.HexaParams()),
            "maneuvers": hexarotor.MANEUVERS,
            "altitude": ALTITUDE,
        },
        "quadrotor": {
            "params": DroneParams().to_dict(),
            "gains": Gains().to_dict(),
            "maneuvers": MANEUVERS,
            "altitude": ALTITUDE,
        },
        "experiments": experiments(),
        "starts": starts(shipped),
        # Of the training flights and of the tests: standard deviations, observer gains, charges.
        "noise": {"state": runs.NOISE.tolist(), "voltage": runs.VOLTAGE_NOISE},
        "gains": {
            "clean": runs.GAIN,
            "noisy": {
                "physics": runs.NOISY_GAIN["physics"],
                "learned": runs.NOISY_GAIN["model"],
            },
        },
        "charges": runs.CHARGES,
        "version": runs.CACHE_VERSION,
        "models": shipped,
    }


def explainer(page: str) -> str:
    """Put the explanation in the page: styles, rendered sections, math and diagram data."""
    here = HERE / "explainer"
    styles = {
        "KATEX": "dist/katex.css",
        "EXPLAINER": "explainer.css",
        "DIAGRAM": "diagram.css",
    }
    for name, path in styles.items():
        page = page.replace(f"/*__{name}_CSS__*/", (here / path).read_text(), 1)
    # The closing screen is written with the others and shown after the simulator.
    sections = (here / "dist/explainer.html").read_text()
    closing = re.search(r'<section id="closing".*?</section>\n?', sections, re.S).group(0)
    page = page.replace("<!--__EXPLAINER__-->", sections.replace(closing, ""), 1)
    page = page.replace("<!--__CLOSING__-->", closing, 1)
    data_files = {
        "MATH": "dist/math.json",
        "DIAGRAM_DATA": "diagram.json",
        "TALK_DATA": "../../results/talk.json",
    }
    for name, path in data_files.items():
        data = json.dumps(json.loads((here / path).read_text()), separators=(",", ":"))
        page = page.replace(f"/*__{name}__*/null", data.replace("</", "<\\/"), 1)
    # The pictures of the page, and those of the overview of a talk (web/explainer/thumbs.mjs).
    for name in ("STILLS", "THUMBS"):
        found = {
            p.stem: "data:image/webp;base64," + base64.b64encode(p.read_bytes()).decode()
            for p in sorted((here / name.lower()).glob("*.webp"))
        }
        page = page.replace(f"/*__{name}__*/null", json.dumps(found), 1)
    return page


def build() -> str:
    page = explainer((HERE / "template.html").read_text())
    for name in SCRIPTS:
        code = (HERE / name).read_text().replace("</script", "<\\/script")
        page = page.replace(f"/*__{Path(name).stem.upper()}__*/", code, 1)
    data = json.dumps(lab_data(), separators=(",", ":")).replace("</", "<\\/")
    return page.replace("/*__DATA__*/null", data, 1)


if __name__ == "__main__":
    out = HERE / "index.html"
    out.write_text(build())
    print(f"{out} ({out.stat().st_size / 1024:.0f} kB)")
