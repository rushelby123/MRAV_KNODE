"""Assemble web/index.html: one self-contained page with the explanation, the 3D scene, the
JavaScript physics, the parameters of the Python simulators and every model in web/models/.

The equations are rendered beforehand by web/explainer/build.mjs, which writes web/explainer/dist/.
"""

import base64
import json
from dataclasses import asdict
from pathlib import Path

from knode_drone import hexarotor
from knode_drone.controller import Gains
from knode_drone.params import DroneParams
from knode_drone.setup import PRESETS, Setup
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
    "explainer/explainer.js",
    "explainer/talk.js",
    "app.js",
)
# Used until a trained quadrotor model is shipped: its setup is then the default.
QUADROTOR_EFFECTS = {"air_drag": 0.1, "quadratic_thrust": 1, "saturation": 1, "battery": 1}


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


def quadrotor_presets(shipped: list[dict]) -> dict:
    """The first one is the default: the shipped setup without motor lag, if there is one."""
    found = [m["setup"] for m in shipped if m["setup"]["platform"] == "quadrotor"]
    plain = [s for s in found if "motor_lag" not in s["effects"]]
    lagged = [s for s in found if "motor_lag" in s["effects"]]
    fallback = Setup("quadrotor", effects=QUADROTOR_EFFECTS).to_dict()
    presets = {"battery": plain[0] if plain else fallback, "perfect": Setup("quadrotor").to_dict()}
    if lagged:
        presets["lag"] = lagged[0]
    return presets | {n: s.to_dict() for n, s in PRESETS.items() if s.platform == "quadrotor"}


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
            "presets": quadrotor_presets(shipped),
        },
        "presets": {n: s.to_dict() for n, s in PRESETS.items() if s.platform == "hexarotor"},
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
    page = page.replace("<!--__EXPLAINER__-->", (here / "dist/explainer.html").read_text(), 1)
    data_files = {
        "MATH": "dist/math.json",
        "DIAGRAM_DATA": "diagram.json",
        "TALK_DATA": "../../results/talk.json",
    }
    for name, path in data_files.items():
        data = json.dumps(json.loads((here / path).read_text()), separators=(",", ":"))
        page = page.replace(f"/*__{name}__*/null", data.replace("</", "<\\/"), 1)
    stills = {
        p.stem: "data:image/webp;base64," + base64.b64encode(p.read_bytes()).decode()
        for p in sorted((here / "stills").glob("*.webp"))
    }
    return page.replace("/*__STILLS__*/null", json.dumps(stills), 1)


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
