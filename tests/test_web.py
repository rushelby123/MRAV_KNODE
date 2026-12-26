import importlib.util
import json
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pytest

import knode_drone
from knode_drone import fly

ROOT = Path(__file__).parents[1]
spec = importlib.util.spec_from_file_location("web_build", ROOT / "web" / "build.py")
web_build = importlib.util.module_from_spec(spec)
spec.loader.exec_module(web_build)


@pytest.mark.skipif(shutil.which("node") is None, reason="node is not installed")
@pytest.mark.parametrize("model", ["RealModel", "NominalModel"])
@pytest.mark.parametrize("maneuver", ["circle", "aggressive"])
def test_javascript_matches_python(model, maneuver):
    case = {
        "data": web_build.page_data(),
        "model": model,
        "maneuver": maneuver,
        "soc": 0.4,
        "steps": 1500,
    }
    out = subprocess.run(
        ["node", ROOT / "tests" / "web_case.js"],
        input=json.dumps(case),
        capture_output=True,
        text=True,
        check=True,
    )
    js = np.array(json.loads(out.stdout))
    py = fly(getattr(knode_drone, model)(), maneuver, 6, 0.4)
    py = np.column_stack([py.state, py.command, py.voltage, py.soc])
    assert np.abs(js - py).max() < 1e-6


def test_committed_page_is_up_to_date():
    assert (ROOT / "web" / "index.html").read_text() == web_build.build()
