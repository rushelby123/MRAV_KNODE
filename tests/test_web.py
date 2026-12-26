import importlib.util
import json
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pytest
import torch

import knode_drone
from knode_drone import fly
from knode_drone.learning import load_model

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


@pytest.mark.skipif(shutil.which("node") is None, reason="node is not installed")
def test_javascript_network_matches_pytorch():
    data = web_build.page_data()
    model = load_model(ROOT / "web" / "network.json")
    g = torch.Generator().manual_seed(0)
    x = model.x_mean + model.x_std * torch.randn(50, 13, generator=g)
    u = model.u_mean + model.u_std * torch.randn(50, 4, generator=g)
    z = model.z_mean + model.z_std * torch.randn(50, 1, generator=g)
    case = {"data": data, "x": x.tolist(), "u": u.tolist(), "z": z.tolist()}
    out = subprocess.run(
        ["node", ROOT / "tests" / "web_network.js"],
        input=json.dumps(case),
        capture_output=True,
        text=True,
        check=True,
    )
    expected = model.residual(x, u, z).detach()
    assert torch.allclose(torch.tensor(json.loads(out.stdout)), expected, atol=1e-3, rtol=1e-4)


def test_committed_page_is_up_to_date():
    assert (ROOT / "web" / "index.html").read_text() == web_build.build()
