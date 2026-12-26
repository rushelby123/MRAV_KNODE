"""results/talk.json, shown on screens 7 to 9 and 13 of the page."""

import json
from pathlib import Path

import numpy as np
import pytest

from knode_drone.recorded import load_recorded
from knode_drone.rotations import quat_to_matrix

DATA = json.loads((Path(__file__).parents[1] / "results/talk.json").read_text())


def test_paths_are_the_recording_and_start_together():
    p = DATA["paths"]
    flight = load_recorded("recorded-5e86b7e", "free")[p["flight"] - 1]
    start, steps = round(p["start"] / 0.004), round(p["horizon"] / 0.004)
    assert np.allclose(p["real"], flight.state[start : start + steps + 1 : 10, :3], atol=1e-5)
    assert p["real"][0] == p["physics"][0] == p["knode"][0]
    for name in ("physics", "knode"):
        gap = np.linalg.norm(np.subtract(p[name][-1], p["real"][-1]))
        assert gap == pytest.approx(p["gap"][name], abs=1e-4)


def test_the_window_is_a_usual_one():
    p = DATA["paths"]
    for name in ("physics", "knode"):
        assert p["gap"][name] == pytest.approx(p["median_gap"][name], rel=0.25)


def test_the_plotted_push_is_the_recorded_one():
    push = DATA["push"]
    flight = load_recorded("recorded-5e86b7e", "wrench")[push["flight"] - 4]
    vertical = [
        (quat_to_matrix(x[6:10]) @ w[:3])[2]
        for x, w in zip(flight.state[250::10], flight.wrench[250::10], strict=False)
    ]
    n = min(len(vertical), len(push["true"]))
    assert np.allclose(push["true"][:n], vertical[:n], atol=1e-3)
    assert push["error"]["nemo"] < push["error"]["mo"]
