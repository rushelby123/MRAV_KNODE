"""results/talk.json, shown on screens 7 to 9 of the page, against the flights and the model."""

import json
from pathlib import Path

import numpy as np
import pytest

from knode.residual import residual_function
from knode.runs import Config, _fly, identity, plan
from knode_drone.platforms import make_model_dynamics
from knode_drone.rigid import residual_acceleration
from knode_drone.setup import PRESETS

ROOT = Path(__file__).parents[1]
DATA = json.loads((ROOT / "results/talk.json").read_text())
SHIPPED = json.loads((ROOT / f"web/models/{DATA['setup']}.{DATA['model']}.json").read_text())
SETUP = PRESETS[DATA["setup"]]
DT = 0.004


def test_flight(number: int):
    """A test flight of the experiment where nobody pushes, flown again. Numbers from 1."""
    config = Config()
    maneuver, seed, pushed = plan("free", config)[number - 1]
    return _fly(identity(SETUP), maneuver, seed, pushed, config.seconds)


test_flight.__test__ = False


@pytest.fixture(scope="module")
def physics():
    return make_model_dynamics(SETUP)


def test_the_model_is_the_one_the_page_ships():
    """If this fails: uv run python experiments/talk.py, then rebuild the page."""
    assert DATA["hash"] == SHIPPED["hash"]


def test_paths_are_a_test_flight_and_its_two_predictions(physics):
    p = DATA["paths"]
    flight = test_flight(p["flight"])
    start, steps = round(p["start"] / DT), round(p["horizon"] / DT)
    real = flight.state[start : start + steps + 1]
    assert np.allclose(p["real"], real[::10, :3], atol=1e-5)
    for name, residual in (("physics", None), ("knode", residual_function(SHIPPED))):
        x, path = real[0], [real[0, :3]]
        for u in flight.command[start : start + steps]:
            x = physics.step(x, u, None, residual)
            path.append(x[:3])
        assert np.allclose(p[name], path[::10], atol=1e-5), name
        gap = np.linalg.norm(path[-1] - real[-1, :3])
        assert gap == pytest.approx(p["gap"][name], rel=0.01), name


def test_the_window_is_a_usual_one():
    p = DATA["paths"]
    for name in ("physics", "knode"):
        assert p["gap"][name] == pytest.approx(p["median_gap"][name], rel=0.25)
        assert p["gap"][name] < p["largest_gap"][name]


def test_the_large_errors_of_the_network_are_outside_its_training_range():
    """What the notes of screen 9 say."""
    p = DATA["paths"]
    assert p["windows"] / 2 < p["inside"]["windows"] < p["windows"]
    assert p["inside"]["largest_gap"] < 0.1 * p["largest_gap"]["knode"]


def test_the_plotted_residual_is_what_the_flight_shows(physics):
    r = DATA["residual"]
    flight, learned = test_flight(r["flight"]), residual_function(SHIPPED)
    for i in (0, 77, 199):
        k = 250 + i * round(r["dt"] / DT)
        x, u = flight.state[k], flight.command[k]
        missing = (flight.state[k + 1] - physics.step(x, u))[3] / DT
        assert r["true"][i] == pytest.approx(missing, abs=1e-4)
        guess = residual_acceleration(physics, x[6:10], learned(x, u, None))[0]
        assert r["learned"][i] == pytest.approx(guess, abs=1e-4)
