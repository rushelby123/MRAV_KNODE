"""The force errors that the talk quotes, from the shipped models: the pushed test flights of the
first experiment are flown and scored again."""

import json
from pathlib import Path

import numpy as np
import pytest

from knode import runs
from knode.residual import residual_function
from knode_drone.observer import observe
from knode_drone.platforms import make_model_dynamics
from knode_drone.setup import PRESETS, Setup

ROOT = Path(__file__).parents[1]
SETUP = PRESETS["wrong-parameters"]
BELIEVED = make_model_dynamics(SETUP)
MASS = make_model_dynamics(Setup()).mass  # of the drone, 2.81 kg


def shipped(kind):
    return json.loads((ROOT / f"web/models/wrong-parameters.{kind}.json").read_text())


@pytest.fixture(scope="module")
def force_error():
    config = runs.Config()
    drone = runs.identity(Setup(effects=SETUP.effects))
    jobs = [(drone, *item, config.seconds) for item in runs.plan("wrench", config, 0)]
    flights = runs._fly_all(jobs, 4, None, None)
    states, commands, wrenches = (
        np.stack([getattr(f, part) for f in flights], 1) for part in ("state", "command", "wrench")
    )

    def measure(model=None, share=1.0):
        """RMSE of the force after the first second, the estimate divided by `share`."""
        residual = residual_function(model) if model else None
        estimate = observe(BELIEVED, states, commands, residual=residual)[..., :3] / share
        return float(np.sqrt(((estimate - wrenches[..., :3])[250:] ** 2).sum(-1).mean()))

    return measure


def test_the_errors_of_the_wrench_screen(force_error):
    for kind in ("paper", "linear"):
        model = shipped(kind)
        stored = model["metrics"]["observer"]["wrench"]
        assert force_error(model) == pytest.approx(stored["model"]["force"], rel=1e-3)
    assert force_error() == pytest.approx(stored["physics"]["force"], rel=1e-3)


def test_the_wrong_mass_makes_most_of_the_error_of_nemo(force_error):
    """NeMO reads a push times believed over real mass. Without that factor little is left."""
    share = BELIEVED.mass / MASS
    assert share == pytest.approx(0.85)
    for kind, before, after in (("linear", 0.149, 0.019), ("paper", 0.151, 0.084)):
        assert force_error(shipped(kind)) == pytest.approx(before, abs=0.001)
        assert force_error(shipped(kind), share) == pytest.approx(after, abs=0.001)


def test_the_training_flights_hold_the_mass():
    """The thrusts are known in newtons, so what is learned without a push gives the real mass: a
    newton of thrust moves the drone as `believed / real` newtons would move the model."""
    model = shipped("linear")
    thrusts = [model["inputs"].index(f"u{i}") for i in range(6)]
    learned = BELIEVED.allocation[:3] + np.array(model["linear"]["A"])[:3, thrusts]
    assert BELIEVED.mass / np.linalg.norm(learned, axis=0) == pytest.approx(MASS, rel=1e-3)
