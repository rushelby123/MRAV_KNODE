import inspect
import json
from pathlib import Path

import numpy as np
import pytest

from knode_drone.observer import observe
from knode_drone.platforms import fly_setup, make_model_dynamics, pulses
from knode_drone.recorded import load_recorded
from knode_drone.residuals import residual_function
from knode_drone.setup import PRESETS, Setup
from knode_drone.thesis import load_thesis_model

TRUE = make_model_dynamics(PRESETS["perfect"])
MG1 = make_model_dynamics(PRESETS["MG-1"])


def test_estimate_never_sees_the_true_wrench():
    assert list(inspect.signature(observe).parameters) == [
        "dynamics", "states", "inputs", "dt", "gain", "residual"
    ]  # fmt: skip


@pytest.mark.parametrize("gain", [10.0, 100.0])
def test_converges_to_a_constant_push_with_time_constant_one_over_gain(gain):
    push = np.array([1.0, -2.0, 0.5, 0.05, -0.1, 0.2])
    # In hover: the observer integrates in the world frame, so if the body turns, a push that is
    # constant in the body frame is followed with a lag.
    flight = fly_setup(Setup(), "hover", 1, wrench=np.tile(push, (250, 1)))
    estimate = observe(TRUE, flight.state, flight.command, gain=gain)
    dt = 0.004
    # The discrete observer: error multiplied by (1 - gain dt) at each sample.
    expected = push * (1 - (1 - gain * dt) ** np.arange(250))[:, None]
    assert np.abs(estimate - expected).max() < 0.03 * np.abs(push).max()
    assert np.allclose(estimate[-1], push, atol=1e-2)
    reached = np.argmax(estimate[:, 1] / push[1] > 1 - np.exp(-1)) * dt
    assert reached == pytest.approx(1 / gain, abs=2 * dt)


@pytest.mark.parametrize("maneuver", ["hover", "eight", "aggressive"])
def test_reads_zero_when_nobody_pushes(maneuver):
    flight = fly_setup(Setup(), maneuver, 2)
    assert np.abs(observe(TRUE, flight.state, flight.command)).max() < 1e-9


def test_quadrotor_push():
    push = pulses((0.2, 1.0, [0.5, 0, 0, 0, 0, 0.01]))
    setup = Setup("quadrotor")
    flight = fly_setup(setup, "circle", 1.5, wrench=push)
    error = observe(make_model_dynamics(setup), flight.state, flight.command) - flight.wrench
    assert np.sqrt((error**2).mean(0))[:3].max() < 0.03


def test_wrong_parameters_show_a_false_wrench_in_hover():
    flight = fly_setup(PRESETS["MG-1"], "hover", 1)
    mo = observe(MG1, flight.state, flight.command)[-1]
    # In hover the true wrench balances the true weight: what is left is the model error.
    missing = (TRUE.wrench(flight.command[-1]) - MG1.wrench(flight.command[-1])) + np.array(
        [0, 0, (MG1.mass - TRUE.mass) * 9.81, 0, 0, 0]
    )
    assert np.allclose(mo, missing, atol=1e-6)
    assert abs(mo[2]) > 0.3
    nemo = observe(
        MG1, flight.state, flight.command, residual=residual_function(load_thesis_model())
    )[-1]
    assert abs(nemo[2]) < 0.1


def test_thesis_network_receives_the_estimate():
    seen = []
    learned = residual_function(load_thesis_model())

    def spy(x, u, w_ext):
        seen.append(w_ext.copy())
        return learned(x, u, w_ext)

    flight = load_recorded(split="wrench")[0]
    estimate = observe(MG1, flight.state[:300], flight.command[:300], residual=spy)
    assert np.array_equal(np.array(seen)[::4], estimate)  # four stages per step


def test_trajectory_fixture_has_the_wrench():
    path = Path(__file__).parent / "data" / "trajectory_wrench.json"
    assert path.stat().st_size < 300_000
    drones = json.loads(path.read_text())["drones"]
    times = np.array(drones["real"]["frames"])[:, 0]
    wrench = {k: np.array(d["wrench"]) for k, d in drones.items()}
    assert set(wrench) == {"real", "physics", "learned"}
    assert all(np.array_equal(w[:, 0], times) and w.shape[1] == 7 for w in wrench.values())
    assert np.abs(wrench["real"][:, 1:4]).max() > 2
