"""Tests added after the first review: each one catches an error that the others let through."""

import json
from pathlib import Path

import numpy as np
import pytest

from knode_drone.observer import observe
from knode_drone.params import DroneParams
from knode_drone.platforms import (
    believed_quadrotor,
    fly_setup,
    make_model_dynamics,
    pulses,
)
from knode_drone.recorded import load_recorded
from knode_drone.residuals import residual_function
from knode_drone.setup import PRESETS, Setup
from knode_drone.thesis import load_thesis_model
from knode_drone.trajectory_file import PUSHES, hexarotor_file


def test_observer_on_the_recorded_flights():
    flights = load_recorded(split="free")[-3:] + load_recorded(split="wrench")
    dynamics = make_model_dynamics(PRESETS["MG-1"])
    learned = residual_function(load_thesis_model())
    for residual, expected in ((None, (0.737, 0.278)), (learned, (0.200, 0.278))):
        errors = [observe(dynamics, f.state, f.command, residual=residual) - f.wrench
                  for f in flights]  # fmt: skip
        squared = np.concatenate(errors) ** 2
        rmse = [np.sqrt(squared[:, part].sum(1).mean()) for part in (slice(0, 3), slice(3, 6))]
        assert rmse == pytest.approx(expected, rel=0.02)


def test_observer_returns_a_body_frame_force_when_the_drone_is_tilted():
    push = pulses((0.5, 2.0, [2.0, 0, 0, 0, 0, 0]))
    flight = fly_setup(Setup(), "aggressive", 3, wrench=push)
    tilt = np.abs(flight.state[:, 7:10]).max()
    assert tilt > 0.05  # otherwise the frames coincide and the test proves nothing
    truth = flight.wrench
    estimate = observe(make_model_dynamics(Setup()), flight.state, flight.command)
    # The estimate lags by 1 / gain = 10 ms: compare with the delayed push.
    assert np.abs(estimate[3:] - truth[:-3]).max() < 0.1


def test_trajectory_fixture_is_what_the_script_generates():
    path = Path(__file__).parent / "data" / "trajectory_wrench.json"
    dynamics = make_model_dynamics(PRESETS["MG-1"])
    flight = fly_setup(PRESETS["MG-1"], "eight", 6.5, wrench=PUSHES)
    learned = residual_function(load_thesis_model())
    fresh = hexarotor_file(
        flight, {"physics": ("", dynamics, None), "learned": ("", dynamics, learned)}
    )
    saved = json.loads(path.read_text())
    for name, drone in saved["drones"].items():
        for field, tolerance in (("frames", 0.11), ("wrench", 1e-3)):
            assert np.allclose(drone[field], fresh["drones"][name][field], atol=tolerance)
    # Estimates are not the truth: they lag, and the physics model reads a false force.
    wrench = {k: np.array(d["wrench"])[:, 1:] for k, d in fresh["drones"].items()}
    assert np.abs(wrench["physics"] - wrench["real"])[:, :3].max() > 0.3
    assert np.abs(wrench["learned"] - wrench["real"])[:, :3].max() > 0.02
    # Predictions are not told about the push: with it they end further from the real drone.
    quiet = fly_setup(PRESETS["MG-1"], "eight", 6.5)
    calm = hexarotor_file(quiet, {"learned": ("", dynamics, learned)})

    def gap(data):
        real, ghost = (np.array(data["drones"][k]["frames"])[:, 1:4] for k in ("real", "learned"))
        return np.linalg.norm(real - ghost, axis=1).max()

    assert gap(fresh) > 2 * gap(calm)


def test_quadrotor_push_reaches_every_axis():
    push = np.array([0.3, -0.2, 0.4, 0.004, -0.003, 0.002])
    flight = fly_setup(Setup("quadrotor"), "hover", 1.0, wrench=np.tile(push, (250, 1)))
    estimate = observe(make_model_dynamics(Setup("quadrotor")), flight.state, flight.command)
    assert np.allclose(estimate[-50:].mean(0), push, atol=np.array([0.03] * 3 + [5e-4] * 3))


def test_quadrotor_errors_change_only_what_they_name():
    true = DroneParams()

    def believed(**errors):
        return believed_quadrotor(true, errors)

    assert believed(mass=0.1).mass == pytest.approx(1.1 * true.mass)
    assert believed(mass=0.1).max_thrust == pytest.approx(true.max_thrust)
    assert believed(inertia=0.1).inertia == pytest.approx(1.1 * true.inertia)
    assert believed(c_f=0.1).max_thrust == pytest.approx(1.1 * true.max_thrust)
    assert believed(c_t=0.1).torque_ratio == pytest.approx(1.1 * true.torque_ratio)
    assert believed(arm=0.1).mixer()[1:3] == pytest.approx(1.1 * true.mixer()[1:3])
    # Reaction torque follows c_t alone: c_f moves thrust and ratio in opposite directions.
    p = believed(c_f=0.1)
    assert p.torque_ratio * p.max_thrust == pytest.approx(true.torque_ratio * true.max_thrust)


def test_rotor_friction_does_not_scale_the_push():
    push = np.tile([3.0, 0, 0, 0, 0, 0], (2, 1))

    def acceleration(effects, wrench):
        flight = fly_setup(Setup(effects=effects), "hover", 2 * 0.004, wrench=wrench)
        return (flight.state[1, 3:6] - flight.state[0, 3:6]) / 0.004

    for effects in ({}, {"rotor_friction": 0.1}):
        gained = acceleration(effects, push) - acceleration(effects, None)
        assert gained[0] == pytest.approx(3.0 / 2.81, rel=1e-3)


def test_preset_d_follows_the_paper():
    # Equation 28 and table I: air drag and rotor friction on the real drone, d1 = d2 = 0.1.
    assert dict(PRESETS["D"].effects) == {"air_drag": 0.1, "rotor_friction": 0.1}
    assert not PRESETS["D"].errors
    assert PRESETS["MGD"].errors == PRESETS["MG-1"].errors
