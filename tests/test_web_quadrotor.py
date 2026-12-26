"""The JavaScript quadrotor of the page against src/knode_drone/platforms.py."""

import importlib.util
import json
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pytest

from knode.residual import residual_function
from knode_drone.observer import observe
from knode_drone.params import DroneParams
from knode_drone.platforms import (
    _QuadrotorModel,
    believed_quadrotor,
    fly_setup,
    make_model_dynamics,
    pulses,
)
from knode_drone.setup import Setup, key
from knode_drone.trajectories import MANEUVERS

ROOT = Path(__file__).parents[1]
spec = importlib.util.spec_from_file_location("web_build", ROOT / "web" / "build.py")
web_build = importlib.util.module_from_spec(spec)
spec.loader.exec_module(web_build)

pytestmark = pytest.mark.skipif(shutil.which("node") is None, reason="node is not installed")

# Fixed before the first comparison. The real drone is integrated by MuJoCo in Python and by the
# same semi-implicit Euler scheme with the same 1 ms step in JavaScript, both in double precision,
# so what is left is rounding, amplified by the closed loop over a few thousand steps. 1e-6 (m, m/s,
# rad/s, V, N) is the bound already used for the previous quadrotor page, far below any effect.
TOLERANCE = 1e-6
SECONDS = 4.0
DATA = web_build.lab_data()["quadrotor"]
PARAMS, GAINS, ALTITUDE = DATA["params"], DATA["gains"], DATA["altitude"]
ERRORS = {"mass": -0.05, "inertia": 0.1, "arm": -0.05, "c_t": -0.2, "c_f": 0.15}
EFFECTS = {
    "air_drag": 0.1,
    "rotor_friction": 0.05,
    "quadratic_thrust": 0.8,
    "saturation": 1,
    "motor_lag": 0.03,
    "battery": 0.4,
    "payload": 0.1,
    "wind": 0.3,
}
PUSH = [(1.0, 1.5, [1.0, -0.5, 1.5, 0.02, -0.02, 0.01])]


def node(case):
    out = subprocess.run(
        ["node", ROOT / "tests" / "web_quadrotor_case.js"],
        input=json.dumps(case),
        capture_output=True,
        text=True,
        check=True,
    )
    return json.loads(out.stdout)


def made_up_model():
    """Commands, body velocity, rates and voltage as inputs, a linear part, a network and a lag."""
    rng = np.random.default_rng(0)
    inputs = [f"u{i}" for i in range(4)] + [f"vb{i}" for i in range(3)]
    inputs += [f"w{i}" for i in range(3)] + ["voltage"]
    n = len(inputs)
    linear = {"A": rng.normal(0, 0.003, (6, n)).tolist(), "b": rng.normal(0, 0.003, 6).tolist()}

    def layer(out, into):
        return {
            "W": rng.normal(0, 0.3, (out, into)).tolist(),
            "b": rng.normal(0, 0.1, out).tolist(),
        }

    return {
        "inputs": inputs,
        "linear": linear,
        "nets": [
            {
                "inputs": [0, 1, 6, 10],
                "outputs": [2, 3],
                "mean": [0.6, 0.6, 0, 15],
                "std": [0.1, 0.1, 1, 1],
                "scale": [0.2, 0.002],
                "layers": [layer(8, 4), layer(2, 8)],
            }
        ],
        "lag": {"tau": 0.02},
    }


def filtered(u, lag, start):
    state, blend, out = np.full(4, start), 1 - np.exp(-0.004 / lag["tau"]), []
    for row in u:
        state = state + blend * (row - state)
        out.append(state)
    return np.array(out)


@pytest.mark.parametrize("maneuver", ["circle", "aggressive"])
def test_flight_push_observers_and_predictions(maneuver):
    setup = Setup("quadrotor", ERRORS, EFFECTS)
    model = made_up_model()
    steps, free = round(SECONDS / 0.004), 125
    push = [{"start": s, "duration": d, "wrench": w} for s, d, w in PUSH]
    js = node(
        {
            "kind": "flight",
            "params": PARAMS,
            "gains": GAINS,
            "altitude": ALTITUDE,
            "axes": MANEUVERS[maneuver],
            "setup": setup.to_dict(),
            "model": model,
            "steps": steps,
            "free": free,
            "push": push,
        }
    )
    believed = believed_quadrotor(DroneParams(), ERRORS).to_dict()
    for name in ("mass", "arm", "jx", "jz", "hover_command", "thrust_slope", "max_thrust"):
        assert js["believed"][name] == pytest.approx(believed[name], abs=1e-12), name
    assert np.abs(np.array(js["believed"]["mixer"]) - believed["mixer"]).max() < 1e-12

    flight = fly_setup(setup, maneuver, SECONDS, wrench=pulses(*PUSH))
    for name in ("state", "command", "voltage", "soc", "thrust", "wrench"):
        assert np.abs(np.array(js[name]) - getattr(flight, name)).max() < TOLERANCE, name

    dynamics = make_model_dynamics(setup)
    residual = residual_function(model, flight.voltage[0])
    lagged = filtered(flight.command, model["lag"], believed["hover_command"])
    expected = observe(dynamics, flight.state, flight.command)
    assert np.abs(np.array(js["estimate"]["mo"]) - expected).max() < TOLERANCE
    expected = observe(dynamics, flight.state, lagged, residual=residual)
    assert np.abs(np.array(js["estimate"]["nemo"]) - expected).max() < TOLERANCE

    for name, u, r in (("physics", flight.command, None), ("learned", lagged, residual)):
        x, rows = flight.state[0], []
        for k in range(free):
            x = dynamics.step(x, u[k], None, r)
            rows.append(x)
        assert np.abs(np.array(js["free"][name]) - np.array(rows)).max() < TOLERANCE, name


def run_config(model, test, drain=1, **effects):
    setup = Setup(
        "quadrotor", {}, {"quadratic_thrust": 1, "saturation": 1, "battery": 0.3} | effects
    )
    return setup, {
        "params": PARAMS,
        "gains": GAINS,
        "altitude": ALTITUDE,
        "axes": MANEUVERS["circle"],
        "setup": setup.to_dict(),
        "model": model,
        "test": test,
        "horizon": 0.5,
        "drain": drain,
    }


def test_short_prediction_holds_the_voltage_of_its_start():
    """The number on the first screen. The model never sees a voltage measured later."""
    model = made_up_model() | {"lag": None}
    samples, steps = 125, 8 * 125
    setup, config = run_config(model, "short")
    js = node({"kind": "run", "config": config, "steps": steps})
    flight = fly_setup(setup, "circle", (steps + 1) * 0.004)
    dynamics = make_model_dynamics(setup)
    errors = []
    for start in range(4 * samples, steps, samples):
        x = flight.state[start]
        residual = residual_function(model, flight.voltage[start])
        for k in range(samples):
            x = dynamics.step(x, flight.command[start + k], None, residual)
        errors.append(np.linalg.norm(x[:3] - flight.state[start + samples, :3]))
    assert abs(js["numbers"]["learned"]["dist"] - np.mean(errors)) < TOLERANCE
    held = np.array(js["voltages"])[:, 1]
    assert len(np.unique(held)) == 9  # one value per prediction, and the one just started
    assert held[samples] == pytest.approx(flight.voltage[samples], abs=TOLERANCE)


def test_the_real_drone_asks_for_more_as_the_battery_drains():
    _, config = run_config(None, "closed", drain=20)
    early = node({"kind": "run", "config": config, "steps": 500})["commands"]
    late = node({"kind": "run", "config": config, "steps": 4000})["commands"]
    assert late["real"] > early["real"] + 0.01
    assert late["real"] > late["physics"] + 0.02


def test_free_run_keeps_the_voltage_of_takeoff():
    _, config = run_config(made_up_model(), "free", drain=20)
    voltages = np.array(node({"kind": "run", "config": config, "steps": 300})["voltages"])
    assert len(np.unique(voltages[:, 1])) == 1
    assert voltages[-1, 0] != voltages[-1, 1]


@pytest.mark.parametrize("soc", [1.0, 0.2])
def test_error_by_distance_from_hover(soc):
    """The "More" chart against the Python model of the real drone, settled at each command."""
    effects = {"quadratic_thrust": 1, "battery": 1, "saturation": 1, "payload": 0.1,
               "rotor_friction": 0.05}  # fmt: skip
    setup = Setup("quadrotor", {"mass": -0.05, "c_f": 0.1}, effects)
    offsets = [-0.2, 0.0, 0.15, 0.3, 0.7]
    learned = made_up_model() | {"lag": None}
    js = node(
        {
            "kind": "sweep",
            "params": PARAMS,
            "setup": setup.to_dict(),
            "soc": soc,
            "offsets": offsets,
            "model": learned,
        }
    )
    true, dynamics = DroneParams(), make_model_dynamics(setup)
    for offset, row in zip(offsets, js["rows"], strict=True):
        u = np.full(4, true.hover_command + offset)
        model = _QuadrotorModel(true, effects)
        model.reset(soc)
        for _ in range(300):
            model.soc = soc
            force, _ = model.step(u, np.eye(3), np.zeros(3), np.zeros(3), 0.004)
        missing = dynamics.mass * force[2] / (true.mass + 0.1) - dynamics.wrench(u)[2]
        assert row["physics"] == pytest.approx(abs(missing), abs=TOLERANCE)
        x = np.zeros(13)
        x[6] = 1
        added = residual_function(learned, model.voltage)(x, u, np.zeros(6))[2]
        assert abs(added) > 1e-3
        assert row["learned"] == pytest.approx(abs(missing - added), abs=TOLERANCE)
    assert true.hover_command + offsets[-1] > 1  # the last point is beyond the command limit


def test_model_key_ignores_only_the_charge():
    base = {"platform": "quadrotor", "effects": {"battery": 1, "saturation": 1}}
    low = {"platform": "quadrotor", "effects": {"battery": 0.35, "saturation": 1}}
    off = {"platform": "quadrotor", "effects": {"saturation": 1}}
    keys = node({"kind": "keys", "setups": [base, low, off]})["keys"]
    assert keys[0] == keys[1] == key(base)
    assert keys[2] == key(off)
