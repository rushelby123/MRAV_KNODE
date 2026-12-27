"""The JavaScript hexarotor of the page against src/knode_drone."""

import importlib.util
import json
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pytest

from knode_drone import hexarotor
from knode_drone.observer import observe
from knode_drone.platforms import fly_setup, make_model_dynamics, pulses
from knode_drone.residuals import residual_function
from knode_drone.setup import PRESETS, Setup, key
from knode_drone.thesis import load_thesis_model

ROOT = Path(__file__).parents[1]
spec = importlib.util.spec_from_file_location("web_build", ROOT / "web" / "build.py")
web_build = importlib.util.module_from_spec(spec)
spec.loader.exec_module(web_build)

pytestmark = pytest.mark.skipif(shutil.which("node") is None, reason="node is not installed")

# Fixed before the first comparison: both integrate the same RK4 in double precision.
TOLERANCE = 1e-6
SECONDS = 4.0
PARAMS = web_build.lab_data()["hexarotor"]["params"]
ALTITUDE = web_build.lab_data()["hexarotor"]["altitude"]
EFFECTS = {
    "air_drag": 0.1,
    "rotor_friction": 0.1,
    "saturation": 1,
    "motor_lag": 0.03,
    "payload": 0.2,
    "wind": 1.5,
}
PUSH = [(1.0, 1.5, [4, -2, 3, 0.15, -0.1, 0.1])]


def node(case):
    out = subprocess.run(
        ["node", ROOT / "tests" / "web_hexarotor_case.js"],
        input=json.dumps(case),
        capture_output=True,
        text=True,
        check=True,
    )
    return json.loads(out.stdout)


def made_up_model():
    """Every feature of the format: body velocity, normalisation, scale, linear part and lag."""
    rng = np.random.default_rng(0)
    inputs = [f"u{i}" for i in range(6)] + [
        "vb0",
        "vb1",
        "vb2",
        "vw0",
        "w0",
        "w1",
        "w2",
        "f0",
        "t2",
    ]
    n = len(inputs)

    def layer(out, into):
        return {
            "W": rng.normal(0, 0.3, (out, into)).tolist(),
            "b": rng.normal(0, 0.1, out).tolist(),
        }

    return {
        "inputs": inputs,
        "linear": {
            "A": rng.normal(0, 0.01, (6, n)).tolist(),
            "b": rng.normal(0, 0.05, 6).tolist(),
        },
        "nets": [
            {
                "inputs": [0, 3, 6, 7, 10, 13],
                "outputs": [2, 4],
                "mean": rng.normal(0, 1, 6).tolist(),
                "std": rng.uniform(0.5, 2, 6).tolist(),
                "scale": [0.2, 0.05],
                "layers": [layer(8, 6), layer(2, 8)],
            }
        ],
        "lag": {"tau": 0.02},
    }


def filtered(u, lag):
    if not lag:
        return u
    state = np.full(6, hexarotor.HexaParams().hover_thrust)
    blend = 1 - np.exp(-0.004 / lag["tau"])
    out = []
    for row in u:
        state = state + blend * (row - state)
        out.append(state)
    return np.array(out)


@pytest.mark.parametrize(
    "setup, maneuver",
    [
        (PRESETS["MG-1"], "circle"),
        (Setup(errors=PRESETS["MG-2"].errors, effects=EFFECTS), "aggressive"),
        (PRESETS["MGD"], "eight"),
    ],
)
def test_flight_push_observers_and_predictions(setup, maneuver):
    models = {"thesis": load_thesis_model(), "made_up": made_up_model()}
    steps, free = round(SECONDS / 0.004), 250
    push = [{"start": s, "duration": d, "wrench": w} for s, d, w in PUSH]
    js = node(
        {
            "kind": "flight",
            "params": PARAMS,
            "altitude": ALTITUDE,
            "axes": hexarotor.MANEUVERS[maneuver],
            "setup": {"errors": setup.errors, "effects": setup.effects},
            "models": models,
            "steps": steps,
            "free": free,
            "push": push,
        }
    )
    flight = fly_setup(setup, maneuver, SECONDS, wrench=pulses(*PUSH))
    assert np.abs(np.array(js["state"]) - flight.state).max() < TOLERANCE
    assert np.abs(np.array(js["command"]) - flight.command).max() < TOLERANCE
    assert np.abs(np.array(js["wrench"]) - flight.wrench).max() < TOLERANCE

    dynamics = make_model_dynamics(setup)
    for name in ("mo", *models):
        model = models.get(name)
        u = filtered(flight.command, model and model["lag"])
        residual = model and residual_function(model)
        expected = observe(dynamics, flight.state, u, residual=residual)
        assert np.abs(np.array(js["estimate"][name]) - expected).max() < TOLERANCE, name

    for name in ("physics", *models):
        model = models.get(name)
        u = filtered(flight.command, model and model["lag"])
        residual = model and residual_function(model)
        x, rows = flight.state[0], []
        for k in range(free):
            x = dynamics.step(x, u[k], None, residual)
            rows.append(x)
        assert np.abs(np.array(js["free"][name]) - np.array(rows)).max() < TOLERANCE, name


def test_short_prediction_of_the_page():
    """The number on the first screen: mean distance at the end of the last four horizons."""
    setup, horizon, samples = PRESETS["MG-1"], 0.5, 125
    model = load_thesis_model()
    steps = 8 * samples
    config = {
        "params": PARAMS,
        "altitude": ALTITUDE,
        "axes": hexarotor.MANEUVERS["circle"],
        "setup": setup.to_dict(),
        "model": model,
        "test": "short",
        "horizon": horizon,
    }
    js = node({"kind": "run", "config": config, "steps": steps})
    flight = fly_setup(setup, "circle", (steps + 1) * 0.004)
    dynamics = make_model_dynamics(setup)
    for name, residual in (("physics", None), ("learned", residual_function(model))):
        errors = []
        for start in range(4 * samples, steps, samples):
            x = flight.state[start]
            for k in range(samples):
                x = dynamics.step(x, flight.command[start + k], None, residual)
            errors.append(np.linalg.norm(x[:3] - flight.state[start + samples, :3]))
        assert abs(js["numbers"][name]["dist"] - np.mean(errors)) < TOLERANCE


def test_each_observer_of_the_page_has_its_own_gain():
    setup, model, steps = PRESETS["wrong-parameters"], load_thesis_model(), 500
    gain = {"physics": 1.0, "learned": 3.0}
    config = {
        "params": PARAMS,
        "altitude": ALTITUDE,
        "axes": hexarotor.MANEUVERS["circle"],
        "setup": setup.to_dict(),
        "model": model,
        "test": "wrench",
        "gain": gain,
    }
    history = node({"kind": "run", "config": config, "steps": steps})["history"]
    flight = fly_setup(setup, "circle", steps * 0.004)
    dynamics = make_model_dynamics(setup)
    for name, residual in (("physics", None), ("learned", residual_function(model))):
        u = filtered(flight.command, residual and model["lag"])
        expected = observe(dynamics, flight.state, u, gain=gain[name], residual=residual)[::5]
        found = np.array([h[name] for h in history])
        assert np.abs(found - expected[: len(found)]).max() < TOLERANCE, name


def test_true_residual_closes_the_physics_model():
    """With no effects, physics + the residual of the chart reproduces the real acceleration."""
    setup = PRESETS["MG-1"]
    config = {
        "params": PARAMS,
        "altitude": ALTITUDE,
        "axes": hexarotor.MANEUVERS["eight"],
        "setup": setup.to_dict(),
        "test": "free",
    }
    js = node({"kind": "run", "config": config, "steps": 6})
    flight = fly_setup(setup, "eight", 0.03)
    truth = hexarotor.model_dynamics(hexarotor.HexaParams())
    believed = make_model_dynamics(setup)
    x, u = flight.state[5], flight.command[5]
    missing = js["history"][-1]["true"]
    assert np.abs(believed(x, u, None, np.array(missing)) - truth(x, u)).max() < TOLERANCE


def test_setup_key_matches_python():
    rng = np.random.default_rng(1)
    names = ["mass", "inertia", "tilt", "arm", "c_t", "c_f"]
    setups = [p.to_dict() for p in PRESETS.values()]
    setups += [
        {
            "platform": "hexarotor",
            "errors": {n: float(rng.uniform(-0.5, 0.5)) for n in names},
            "effects": {"wind": float(rng.uniform(-3, 3)), "payload": float(rng.choice([0, 1e-7]))},
        }
        for _ in range(200)
    ]
    # Values on a rounding boundary.
    setups.append({"platform": "hexarotor", "errors": {"mass": -0.0000005, "arm": 0.1234565}})
    assert node({"kind": "keys", "setups": setups, "verdicts": []})["keys"] == [
        key(s) for s in setups
    ]


def test_verdict_says_when_the_learned_model_loses():
    def case(physics, learned):
        numbers = {
            "physics": {"dist": physics, "angle": 1},
            "learned": {"dist": learned, "angle": 1},
        }
        return {"test": "short", "horizon": 0.5, "numbers": numbers, "name": "the network"}

    said = node({"kind": "keys", "setups": [], "verdicts": [case(0.12, 0.01), case(0.01, 0.12)]})[
        "verdicts"
    ]
    assert said[0] == "Over the next 0.5 s the physics misses by 12 cm, the network by 1.0 cm."
    assert "more than the physics" in said[1] and "makes things worse" in said[1]


def test_verdict_says_when_only_the_attitude_is_worse():
    def case(angle):
        numbers = {
            "physics": {"dist": 0.12, "angle": 0.5},
            "learned": {"dist": 0.01, "angle": angle},
        }
        return {"test": "short", "horizon": 0.5, "numbers": numbers, "name": "the network"}

    worse, better = node({"kind": "keys", "setups": [], "verdicts": [case(1.5), case(0.2)]})[
        "verdicts"
    ]
    assert worse.endswith("Its attitude is worse, though: 1.50° against 0.50°.")
    assert "attitude" not in better
