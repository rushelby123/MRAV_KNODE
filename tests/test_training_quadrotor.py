"""Quadrotor training, input lag, parallel flights and the cache version."""

import importlib.util
import json
import os
import signal
import subprocess
import sys
import time
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
import torch

from knode import residual, runs
from knode.residual import (
    QUADROTOR_INPUTS,
    Stage,
    hover_input,
    lag_filtered,
    learn_lag,
    observer_error,
    residual_function,
    rollout_error,
)
from knode_drone.params import DroneParams
from knode_drone.platforms import make_model_dynamics
from knode_drone.setup import PRESETS, Setup, key
from knode_drone.simulate import Flight

ROOT = Path(__file__).parents[1]
QUADROTOR = Setup(
    "quadrotor",
    effects={"air_drag": 0.1, "quadratic_thrust": 1, "saturation": 1, "battery": 1},
)
DYNAMICS = make_model_dynamics(QUADROTOR)
SMALL = runs.Config(
    seconds=3.0,
    train_random=3,
    validation_random=1,
    test_random=1,
    wrench_random=1,
    named=False,
    stages=(Stage(0, 30, 64, check_every=10), Stage(25, 3, 16)),
)


def synthetic(seed, steps=300, tau=None, voltage_gain=0.0):
    """The physics model, driven by lagged commands and pushed up by the voltage at hover."""
    rng = np.random.default_rng(seed)
    hover = DroneParams().hover_command
    u = hover + rng.uniform(-0.1, 0.1, (steps // 10, 4)).repeat(10, 0)
    voltage = 15 + rng.uniform(-1, 1) + 0 * u[:, 0]
    zero = np.zeros(steps)
    x = np.zeros(13)
    x[6] = 1
    flight = Flight(zero, np.tile(x, (steps, 1)), u, voltage, zero, u, np.zeros((steps, 6)))
    fed = flight if tau is None else lag_filtered([flight], tau, hover_input(DYNAMICS))[0]
    states = [x]
    for k in range(steps - 1):
        push = np.array([0, 0, voltage_gain * (voltage[k] - 15), 0, 0, 0])
        states.append(DYNAMICS.step(states[-1], fed.command[k], None, push))
    return replace(flight, state=np.array(states))


def voltage_model(gain=1.0):
    """A residual that is `gain` newtons upwards per volt, around 15 V."""
    a = np.zeros((6, len(QUADROTOR_INPUTS)))
    a[2, -1] = gain
    b = np.zeros(6)
    b[2] = -15 * gain
    return {"inputs": QUADROTOR_INPUTS, "linear": {"A": a.tolist(), "b": b.tolist()}, "nets": []}


def test_the_observer_reads_the_present_voltage():
    """A prediction holds the voltage of its start; the observer has the one of every sample."""
    flight = synthetic(3, steps=400)
    voltage = 15 + np.linspace(1.0, -1.0, 400)
    states = [flight.state[0]]
    for k in range(399):
        push = np.array([0, 0, voltage[k] - 15, 0, 0, 0])
        states.append(DYNAMICS.step(states[-1], flight.command[k], None, push))
    flight = replace(flight, state=np.array(states), voltage=voltage)
    mo = observer_error(DYNAMICS, [flight, flight])
    nemo = observer_error(DYNAMICS, [flight, flight], voltage_model())
    assert mo["force"] > 0.4
    assert nemo["force"] < 1e-9


def test_hover_input_is_the_believed_hover_command():
    dynamics = make_model_dynamics(Setup("quadrotor", {"mass": 0.2, "c_f": -0.1}))
    u = hover_input(dynamics)
    assert np.allclose(dynamics.wrench(u), [0, 0, dynamics.mass * dynamics.gravity, 0, 0, 0])
    assert np.allclose(u, u[0]) and u[0] > DroneParams().hover_command


def test_lag_filter_reads_past_commands_only():
    command = np.random.default_rng(0).uniform(0, 1, (20, 4))
    flight = Flight(*[np.zeros(20)] * 2, command, *[np.zeros(20)] * 3)
    start = np.full(4, 0.6)
    out = lag_filtered([flight], 0.03, start)[0].command
    blend = 1 - np.exp(-0.004 / 0.03)
    assert np.allclose(out[0], start + blend * (command[0] - start))
    assert np.allclose(out[7], out[6] + blend * (command[7] - out[6]))
    later = command.copy()
    later[10:] = 0
    changed = lag_filtered([replace(flight, command=later)], 0.03, start)[0].command
    assert np.array_equal(changed[:10], out[:10]) and not np.allclose(changed[10], out[10])
    assert np.array_equal(flight.command, command)


def test_rollout_applies_the_lag_of_a_model():
    flight = synthetic(1, tau=0.03)
    model = {"inputs": QUADROTOR_INPUTS, "linear": None, "nets": []}
    lagged = rollout_error(DYNAMICS, [flight], model | {"lag": {"tau": 0.03}}, [0.2])
    plain = rollout_error(DYNAMICS, [flight], model | {"lag": None}, [0.2])
    # The first prediction starts at sample 5, with the filter already run over the samples before.
    assert lagged["linear"][0] < 1e-9 and lagged["angular"][0] < 1e-9
    assert plain["linear"][0] > 1e-3


def test_lag_is_learned_from_the_data():
    train = [synthetic(s, tau=0.03) for s in (1, 2, 3)]
    tau = learn_lag(DYNAMICS, train, [synthetic(4, tau=0.03)], QUADROTOR_INPUTS)
    assert tau == pytest.approx(0.03, rel=0.05)


def test_predictions_hold_the_voltage_of_their_start():
    # Level and at rest at the hover command: the only force left is the one of the model.
    flight = synthetic(1, steps=131)
    x = np.zeros((131, 13))
    x[:, 6] = 1
    u = np.tile(hover_input(DYNAMICS), (131, 1))
    flight = replace(flight, state=x, command=u)
    # One horizon of 125 samples and a huge `every`: a single prediction, from sample 5.
    error = lambda f, **kw: rollout_error(  # noqa: E731
        DYNAMICS, [f], voltage_model(), [0.5], every=10_000, **kw
    )["linear"][0]
    later = flight.voltage.copy()
    later[6:] += 1
    at_start = flight.voltage.copy()
    at_start[5] += 1
    assert error(replace(flight, voltage=later)) == error(flight)
    assert error(replace(flight, voltage=at_start)) != error(flight)
    assert error(replace(flight, voltage=later), measured_voltage=True) != error(flight)
    # Held means: 0.5 s of constant push, (V - 15) N on the 1 kg drone.
    expected = abs(flight.voltage[5] - 15) * 0.5 / DYNAMICS.mass
    assert error(flight) == pytest.approx(expected, rel=1e-6)


def test_training_windows_hold_the_first_voltage():
    flight = synthetic(1, steps=60)
    flight = replace(flight, voltage=np.arange(60.0))
    x, u, w, voltage = residual._Windows([flight], 25).batch(torch.tensor([0, 7]))
    assert voltage.tolist() == [0.0, 7.0]


def test_training_uses_the_voltage_it_reads():
    """The flights differ only in voltage, which pushes the drone: the fit must find the push."""
    train = [synthetic(s, voltage_gain=0.5) for s in (1, 2, 3, 4)]
    linear = residual.fit_linear(DYNAMICS, train, QUADROTOR_INPUTS)
    assert linear["A"][2][-1] == pytest.approx(0.5, rel=1e-3)
    test = [synthetic(9, voltage_gain=0.5)]
    model = {"inputs": QUADROTOR_INPUTS, "linear": linear, "nets": []}
    assert rollout_error(DYNAMICS, test, model, [0.5])["linear"][0] < 1e-3


def test_noise_reaches_the_voltage_and_keeps_the_state_noise_of_before():
    flight = synthetic(1)
    noisy = runs.add_noise([flight], 0)[0]
    assert 0.03 < (noisy.voltage - flight.voltage).std() < 0.07
    silent = runs.add_noise([replace(flight, voltage=None)], 0)[0]
    assert np.array_equal(silent.state, noisy.state)


def test_quadrotor_battery_identity_and_charges(tmp_path):
    low = replace(QUADROTOR, effects=QUADROTOR.effects | {"battery": 0.4})
    model = runs.train(low, "linear", runs_dir=tmp_path, config=SMALL)
    assert model["setup"]["effects"]["battery"] == 1 and model["key"] == key(QUADROTOR)
    assert model["hash"] == runs.train(QUADROTOR, "linear", runs_dir=tmp_path, config=SMALL)["hash"]
    assert len(list((tmp_path / "flights").iterdir())) == 1
    flights = runs.generated_flights(QUADROTOR, SMALL, runs_dir=tmp_path)
    charges = [f.soc[0] for split in flights.values() for f in split]
    assert all(runs.CHARGES[0] <= c <= runs.CHARGES[1] for c in charges)
    assert max(charges) - min(charges) > 0.3
    assert model["inputs"] == QUADROTOR_INPUTS and model["lag"] is None
    assert set(model["metrics"]) == {"horizons", "free", "wrench", "observer"}


def test_quadrotor_hybrid_trains_and_reproduces_its_metrics(tmp_path):
    model = runs.train(QUADROTOR, "linear+network", runs_dir=tmp_path, config=SMALL)
    assert [n["inputs"][-1] for n in model["nets"]] == [10, 10]  # both branches read the voltage
    flights = runs.generated_flights(QUADROTOR, SMALL, runs_dir=tmp_path)
    again = runs.evaluate_model(QUADROTOR, model, flights)
    assert again["free"]["model"] == model["metrics"]["free"]["model"]
    z = np.random.default_rng(0).normal(size=(3, 13))
    z[:, 6:10] = [1, 0, 0, 0]
    u, function = np.full((3, 4), 0.6), residual_function(model, 15.0)
    assert np.isfinite(function(z, u)).all()


def test_recordings_are_of_the_hexarotor_only(tmp_path):
    with pytest.raises(ValueError, match="hexarotor"):
        runs.train(QUADROTOR, "linear", data={"source": "recorded-main"}, runs_dir=tmp_path)


def test_parallel_flights_are_bit_identical(tmp_path):
    config = runs.Config(seconds=1.0, train_random=3, validation_random=1, test_random=1,
                         wrench_random=1, named=False)  # fmt: skip
    seen = []
    one = runs.generated_flights(QUADROTOR, config, runs_dir=tmp_path / "one", processes=1)
    three = runs.generated_flights(
        QUADROTOR, config, runs_dir=tmp_path / "three", processes=3, on_progress=seen.append
    )
    for split in one:
        for a, b in zip(one[split], three[split], strict=True):
            for name in ("state", "command", "voltage", "soc", "thrust", "wrench"):
                assert getattr(a, name).tobytes() == getattr(b, name).tobytes(), (split, name)
    assert [p["step"] for p in seen] == [1, 2, 3, 4, 5, 6]
    assert set(seen[0]) == {"phase", "step", "steps", "elapsed"}
    assert seen[0]["phase"] == "flights" and seen[0]["steps"] == 6


def test_flights_keep_their_place_whatever_finishes_first():
    # The first flight is much longer than the others, so it is the last to come back.
    jobs = [(QUADROTOR, "hover", s, False, seconds) for s, seconds in enumerate((8.0, 0.5, 0.5))]
    flights = runs._fly_all(jobs, 3)
    assert [len(f.state) for f in flights] == [2000, 125, 125]
    assert not np.array_equal(flights[1].command, flights[2].command)


def test_stop_during_parallel_flights(tmp_path):
    seen = []
    began = time.perf_counter()
    with pytest.raises(runs.Stopped):
        runs.generated_flights(
            QUADROTOR, runs.Config(seconds=2.0), runs_dir=tmp_path,
            on_progress=seen.append, should_stop=lambda: len(seen) > 0,
        )  # fmt: skip
    # 42 flights are planned: only those already running may still finish.
    assert len(seen) < 10 and time.perf_counter() - began < 20
    assert not list(tmp_path.glob("flights/*.npz"))


def descendants(pid):
    found = []
    for task in Path(f"/proc/{pid}/task").glob("*/children"):
        for child in task.read_text().split():
            found += [int(child), *descendants(int(child))]
    return found


def alive(pid):
    try:
        return Path(f"/proc/{pid}/stat").read_text().rsplit(") ", 1)[1][0] != "Z"
    except (FileNotFoundError, ProcessLookupError):
        return False


@pytest.mark.skipif(not Path("/proc/self/task").exists(), reason="needs /proc")
def test_flight_processes_die_with_their_parent():
    """The lab may kill the training process: nothing it started may keep flying."""
    code = (
        "from knode import runs\n"
        "from knode_drone.setup import Setup\n"
        "jobs = [(Setup('quadrotor'), 'hover', s, False, 600.0) for s in range(3)]\n"
        "runs._fly_all(jobs, 3)\n"
    )
    parent = subprocess.Popen([sys.executable, "-c", code])
    children = []
    try:
        deadline = time.time() + 30
        while time.time() < deadline and len(children) < 3:
            time.sleep(0.2)
            children = descendants(parent.pid)
        assert len(children) >= 3
        time.sleep(4)  # the workers have imported and are flying
        os.kill(parent.pid, signal.SIGKILL)
        parent.wait()
        deadline = time.time() + 10
        while time.time() < deadline and any(map(alive, children)):
            time.sleep(0.2)
        assert not [c for c in children if alive(c)]
    finally:
        parent.kill()
        for child in children:
            if alive(child):
                os.kill(child, signal.SIGKILL)


def test_cache_version(tmp_path, monkeypatch):
    for platform in ("hexarotor", "quadrotor"):  # whatever the present versions are
        monkeypatch.setitem(runs.CACHE_VERSION, platform, 1)
    setup = PRESETS["M"]
    model = runs.train(setup, "linear", runs_dir=tmp_path, config=SMALL)
    path = tmp_path / model["hash"] / "model.json"
    assert model["version"] == 1

    def forbidden(*args, **kwargs):
        raise AssertionError("trained again")

    monkeypatch.setattr(runs, "fit_linear", forbidden)
    # A file written before the version existed is version 1: it stays valid.
    old = {k: v for k, v in model.items() if k != "version"}
    path.write_text(json.dumps(old))
    assert runs.train(setup, "linear", runs_dir=tmp_path, config=SMALL) == old
    # A change for the quadrotor leaves the hexarotor alone.
    monkeypatch.setitem(runs.CACHE_VERSION, "quadrotor", 2)
    assert runs.train(setup, "linear", runs_dir=tmp_path, config=SMALL) == old
    monkeypatch.setitem(runs.CACHE_VERSION, "hexarotor", 2)
    with pytest.raises(AssertionError, match="trained again"):
        runs.train(setup, "linear", runs_dir=tmp_path, config=SMALL)


def test_flights_version(tmp_path, monkeypatch):
    runs.generated_flights(PRESETS["M"], SMALL, runs_dir=tmp_path)
    monkeypatch.setitem(runs.FLIGHTS_VERSION, "hexarotor", 2)
    runs.generated_flights(PRESETS["M"], SMALL, runs_dir=tmp_path)
    assert len(list((tmp_path / "flights").iterdir())) == 2


def load(name, path):
    spec = importlib.util.spec_from_file_location(name, ROOT / path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_command_history_holds_past_commands_only():
    motor_lag = load("motor_lag", "experiments/motor_lag.py")
    command = np.random.default_rng(0).uniform(0, 1, (40, 4))
    flight = Flight(*[np.zeros(40)] * 2, command, *[np.zeros(40)] * 3)
    start = np.full(4, 0.6)
    out = motor_lag.with_history([flight], start)[0].command
    for column, delay in enumerate(motor_lag.DELAYS):
        block = out[:, 4 * column : 4 * column + 4]
        assert np.array_equal(block[delay:], command[: 40 - delay]), delay
        assert (block[:delay] == 0.6).all()
    physics, names = motor_lag.history_problem(DYNAMICS)
    assert len(names) == out.shape[1] + 7
    assert np.allclose(physics.wrench(out), DYNAMICS.wrench(command))


def test_the_page_finds_the_shipped_quadrotor_models_by_key():
    build = load("web_build", "web/build.py")
    shipped = [m for m in build.models() if m["setup"]["platform"] == "quadrotor"]
    plain = [m for m in shipped if "motor_lag" not in m["setup"]["effects"]]
    lagged = [m for m in shipped if "motor_lag" in m["setup"]["effects"]]
    for found in (plain, lagged):
        assert {m["model"] for m in found} == {"linear", "linear+network", "paper"}
    assert all(m["lag"] is None for m in plain)
    assert all(m["lag"]["tau"] == pytest.approx(0.03, rel=0.2) for m in lagged)
    for m in shipped:
        assert m["key"] == key(m["setup"]) and m["setup"]["effects"]["battery"] == 1
    setups = {e["id"]: e["setup"] for e in [*build.experiments(), *build.starts(build.models())]}
    assert key(setups["quadrotor-battery"]) == plain[0]["key"]
    assert key(setups["quadrotor-lag"]) == lagged[0]["key"]
    # The page's own key, with another charge on the slider, is the key of the stored model.
    code = (
        "const Lab = require('./web/lab.js');"
        "const s = JSON.parse(require('fs').readFileSync(0));"
        "s.effects.battery = 0.35; console.log(Lab.modelKey(s));"
    )
    for m in (plain[0], lagged[0]):
        out = subprocess.run(
            ["node", "-e", code], cwd=ROOT, input=json.dumps(m["setup"]),
            capture_output=True, text=True, check=True,
        )  # fmt: skip
        assert out.stdout.strip() == m["key"]


@pytest.mark.parametrize(("platform", "tau"), [("quadrotor", 0.03), ("hexarotor", 0.05)])
def test_training_with_motor_lag_uses_the_estimated_motor_states(
    platform, tau, tmp_path, monkeypatch
):
    base = QUADROTOR if platform == "quadrotor" else PRESETS["perfect"]
    setup = replace(base, effects=base.effects | {"motor_lag": tau})
    seen, linear = [], runs.fit_linear

    def spy(dynamics, flights, names):
        seen.extend(flights)
        return linear(dynamics, flights, names)

    monkeypatch.setattr(runs, "fit_linear", spy)
    progress = []
    model = runs.train(
        setup, "linear", runs_dir=tmp_path, config=SMALL, on_progress=progress.append
    )
    assert model["lag"]["tau"] == pytest.approx(tau, rel=0.3)
    flights = runs.generated_flights(setup, SMALL, runs_dir=tmp_path)
    start = hover_input(make_model_dynamics(setup))
    fed = lag_filtered(flights["train"], model["lag"]["tau"], start)
    assert len(seen) == len(fed)
    assert all(np.array_equal(a.command, b.command) for a, b in zip(seen, fed, strict=True))
    assert model["metrics"] == runs.evaluate_model(setup, model, flights)
    physics, ours = model["metrics"]["free"]["physics"], model["metrics"]["free"]["model"]
    assert ours["linear"][1] < 0.5 * physics["linear"][1]
    phases = {p["phase"] for p in progress}
    assert {"flights", "lag", "linear"} <= phases
    with pytest.raises(runs.Stopped):
        runs.train(
            setup, "linear", runs_dir=tmp_path, config=SMALL, force=True, should_stop=lambda: True
        )


def test_known_form_features_recover_a_quadratic_thrust(tmp_path):
    """Least squares on (V u)^2, as in experiments/known_form.py, with the voltage of the sample."""
    names = QUADROTOR_INPUTS + [f"Vusq{i}" for i in range(4)]
    truth = np.zeros((6, len(names)))
    truth[2, -4:] = 0.01
    residual_of = residual_function(
        {"inputs": names, "linear": {"A": truth.tolist(), "b": [0.0] * 6}, "nets": []}, 15.0
    )
    x, u = np.zeros(13), np.array([0.4, 0.5, 0.6, 0.7])
    x[6] = 1
    assert residual_of(x, u)[2] == pytest.approx(0.01 * (15.0 * u @ (15.0 * u)))
    with pytest.raises(ValueError, match="voltage"):
        residual.features(names, x, u)
    flights = runs.generated_flights(QUADROTOR, SMALL, runs_dir=tmp_path)
    errors = []
    for inputs in (QUADROTOR_INPUTS, names):
        model = {
            "inputs": inputs,
            "linear": residual.fit_linear(DYNAMICS, flights["train"], inputs),
            "nets": [],
        }
        errors.append(rollout_error(DYNAMICS, flights["free"], model)["linear"][1])
    assert errors[1] < 0.7 * errors[0]
