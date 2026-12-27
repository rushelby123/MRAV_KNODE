import json

import numpy as np
import pytest
import torch

from knode import runs
from knode.residual import (
    INPUTS,
    Stage,
    _whitening,
    features,
    fit_linear,
    fit_network,
    observer_error,
    predict,
    residual_function,
    rollout_error,
)
from knode_drone.hexarotor import HexaParams
from knode_drone.observer import observe
from knode_drone.platforms import make_model_dynamics
from knode_drone.rotations import quat_to_matrix
from knode_drone.setup import PRESETS
from knode_drone.simulate import Flight

SMALL = runs.Config(
    seconds=3.0,
    train_random=3,
    validation_random=1,
    test_random=1,
    wrench_random=1,
    named=False,
    stages=(Stage(0, 40, 64, check_every=10), Stage(25, 4, 16)),
)
DYNAMICS = make_model_dynamics(PRESETS["MG-1"])


def known_residual():
    """A linear residual of realistic size on every input the models read."""
    rng = np.random.default_rng(0)
    a = rng.normal(size=(6, len(INPUTS))) * np.repeat([0.05, 0.5, 0.2], [6, 3, 3])
    a[3:] *= 0.1
    return a, rng.normal(size=6) * np.repeat([0.5, 0.05], 3)


def synthetic_flights(count, seed, steps=250):
    """The physics model plus the known residual, with random thrusts, velocities and rates."""
    rng = np.random.default_rng(seed)
    a, b = known_residual()
    residual = residual_function(
        {"inputs": INPUTS, "linear": {"A": a.tolist(), "b": b.tolist()}, "nets": []}
    )
    flights = []
    for _ in range(count):
        x = np.zeros(13)
        x[3:6], x[10:13] = rng.uniform(-1, 1, 3), rng.uniform(-1, 1, 3)
        q = np.array([1.0, *rng.uniform(-0.2, 0.2, 3)])
        x[6:10] = q / np.linalg.norm(q)
        u = HexaParams().hover_thrust + rng.uniform(-0.3, 0.3, (steps, 6))
        u = u + rng.uniform(-0.05, 0.05, (steps // 25, 6)).repeat(25, 0)
        states = [x]
        for k in range(steps - 1):
            states.append(DYNAMICS.step(states[-1], u[k], None, residual))
        zero = np.zeros(steps)
        flights.append(
            Flight(zero, np.array(states), u, zero, zero, u, np.zeros((steps, 6))),
        )
    return flights


@pytest.fixture(scope="module")
def synthetic():
    return synthetic_flights(6, 1), synthetic_flights(2, 2)


def test_synthetic_attitude_is_not_trivial(synthetic):
    assert abs(quat_to_matrix(synthetic[0][0].state[-1, 6:10])[2, 0]) > 0.01


def test_linear_fit_recovers_a_known_residual(synthetic):
    a, b = known_residual()
    fit = fit_linear(DYNAMICS, synthetic[0])
    assert np.abs(np.array(fit["A"]) - a).max() < 2e-3
    assert np.abs(np.array(fit["b"]) - b).max() < 1e-2


def test_hybrid_is_never_worse_than_its_linear_start(synthetic):
    """A learning rate far too high only makes things worse: the linear start must survive."""
    train, validation = synthetic
    linear = fit_linear(DYNAMICS, train)
    nets, info = fit_network(
        DYNAMICS, train, validation, linear,
        stages=(
            Stage(0, 30, 64, lr=0.3, check_every=10),
            Stage(1, 30, 64, lr=0.3, check_every=10),
            Stage(25, 5, 16, lr=0.3, check_every=10),
        ),
    )  # fmt: skip
    assert info["iterations"] == 65
    assert info["best"] == info["start"]
    z = features(INPUTS, validation[0].state, validation[0].command)
    hybrid = predict({"linear": linear, "nets": nets}, z)
    assert np.array_equal(hybrid, predict({"linear": linear, "nets": []}, z))


def test_early_stopping(synthetic):
    train, validation = synthetic
    linear = fit_linear(DYNAMICS, train)
    seen = []
    _, info = fit_network(
        DYNAMICS, train, validation, linear,
        stages=(Stage(1, 500, 64, lr=0.3, check_every=10, patience=2),),
        on_progress=seen.append,
    )  # fmt: skip
    assert info["iterations"] == 20
    assert seen[-1]["step"] == 20 and seen[-1]["steps"] == 500


def test_network_alone_learns(synthetic):
    train, validation = synthetic
    nets, info = fit_network(
        DYNAMICS, train, validation, None,
        stages=(Stage(0, 3000, 64, lr=3e-3, patience=None, check_every=50),),
    )  # fmt: skip
    assert info["start"] == pytest.approx(info["physics"])
    assert info["best"] < 0.5 * info["start"]
    model = {"inputs": INPUTS, "linear": None, "nets": nets}
    before = rollout_error(DYNAMICS, validation, None, [0.2])
    after = rollout_error(DYNAMICS, validation, model, [0.2])
    assert after["linear"][0] < before["linear"][0]


def test_whitening_makes_the_inputs_uncorrelated():
    rng = np.random.default_rng(0)
    together = rng.normal(size=(4000, 1))
    z = np.concatenate([together + 0.01 * rng.normal(size=(4000, 3)), np.zeros((4000, 1))], 1)
    white = z @ _whitening(z).T
    size = np.sqrt((white**2).mean(0))
    assert np.allclose(np.sort(size), [0, 1, 1, 1])  # the constant input is dropped
    used = white[:, size > 0.5]
    assert np.allclose(used.T @ used / len(used), np.eye(3), atol=1e-9)


def test_the_paper_network_learns_the_wrong_parameters(tmp_path):
    """In flight the thrusts move together, and their small differences are what turns the drone.

    Without uncorrelated inputs the network misses them: this is why, until version 1 of the lab
    models, it did not improve the physics model of MG-1. Here that gives 0.96 to 1.
    """
    flights = runs.generated_flights(PRESETS["MG-1"], SMALL, runs_dir=tmp_path)
    stages = (Stage(0, 1500, 256, lr=3e-3, patience=None, check_every=250), Stage(25, 0, 64))
    _, info = fit_network(DYNAMICS, flights["train"], flights["validation"], stages=stages)
    assert info["best"] < 0.05 * info["physics"]


def test_observer_error(synthetic):
    """The MO reads the residual as a push; the NeMO that knows it reads nothing."""
    a, b = known_residual()
    known = {"inputs": INPUTS, "linear": {"A": a.tolist(), "b": b.tolist()}, "nets": []}
    flights = synthetic[0]
    mo = observer_error(DYNAMICS, flights, skip=50)
    nemo = observer_error(DYNAMICS, flights, known, skip=50)
    assert mo["force"] > 0.3 and mo["torque"] > 0.03
    assert nemo["force"] < 1e-9 and nemo["torque"] < 1e-9
    # Together or one at a time, the flights give the same estimates.
    alone = [observe(DYNAMICS, f.state, f.command, residual=residual_function(known, None))
             for f in flights]  # fmt: skip
    states, commands = (np.stack([getattr(f, k) for f in flights], 1) for k in ("state", "command"))
    together = observe(DYNAMICS, states, commands, residual=residual_function(known, None))
    assert np.allclose(np.stack(alone, 1), together, atol=1e-12)
    # Without its mean over some samples: what is left is the part that changes.
    error = np.stack([observe(DYNAMICS, f.state, f.command) for f in flights], 1)[:, :, :3]
    left = np.sqrt(((error - error[50:100].mean(0))[50:] ** 2).sum(-1).mean())
    tared = observer_error(DYNAMICS, flights, skip=50, tare=slice(50, 100))
    assert tared["force"] == pytest.approx(left) and left < mo["force"]
    # Flights of different lengths are scored too, sample by sample.
    short = Flight(*(getattr(flights[1], k)[:120] for k in Flight.__dataclass_fields__))
    mixed = observer_error(DYNAMICS, [flights[0], short], skip=50)["force"]
    parts = [observer_error(DYNAMICS, [f], skip=50)["force"] for f in (flights[0], short)]
    assert mixed == pytest.approx(np.sqrt((200 * parts[0] ** 2 + 70 * parts[1] ** 2) / 270))


def test_export_round_trips(tmp_path):
    exported = runs.train(PRESETS["MGD"], "linear+network", runs_dir=tmp_path, config=SMALL)
    path = tmp_path / exported["hash"] / "model.json"
    loaded = json.loads(path.read_text())
    assert loaded == exported
    assert loaded["format"] == 1 and loaded["lag"] is None and len(loaded["nets"]) == 2
    # The file alone gives the published metrics again.
    flights = runs.generated_flights(PRESETS["MGD"], SMALL, runs_dir=tmp_path)
    again = runs.evaluate_model(PRESETS["MGD"], loaded, flights)
    for split in ("free", "wrench"):
        for who in ("physics", "model"):
            for part in ("position", "linear", "angular"):
                assert again[split][who][part] == pytest.approx(loaded["metrics"][split][who][part])
            for part in ("force", "torque"):
                stored = loaded["metrics"]["observer"][split][who][part]
                assert again["observer"][split][who][part] == pytest.approx(stored)
    # NumPy and PyTorch evaluate it the same way.
    z = np.random.default_rng(0).normal(size=(5, len(INPUTS)))
    assert np.allclose(predict(loaded, z), predict(loaded, torch.tensor(z)).numpy(), atol=1e-6)


def test_cache_returns_the_same_result(tmp_path, monkeypatch):
    first = runs.train(PRESETS["M"], "linear", runs_dir=tmp_path, config=SMALL)

    def forbidden(*args, **kwargs):
        raise AssertionError("trained again")

    monkeypatch.setattr(runs, "fit_linear", forbidden)
    assert runs.train(PRESETS["M"], "linear", runs_dir=tmp_path, config=SMALL) == first
    with pytest.raises(AssertionError, match="trained again"):
        runs.train(PRESETS["G"], "linear", runs_dir=tmp_path, config=SMALL)


def test_stop_keeps_the_best_weights(tmp_path):
    long = runs.Config(
        **{**SMALL.__dict__, "stages": (Stage(1, 10_000, 64, decay=False, check_every=1000),)}
    )
    calls, progress = [], []
    runs.generated_flights(PRESETS["MGD"], long, runs_dir=tmp_path)  # no calls to stop

    def stop():
        calls.append(None)
        return len(calls) > 60

    stopped = runs.train(
        PRESETS["MGD"], "paper", on_progress=progress.append, should_stop=stop,
        runs_dir=tmp_path, config=long,
    )  # fmt: skip
    assert stopped["stopped"] and stopped["validation"]["iterations"] == 60
    # No check had happened before the stop: the weights reached by then are kept.
    assert stopped["validation"]["best"] < 0.9 * stopped["validation"]["start"]
    assert set(progress[-1]) == {"phase", "step", "steps", "loss", "physics_loss", "elapsed"}
    assert progress[-1]["step"] == 60
    # A stopped run is not a cache hit.
    short = runs.Config(**{**SMALL.__dict__, "stages": (Stage(1, 5, 64),)})
    assert "stopped" not in runs.train(PRESETS["MGD"], "paper", runs_dir=tmp_path, config=short)


def test_no_test_flight_reaches_training(tmp_path, monkeypatch):
    seen = []
    linear, network = runs.fit_linear, runs.fit_network

    def spy_linear(dynamics, flights, *args):
        seen.extend(flights)
        return linear(dynamics, flights, *args)

    def spy_network(dynamics, train, validation, *args, **kwargs):
        seen.extend([*train, *validation])
        return network(dynamics, train, validation, *args, **kwargs)

    monkeypatch.setattr(runs, "fit_linear", spy_linear)
    monkeypatch.setattr(runs, "fit_network", spy_network)
    runs.train(PRESETS["D"], "linear+network", runs_dir=tmp_path, config=SMALL)
    flights = runs.generated_flights(PRESETS["D"], SMALL, runs_dir=tmp_path)
    tests = flights["free"] + flights["wrench"]
    assert len(seen) == 3 + 3 + 1 and len(tests) == 2
    for flight in seen:
        for other in tests:
            assert not np.array_equal(flight.command, other.command)
        assert not flight.wrench.any()


def test_redrawn_flights_share_no_seed():
    """A flight the drone cannot do is drawn again: never as another flight, or in another split."""
    first = [f + 10_000 * data for data in range(3) for f in runs.SEEDS.values()]
    pushed = [name == "wrench" for _ in range(3) for name in runs.SEEDS]
    draws = [
        runs._draw(seed + i, attempt, push)
        for seed, push in zip(first, pushed, strict=True)
        for i in range(100)
        for attempt in range(runs.ATTEMPTS)
    ]
    assert len(draws) == len(set(draws))


def test_splits_share_no_seed_and_no_maneuver():
    config = runs.Config()
    plans = {split: runs.plan(split, config) for split in runs.SEEDS}
    seeds = [seed for items in plans.values() for _, seed, _ in items]
    assert len(seeds) == len(set(seeds))
    named = {
        split: [m for m, _, _ in items if not isinstance(m, str)] for split, items in plans.items()
    }
    for test in named["free"] + named["wrench"]:
        if np.any(np.array(test)[:, 0]):  # hover has no parameters
            assert test not in named["train"]


def test_flights_stay_inside_the_thrust_limits(tmp_path):
    flights = runs.generated_flights(PRESETS["D"], SMALL, runs_dir=tmp_path)
    low, high = runs.thrust_range(flights)
    assert 0 <= low and high <= HexaParams().max_thrust
    # The errors of the model do not change the flights, so presets share them.
    runs.generated_flights(PRESETS["MGD"], SMALL, runs_dir=tmp_path)
    assert len(list((tmp_path / "flights").iterdir())) == 1
    assert flights["wrench"][0].wrench.any() and not flights["free"][0].wrench.any()


def test_noise_changes_only_the_state():
    flights = synthetic_flights(1, 3, steps=50)
    noisy = runs.add_noise(flights, 0)[0]
    assert np.array_equal(noisy.command, flights[0].command)
    assert 0.02 < (noisy.state[:, 3] - flights[0].state[:, 3]).std() < 0.04
    assert np.allclose(np.linalg.norm(noisy.state[:, 6:10], axis=1), 1)


def test_stop_while_generating_and_while_scoring(tmp_path):
    with pytest.raises(runs.Stopped):
        runs.train(
            PRESETS["M"], "linear", should_stop=lambda: True, runs_dir=tmp_path, config=SMALL
        )
    assert not list(tmp_path.glob("*/model.json"))
    full = runs.train(PRESETS["M"], "linear", runs_dir=tmp_path, config=SMALL)
    # With the flights cached, the stop arrives at the scoring: coarser scores, model saved.
    quick = runs.train(
        PRESETS["M"], "linear", should_stop=lambda: True, runs_dir=tmp_path, config=SMALL,
        force=True,
    )  # fmt: skip
    assert quick["stopped"] and quick["linear"] == full["linear"]
    assert quick["metrics"]["free"] != full["metrics"]["free"]
    assert (tmp_path / quick["hash"] / "model.json").exists()


def test_noise_reaches_training_and_scoring(tmp_path, monkeypatch):
    """Noisy tables would silently repeat the clean ones if either noise went missing."""
    fitted, scored = [], []
    linear, rollout = runs.fit_linear, runs.rollout_error

    def spy_linear(dynamics, flights, *args):
        fitted.append(flights)
        return linear(dynamics, flights, *args)

    def spy_rollout(dynamics, flights, residual, measured=None, every=20):
        scored.append((flights, measured))
        return rollout(dynamics, flights, residual, measured=measured, every=every)

    monkeypatch.setattr(runs, "fit_linear", spy_linear)
    monkeypatch.setattr(runs, "rollout_error", spy_rollout)
    clean = runs.generated_flights(PRESETS["MG-1"], SMALL, runs_dir=tmp_path)
    for noise in (0, 1):
        runs.train(PRESETS["MG-1"], "linear", data={"noise": noise}, runs_dir=tmp_path,
                   config=SMALL)  # fmt: skip
    assert np.array_equal(fitted[0][0].state, clean["train"][0].state)
    assert (fitted[1][0].state[:, 3] - clean["train"][0].state[:, 3]).std() > 0.02
    assert [measured is None for _, measured in scored] == [True] * 4 + [False] * 4
    for flights, measured in scored[4:]:
        assert (measured[0].state[:, 3] - flights[0].state[:, 3]).std() > 0.02
        assert any(np.array_equal(flights[0].state, clean[s][0].state) for s in ("free", "wrench"))


def test_the_video_shows_the_push_it_declares():
    import importlib.util
    from pathlib import Path

    path = Path(__file__).parents[1] / "web" / "scene" / "runs.py"
    spec = importlib.util.spec_from_file_location("scene_runs", path)
    scene = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(scene)
    data = scene.run("eight", scene.HORIZON, scene.PUSHES)
    wrench = {k: np.array(d["wrench"])[:, 1:] for k, d in data["drones"].items()}
    assert data["dt"] == 0.004 and len(wrench["real"]) == round(scene.SECONDS / 0.004)
    assert np.linalg.norm(wrench["real"][:, :3], axis=1).max() == pytest.approx(3.0, abs=0.01)

    def rmse(name, part):
        return np.sqrt(((wrench[name] - wrench["real"])[:, part] ** 2).sum(1).mean())

    force, torque = slice(0, 3), slice(3, 6)
    # The numbers of the README.
    assert [rmse("physics", force), rmse("learned", force)] == pytest.approx(
        [0.543, 0.057], rel=0.03
    )
    assert [rmse("physics", torque), rmse("learned", torque)] == pytest.approx(
        [0.092, 0.012], rel=0.05
    )
