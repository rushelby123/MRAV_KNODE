"""experiments/noise_gain.py: its flights are new, and its files follow from each other."""

import importlib.util
import json
from pathlib import Path

import numpy as np
import pytest

from knode import runs

ROOT = Path(__file__).parents[1]


def load(name):
    spec = importlib.util.spec_from_file_location(name, ROOT / "experiments" / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


study = load("noise_gain")


@pytest.fixture(scope="module")
def data():
    return json.loads(study.OUT.read_text())


def draws(config, seeds, splits=("wrench",)):
    return {
        runs._draw(seed, attempt, pushed)
        for data_seed in seeds
        for split in splits
        for _, seed, pushed in runs.plan(split, config, data_seed)
        for attempt in range(runs.ATTEMPTS)
    }


def test_the_flights_are_new():
    validation = draws(study.VALIDATION, study.VALIDATION_SEEDS)
    test = draws(study.TEST, study.TEST_SEEDS)
    others = draws(runs.Config(), [0], tuple(runs.SEEDS))
    others |= draws(runs.Config(), load("new_flights").DATA_SEEDS, ("free", "wrench"))
    assert not validation & test
    assert not (validation | test) & others


def test_the_gains_have_the_lowest_pooled_validation_error(data):
    for observer, gain in data["gains"].items():
        errors = np.array([of[observer] for of in data["validation"].values()])
        pooled = np.sqrt((errors**2).mean(0))
        assert pooled == pytest.approx(data["pooled"][observer], rel=1e-4)
        assert gain == data["candidates"][int(pooled.argmin())]


def test_the_code_uses_the_chosen_gains(data):
    chosen = data["gains"]
    assert runs.NOISY_GAIN == {
        "physics": chosen[study.MO],
        "model": chosen[study.NEMO],
        "zeroed": chosen[study.TARED],
    }
    assert runs.GAIN == data["noiseless"]


def test_the_markdown_follows_from_the_json(data):
    assert study.OUT.with_suffix(".md").read_text() == study.report(data)


def test_the_totals_follow_from_the_single_flights(data):
    for rows in data["test"].values():
        zero = np.array(rows[0]["per_flight"])
        for row in rows:
            each = np.array(row["per_flight"])
            assert each.size == row["flights"] == 24
            assert row["force"] == pytest.approx(np.sqrt((each**2).mean()), rel=1e-4)
            assert row["sets"] == pytest.approx(np.sqrt((each**2).mean(1)), rel=1e-4)
            assert row["below_zero"] == (each < zero).sum()


def test_a_flight_flown_again_gives_the_stored_errors(data):
    name, seed = "wrong-parameters", study.TEST_SEEDS[0]
    assert data["test_flights"][name][0][0] == 0  # the first of its set: same noise when alone
    setup = study.PRESETS[name]
    drone = runs.identity(study.Setup(setup.platform, effects=setup.effects))
    flight = study.fly((drone, *runs.plan("wrench", study.TEST, seed)[0], study.TEST.seconds))
    zero, *rows = data["test"][name]
    push = np.sqrt((flight.wrench[study.SKIP :, :3] ** 2).sum(1).mean())
    assert zero["per_flight"][0][0] == pytest.approx(push, rel=1e-4)
    noisy = runs.add_noise([flight], seed)
    # Every observer, at the gain chosen for it and at the one used before.
    assert {(r["observer"], r["gain"]) for r in rows} >= {
        (study.NETWORK, data["gains"][study.NEMO]),
        (study.MO, data["gains"][study.MO]),
    }
    for row in rows:
        found = study.error((name, row["observer"], row["gain"], [flight], noisy))
        assert row["per_flight"][0][0] == pytest.approx(found["force"], rel=1e-3), row["observer"]
