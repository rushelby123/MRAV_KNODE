"""experiments/motion_capture.py: the smoothing adds no delay, and a few flights of the first
experiment, recorded again, give the errors written in results/motion_capture.md."""

import importlib.util
import json
from pathlib import Path

import numpy as np
import pytest

from knode import runs
from knode_drone.setup import EXPERIMENTS, PRESETS, Setup

ROOT = Path(__file__).parents[1]
TABLES = (ROOT / "results/motion_capture.md").read_text()
spec = importlib.util.spec_from_file_location("mocap", ROOT / "experiments" / "motion_capture.py")
study = importlib.util.module_from_spec(spec)
spec.loader.exec_module(study)


def test_the_smoothing_follows_a_cubic_without_delay():
    t = np.arange(200) * study.DT
    value, slope = 1 - 2 * t + 3 * t**2 + 4 * t**3, -2 + 6 * t + 12 * t**2
    inside = slice(study.HALF, -study.HALF)
    assert study.smooth(value[:, None], study.VALUE)[:, 0] == pytest.approx(value[inside])
    assert study.smooth(value[:, None], study.SLOPE)[:, 0] == pytest.approx(slope[inside])


def test_the_recorded_state_is_as_good_as_the_table_says():
    config = runs.Config()
    drone = runs.identity(Setup(effects=PRESETS["wrong-parameters"].effects))
    plan = runs.plan("train", config, 0, "hexarotor")[:6]
    flights = runs._fly_all([(drone, *item, config.seconds) for item in plan], 4, None, None)
    rng = np.random.default_rng(1)
    seen = [study.recorded(f, rng) for f in flights]
    cut = slice(study.HALF, -study.HALF)
    velocity, rates = study.errors_of_state(flights, seen, cut)
    row = next(line for line in TABLES.splitlines() if line.startswith("| Motion capture |"))
    written = [float(cell) for cell in row.split("|")[2:4]]
    assert [1000 * velocity, rates] == pytest.approx(written, rel=0.1)


def rows_of(tables, head):
    """The cells of a table, with the experiment repeated on every row."""
    lines = tables.split(head)[1].split("\n\n")[0].splitlines()[2:]
    rows, name = [], ""
    for line in lines:
        cells = [c.strip().strip("*") for c in line.split("|")[1:-1]]
        name = cells[0] or name
        rows.append([name, *cells[1:]])
    return rows


def check_the_tables(tables, readme):
    """Trained on the true state and on noisy sensors, the models are those of the page. The README
    quotes the third column, motion capture, which only the script can compute again."""
    titles = {title: name for name, title in EXPERIMENTS.items()}

    def shipped(title, kind, noise=""):
        path = ROOT / f"web/models/{titles[title]}.{kind}{noise}.json"
        return json.loads(path.read_text())["metrics"]

    positions, forces = {}, {}
    for title, _, label, true, cameras, _ in rows_of(tables, "| Experiment | Physics |"):
        kind = {"Linear": "linear", "Network": "paper"}[label]
        metrics = shipped(title, kind)
        two = metrics["horizons"].index(2)
        cm = 100 * metrics["free"]["model"]["position"][two]
        # The file of a model rounds its coefficients: that moves the linear fits by a micrometre.
        assert float(true) == pytest.approx(cm, rel=0.06, abs=2e-4), (title, kind)
        positions[titles[title], kind] = float(cameras)
    for title, observer, *_, clean in rows_of(tables, "| Experiment | Observer |"):
        if observer == "MO":
            force = shipped(title, "paper")["observer"]["wrench"]["physics"]["force"]
            assert float(clean) == pytest.approx(force, rel=0.06), title
        elif observer.endswith("true state"):
            force = shipped(title, "paper")["observer"]["wrench"]["model"]["force"]
            assert float(clean) == pytest.approx(force, rel=0.06), title
        elif observer.endswith("motion capture"):
            forces[titles[title]] = float(clean)

    text = " ".join(readme.split())
    first = shipped(EXPERIMENTS["wrong-parameters"], "paper")["observer"]["wrench"]["model"][
        "force"
    ]
    assert f"({forces['wrong-parameters']:.2g} N instead of {first:.2g} with the wrong" in text
    network, linear = (
        [round(v) for (name, k), v in positions.items() if k == kind and "battery" not in name]
        for kind in ("paper", "linear")
    )
    quoted = "the network is off by {} to {} cm and the linear fit by {} to {}"
    assert quoted.format(min(network), max(network), min(linear), max(linear)) in text


def test_the_tables_agree_with_the_models_and_the_readme():
    check_the_tables(TABLES, (ROOT / "README.md").read_text())
