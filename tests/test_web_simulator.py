"""The fixed experiments of the page: no choice of the first two tabs may lack a trained model."""

import importlib.util
import json
import re
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pytest

from knode import runs
from knode_drone.setup import EXPERIMENTS, PRESETS, key

ROOT = Path(__file__).parents[1]
spec = importlib.util.spec_from_file_location("web_build", ROOT / "web" / "build.py")
web_build = importlib.util.module_from_spec(spec)
spec.loader.exec_module(web_build)
DATA = web_build.lab_data()
KINDS = ("linear", "linear+network", "paper")
needs_node = pytest.mark.skipif(shutil.which("node") is None, reason="node is not installed")


def models(name, noise):
    wanted = key(PRESETS[name])
    found = [m for m in DATA["models"] if m["key"] == wanted and m["data"]["noise"] == noise]
    return {m["model"]: m for m in found}


def node(code: str, value) -> dict:
    out = subprocess.run(
        ["node", "-e", code], input=json.dumps(value), capture_output=True, text=True, check=True,
        cwd=ROOT,
    )  # fmt: skip
    return json.loads(out.stdout)


def test_the_first_experiment_is_the_one_with_large_errors():
    assert [e["id"] for e in DATA["experiments"]] == list(EXPERIMENTS)
    assert DATA["experiments"][0]["id"] == "wrong-parameters"
    ours, paper = (PRESETS[n].errors for n in ("wrong-parameters", "MG-1"))
    assert all(abs(ours[k]) >= abs(paper[k]) for k in paper)


@pytest.mark.parametrize("noise", [0, 1])
@pytest.mark.parametrize("name", EXPERIMENTS)
def test_every_experiment_has_every_model(name, noise):
    found = models(name, noise)
    assert set(KINDS) <= set(found)
    platform = PRESETS[name].platform
    physics = [found[k]["metrics"]["free"]["physics"] for k in KINDS]
    assert physics[0] == physics[1] == physics[2]  # scored on the same flights
    for kind in KINDS:
        m = found[kind]
        assert m["version"] == runs.CACHE_VERSION[platform] and m["seed"] == 0
        assert m["metrics"]["observer"]["gain"] == runs.GAINS[noise]
        # What the page says of every fixed experiment: better than the physics at 2 s, and better
        # than the classical observer with and without pushes.
        free, observer = m["metrics"]["free"], m["metrics"]["observer"]
        assert free["model"]["position"][-1] < free["physics"]["position"][-1]
        for split in ("free", "wrench"):
            assert observer[split]["model"]["force"] < observer[split]["physics"]["force"]


@needs_node
def test_facts_describe_the_setup():
    code = (
        "const Lab = require('./web/lab.js');"
        "const [params, setup] = JSON.parse(require('fs').readFileSync(0));"
        "console.log(JSON.stringify(Lab.facts(params, setup)));"
    )
    params = DATA["hexarotor"]["params"]
    wrong = node(code, [params, PRESETS["wrong-parameters"].to_dict()])
    assert wrong["missing"] == [] and len(wrong["wrong"]) == 6
    assert wrong["wrong"][0] == "Mass: the model believes 2.39 kg, the truth is 2.81 kg"
    load = node(code, [params, PRESETS["unknown-load"].to_dict()])
    assert load["wrong"] == [] and len(load["missing"]) == 3
    assert "Load: the real drone carries 0.4 kg more" in load["missing"]
    assert node(code, [params, PRESETS["perfect"].to_dict()]) == {"wrong": [], "missing": []}


@needs_node
def test_a_free_run_starts_together_and_freezes_after_two_seconds():
    code = """
      const Lab = require('./web/lab.js'), {hexarotor: d, experiment, model} = JSON.parse(require('fs').readFileSync(0));
      const options = {params: d.params, gains: d.gains, altitude: d.altitude, axes: d.maneuvers.circle,
                       setup: experiment.setup, models: {learned: model, linear: model}};
      const run = Lab.createRun(options), start = run.ghosts.map((g) => g.state);
      const same = start.every((s) => JSON.stringify(s) === JSON.stringify(run.real.state));
      while (!run.stopped) run.step();
      const t = run.t, path = Lab.preview(options);
      run.step();
      console.log(JSON.stringify({same, t, still: run.t === t, why: run.stopped.why, numbers: run.numbers(),
        gaps: run.gaps.length, last: run.gaps.at(-1), end: path.physics.at(-1), ghost: run.ghosts[0].state.slice(0, 3)}));
    """  # noqa: E501
    model = models("wrong-parameters", 0)["linear"]
    case = {"hexarotor": DATA["hexarotor"], "experiment": DATA["experiments"][0], "model": model}
    run = node(code, case)
    assert run["same"] and run["still"] and run["why"] == "done"
    assert run["t"] == pytest.approx(2.0)
    assert run["numbers"]["physics"]["dist"] > 1 > 100 * run["numbers"]["learned"]["dist"]
    assert run["last"]["physics"] == run["numbers"]["physics"]["dist"]
    assert run["end"] == run["ghost"]  # the preview of the camera is the run itself


@needs_node
def test_a_wrong_mass_scales_the_estimated_push():
    """The limit stated in the wrench tab: the estimate is the push times believed / real mass."""
    code = """
      const Lab = require('./web/lab.js'), cases = JSON.parse(require('fs').readFileSync(0));
      console.log(JSON.stringify(cases.map(({d, setup, model}) => {
        const run = Lab.createRun({params: d.params, gains: d.gains, altitude: d.altitude, axes: d.maneuvers.hover,
                                   setup, test: 'wrench', models: {learned: model}});
        while (run.t < 2) run.step();
        run.pushNow({duration: 1.5, wrench: [4, 0, 0, 0, 0, 0]});
        while (run.t < 3) run.step();
        return [run.ghosts.length, run.estimates.learned[0]];
      })));
    """  # noqa: E501
    names = ("wrong-parameters", "unknown-load", "MG-1")
    cases = [
        {"d": DATA["hexarotor"], "setup": PRESETS[n].to_dict(), "model": models(n, 0)["linear"]}
        for n in names
    ]
    mass = DATA["hexarotor"]["params"]["mass"]
    for name, (ghosts, estimate) in zip(names, node(code, cases), strict=True):
        setup = PRESETS[name]
        believed = mass * (1 + setup.errors.get("mass", 0))
        real = mass + setup.effect("payload")
        assert ghosts == 0  # no predictions in this test
        assert estimate == pytest.approx(4 * believed / real, rel=0.01)


@needs_node
def test_the_notes_of_the_last_screen_describe_its_flight():
    """Screen 14 of the explanation: the numbers in its notes, against the flight it shows."""
    film = (ROOT / "web/explainer/flights.js").read_text()
    quiet, pushed, push = re.search(
        r"QUIET = ([\d.]+), PUSHED = ([\d.]+), PUSH = \[(\d+), 0, 0\]", film
    ).groups()
    code = """
      const Lab = require('./web/lab.js'), {d, setup, models, quiet, end, push} = JSON.parse(require('fs').readFileSync(0));
      const run = Lab.createRun({params: d.params, gains: d.gains, altitude: d.altitude, axes: d.maneuvers.hover,
                                 setup, test: 'wrench', gain: 100, models});
      const until = (t) => { while (run.t < t - 1e-9) run.step(); return structuredClone(run.estimates); };
      const before = until(quiet);
      for (let t = quiet; t < end; t += 0.9) run.pushNow({start: t, duration: 1.2, wrench: [push, 0, 0, 0, 0, 0]});
      console.log(JSON.stringify([before, until(end)]));
    """  # noqa: E501
    trained, setup = models("wrong-parameters", 0), PRESETS["wrong-parameters"]
    case = {"d": DATA["hexarotor"], "setup": setup.to_dict(), "push": float(push)}
    case |= {"quiet": float(quiet), "end": float(quiet) + float(pushed)}
    case["models"] = {"learned": trained["paper"], "linear": trained["linear"]}
    before, after = node(code, case)
    html = (ROOT / "web/explainer/dist/explainer.html").read_text()
    notes = html[html.index('<section id="wrench"') :]

    assert np.linalg.norm(before["learned"][:3]) < 0.05
    phantom, params = np.linalg.norm(before["physics"][:3]), DATA["hexarotor"]["params"]
    weight = -setup.errors["mass"] * params["mass"] * 9.81
    assert f"For {quiet} s nobody pushes, and MO reports a force of {phantom:.1f} N" in notes
    assert f"The wrong mass alone would make it {weight:.1f} N" in notes
    assert f"takes {weight - phantom:.1f} N away" in notes
    assert f"somebody pushes with {push} N along x" in notes
    # Hovering, the drone stays level: the third component is the vertical one.
    assert f"also adds {after['learned'][2]:.1f} N upwards" in notes
    assert abs(after["linear"][2]) < 0.05
