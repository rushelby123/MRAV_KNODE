"""The fixed experiments of the page: no choice of the first two tabs may lack a trained model."""

import functools
import importlib.util
import json
import re
import shutil
import subprocess
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from knode import runs
from knode_drone.setup import EXPERIMENTS, PRESETS, Setup, key

ROOT = Path(__file__).parents[1]


def script(path):
    """A script of the repository, as a module."""
    spec = importlib.util.spec_from_file_location(Path(path).stem, ROOT / path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


DATA = script("web/build.py").lab_data()
export_models = script("experiments/export_models.py")
range_of_training = script("experiments/talk.py").range_of_training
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
        used = m["metrics"]["observer"]
        assert used["gain"] == (runs.NOISY_GAIN["model"] if noise else runs.GAIN)
        assert used.get("gain_physics") == (runs.NOISY_GAIN["physics"] if noise else None)
        # What the page says of every fixed experiment: better than the physics at 2 s, and better
        # than the classical observer with and without pushes.
        free, observer = m["metrics"]["free"], m["metrics"]["observer"]
        assert free["model"]["position"][-1] < free["physics"]["position"][-1]
        for split in ("free", "wrench"):
            assert observer[split]["model"]["force"] < observer[split]["physics"]["force"]


def test_the_tables_are_those_of_the_results():
    """results/lab.md is written from lab.json: if this fails, export_models.py --tables."""
    lab = json.loads((ROOT / "results" / "lab.json").read_text())
    text = (ROOT / "results" / "lab.md").read_text()
    assert "\n".join(export_models.fixed_experiments(lab)) in text


@pytest.mark.parametrize("name", EXPERIMENTS)
def test_nemo_beats_the_classical_observer_set_to_zero_before_the_push(name):
    """The fair comparison: an observer can be tared when nobody pushes. NOTES.md: 4 to 7 times."""
    lab = json.loads((ROOT / "results" / "lab.json").read_text())
    clean, noisy = lab["references"][name]
    for kind in ("paper", "linear+network"):
        nemo = models(name, 0)[kind]["metrics"]["observer"]["wrench"]
        assert nemo["physics"]["force"] > clean["wrench"]["zeroed"]["force"]
        ratio = clean["wrench"]["zeroed"]["force"] / nemo["model"]["force"]
        assert 3.5 < ratio < 9
    # With noise the page gives the error of an observer that always says zero, next to the NeMO's.
    shown = next(e["push"] for e in DATA["experiments"] if e["id"] == name)
    assert shown == clean["wrench"]["zero"]["force"] == noisy["wrench"]["zero"]["force"]
    for kind in KINDS:
        nemo = models(name, 1)[kind]["metrics"]["observer"]["wrench"]["model"]["force"]
        assert nemo < shown, kind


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
def test_a_wrong_mass_scales_the_push_that_nemo_reads():
    """The limit stated in the wrench tab: believed over real mass, for the NeMO only. The rotors of
    the physics model are wrong too, so the MO reads another share of the push."""
    code = """
      const Lab = require('./web/lab.js'), cases = JSON.parse(require('fs').readFileSync(0));
      console.log(JSON.stringify(cases.map(({d, setup, model}) => {
        const run = Lab.createRun({params: d.params, gains: d.gains, altitude: d.altitude, axes: d.maneuvers.hover,
                                   setup, test: 'wrench', models: {learned: model}});
        const x = () => [run.estimates.learned[0], run.estimates.physics[0]];
        while (run.t < 2) run.step();
        const before = x();
        for (let t = 2; t < 5; t += 0.9) run.pushNow({start: t, duration: 1.2, wrench: [4, 0, 0, 0, 0, 0]});
        while (run.t < 5) run.step();
        return [run.ghosts.length, ...x().map((v, i) => (v - before[i]) / 4)];
      })));
    """  # noqa: E501
    names = ("wrong-parameters", "unknown-load", "MG-1")
    cases = [
        {"d": DATA["hexarotor"], "setup": PRESETS[n].to_dict(), "model": models(n, 0)["linear"]}
        for n in names
    ]
    mass = DATA["hexarotor"]["params"]["mass"]
    for name, (ghosts, nemo, mo) in zip(names, node(code, cases), strict=True):
        setup = PRESETS[name]
        believed = mass * (1 + setup.errors.get("mass", 0))
        real = mass + setup.effect("payload")
        assert ghosts == 0  # no predictions in this test
        assert nemo == pytest.approx(believed / real, rel=0.01)
        assert mo > 1.03


@needs_node
def test_the_noisy_sensors_of_the_page_are_those_of_python():
    """Same size of the errors on every value of the state, and nothing on average."""
    code = """
      const Lab = require('./web/lab.js'), draw = Lab.normal(5);
      const {noise, state} = JSON.parse(require('fs').readFileSync(0));
      const seen = Array.from({length: 20000}, () => Lab.sensed(state, noise, draw));
      console.log(JSON.stringify(seen));
    """
    state = np.array([1.0, 2, 3, 0.1, 0.2, 0.3, 0.8, 0.0, 0.6, 0.0, 0.1, 0.2, 0.3])
    page = np.array(node(code, {"noise": DATA["noise"], "state": state.tolist()}))
    zeros = np.zeros(len(page))
    flight = runs.Flight(zeros, np.tile(state, (len(page), 1)), *[zeros] * 5)
    (python,) = runs.add_noise([flight], 0)
    assert page.std(0) == pytest.approx(python.state.std(0), rel=0.03)
    assert np.abs(page.mean(0) - state) == pytest.approx(0, abs=0.03 * runs.NOISE.max())


@needs_node
@pytest.mark.parametrize("name", EXPERIMENTS)
def test_the_noise_reaches_the_observers(name):
    """Nobody pushes, so what NeMO reads is its error. With the noisy sensors of the page it is that
    of the test flights flown in Python, and without them it nearly vanishes."""
    code = """
      const Lab = require('./web/lab.js');
      const {d, setup, noisy, clean, gain, noise} = JSON.parse(require('fs').readFileSync(0));
      const error = (model, noise) => {
        const run = Lab.createRun({params: d.params, gains: d.gains, altitude: d.altitude, setup,
                                   axes: d.maneuvers.circle, test: 'wrench', gain, noise,
                                   models: {learned: model}});
        while (run.t < 20) run.step();
        return run.errors().learned.force;
      };
      console.log(JSON.stringify([error(noisy, {...noise, seed: 1}), error(clean, null)]));
    """
    setup, model = PRESETS[name], models(name, 1)["paper"]
    case = {"d": DATA[setup.platform], "setup": setup.to_dict(), "noise": DATA["noise"]}
    case |= {"noisy": model, "clean": models(name, 0)["paper"], "gain": DATA["gains"]["noisy"]}
    noisy, clean = node(code, case)
    stored = model["metrics"]["observer"]
    assert stored["gain"] == DATA["gains"]["noisy"]["learned"]
    assert noisy == pytest.approx(stored["free"]["model"]["force"], rel=0.15)
    assert clean < 0.4 * noisy


FREE_RUN = """
  const Lab = require('./web/lab.js'), {rig, setup, models, maneuvers} = JSON.parse(require('fs').readFileSync(0));
  console.log(JSON.stringify(maneuvers.map((name) => {
    const run = Lab.createRun({params: rig.params, gains: rig.gains, altitude: rig.altitude, axes: rig.maneuvers[name],
                               setup, test: 'free', models});
    const state = [], command = [], voltage = [];
    while (!run.stopped) {
      state.push(run.real.state.slice());
      voltage.push(run.real.voltage ?? null);
      run.step();
      command.push(run.command.slice());
    }
    const n = run.numbers();
    return {name, state, command, voltage, physics: n.physics.dist, network: n.learned.dist, linear: n.linear.dist};
  })));
"""  # noqa: E501


def free_runs(name, charge=None):
    """The free runs of the page, one per maneuver, with the network and the linear fit."""
    trained, setup = models(name, 0), PRESETS[name].to_dict()
    if charge:
        setup["effects"]["battery"] = charge
    rig = DATA[setup["platform"]]
    case = {"rig": rig, "setup": setup, "maneuvers": list(rig["maneuvers"])}
    case["models"] = {"learned": trained["paper"], "linear": trained["linear"]}
    return node(FREE_RUN, case)


@needs_node
@pytest.mark.parametrize("charge", [0.3, 0.4, 0.5, 0.7, 1.0])
def test_who_wins_on_the_battery(charge):
    """What the page says: the network is ahead of the linear fit, not in the aggressive maneuver
    with half of the charge or less."""
    for run in free_runs("quadrotor-battery", charge):
        behind = run["name"] == "aggressive" and charge <= 0.5
        assert (run["network"] > run["linear"]) == behind, run["name"]


@functools.lru_cache
def training_flights(drone: str):
    """The published ones, flown again: the errors of the model do not change them."""
    drone, config = runs.identity(Setup.from_dict(json.loads(drone))), runs.Config()
    plan = runs.plan("train", config, platform=drone.platform)
    return runs._fly_all([(drone, *item, config.seconds) for item in plan], runs.FLIGHT_PROCESSES)


@needs_node
@pytest.mark.parametrize("name", EXPERIMENTS)
def test_only_the_aggressive_maneuver_goes_beyond_the_training_flights(name):
    """The page warns that the learned models extrapolate there, and nowhere else."""
    setup, model = PRESETS[name], models(name, 0)["paper"]
    drone = json.dumps(Setup(setup.platform, effects=setup.effects).to_dict())
    usual = range_of_training(model, training_flights(drone))
    for run in free_runs(name, 0.7 if setup.effect("battery") else None):
        volts = None if run["voltage"][0] is None else np.array(run["voltage"])
        seen = SimpleNamespace(
            state=np.array(run["state"]), command=np.array(run["command"]), voltage=volts
        )
        outside = 1 - usual(seen).mean()
        assert (outside > 0.2) if run["name"] == "aggressive" else (outside == 0), run["name"]
    page = (ROOT / "web" / "app.js").read_text()
    assert '$("beyond").hidden = config.maneuver[config.tab] !== "aggressive"' in page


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
