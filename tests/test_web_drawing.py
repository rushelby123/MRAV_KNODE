"""The drawings of the page (web/explainer/drawing.js) against src/knode_drone."""

import json
import re
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pytest

from knode_drone.hexarotor import HexaParams, allocation

ROOT = Path(__file__).parents[1]
HERE = ROOT / "web" / "explainer"
STILLS = (
    "problem",
    "frames",
    "rotor",
    "allocation-tilted",
    "allocation-parallel",
    "freebody",
    "paths",
    "paths-knode",
)
TALK = json.loads((ROOT / "results" / "talk.json").read_text())
CONTENT_LABELS = json.loads((HERE / "content.json").read_text())["labels"]

needs_node = pytest.mark.skipif(shutil.which("node") is None, reason="node is not installed")

# The paper's torque per newton of thrust is c_d = 0.0203 m: c_t = c_d with c_f = 1.
PARAMS = HexaParams(c_t=0.0203, c_f=1.0)
PARALLEL = HexaParams(c_t=0.0203, c_f=1.0, tilt=0.0)

# Runs drawing.js in node, with just enough of a DOM to draw the figures.
SCRIPT = """
class Node {
  constructor(tag) { this.tag = tag; this.children = []; this.attrs = {}; this.style = {}; }
  setAttribute(k, v) { this.attrs[k] = String(v); }
  append(...n) { for (const c of n) { c.parent = this; this.children.push(c); } }
  remove() { const l = this.parent.children; l.splice(l.indexOf(this), 1); }
  get firstChild() { return this.children[0]; }
}
global.document = { createElement: (t) => new Node(t), createElementNS: (_, t) => new Node(t) };
const Lab = require(process.argv[1] + "/../../lab.js"), Drawing = require(process.argv[1]);
const math = { labels: new Proxy({}, { get: (_, k) => String(k) }) };
const stills = new Proxy({}, { get: (_, k) => String(k) });
const all = (n) => [n, ...n.children.flatMap(all)];
const read = (draw) => {
  const host = new Node("figure");
  draw(host);
  const nodes = all(host);
  return {
    widths: nodes.map((n) => n.attrs["stroke-width"]).filter(Boolean).map(Number),
    groups: nodes.map((n) => n.tag === "g" && n.attrs["data-term"]).filter(Boolean),
    aria: nodes.map((n) => n.attrs["aria-label"]).filter(Boolean).join(" "),
    words: nodes.filter((n) => n.tag === "span" && n.textContent).map((n) => n.textContent),
    labels: nodes.filter((n) => n.tag === "span").map((n) => [n.innerHTML, n.attrs["data-term"]]),
    // The paths of every term drawn at 1.5 px, as screen points. A term may have several groups.
    lines: nodes.filter((n) => n.tag === "g" && n.attrs["data-term"]).reduce((found, g) => {
      const wide = all(g).filter((n) => n.tag === "path" && n.attrs["stroke-width"] === "1.5");
      const points = wide.map((n) => n.attrs.d.slice(1).split("L").map((p) => p.split(" ")));
      found[g.attrs["data-term"]] = (found[g.attrs["data-term"]] ?? [])
        .concat(points.map((p) => p.map((q) => q.map(parseFloat))));
      return found;
    }, {}),
  };
};
const m = Drawing.rotorModel();
const talk = JSON.parse(process.argv[2]);
const other = structuredClone(talk);
other.paths.gap = { physics: 1.234, knode: 0.056 };
const views = {};
for (const name of ["paths", "paths-knode"]) {
  const project = Drawing.view(Drawing.FIGURES[name].view);
  views[name] = Object.fromEntries(["real", "physics", "knode"].map((k) =>
    [k, project(talk.paths[k].at(-1))]));
}
const narrow = (h) => { h.clientWidth = 340; Drawing.data(h, math, stills); };
console.log(JSON.stringify({
  rotors: Drawing.rotors(),
  matrix: Drawing.matrix(),
  tilted: Drawing.example(true),
  parallel: Drawing.example(false),
  state: Drawing.state(),
  rotor: m,
  ends: views,
  attitude: Drawing.fromQuaternion(talk.paths.end_attitude.physics),
  other: read((h) => Drawing.paths(h, math, stills, other, { knode: true })).words,
  lengths: Object.fromEntries(Object.entries(talk.paths.gap).map(([k, m]) => [k, Lab.length(m)])),
  arc: Drawing.arc([0, 0, 0], [0, 0, 1], 1, 0, Math.PI / 2, 2),
  figures: {
    frames: read((h) => Drawing.frames(h, math, stills)),
    rotor: read((h) => Drawing.rotor(h, math, stills)),
    tilted: read((h) => Drawing.allocation(h, math, stills, { tilted: true })),
    parallel: read((h) => Drawing.allocation(h, math, stills).set({ tilted: false })),
    freebody: read((h) => Drawing.freebody(h, math, stills)),
    model: read((h) => Drawing.freebody(h, math, stills, { thrusts: true })),
    problem: read((h) => Drawing.problem(h, math, stills)),
    paths: read((h) => Drawing.paths(h, math, stills, talk)),
    "paths-knode": read((h) => Drawing.paths(h, math, stills, talk, { knode: true })),
    data: read((h) => Drawing.data(h, math, stills)),
    "data-phone": read(narrow),
  },
}));
"""


@pytest.fixture(scope="module")
def drawn():
    out = subprocess.run(
        ["node", "-e", SCRIPT, str(HERE / "drawing.js"), json.dumps(TALK)],
        capture_output=True,
        text=True,
        check=True,
    )
    return json.loads(out.stdout)


def turns_about(points, axis):
    """+1 if the arc turns counter-clockwise seen from the tip of `axis`, -1 if clockwise."""
    points = np.array(points)
    radial = points - points.mean(axis=0)
    signs = np.sign([np.cross(a, b) @ axis for a, b in zip(radial, radial[1:], strict=False)])
    assert np.all(signs == signs[0])
    return signs[0]


@needs_node
def test_rotors_and_allocation(drawn):
    G = allocation(PARAMS)
    np.testing.assert_allclose(drawn["matrix"], G, atol=1e-12)
    for i, rotor in enumerate(drawn["rotors"]):
        angle = i * np.pi / 3
        np.testing.assert_allclose(rotor["axis"], G[:3, i], atol=1e-12)
        np.testing.assert_allclose(
            rotor["lever"], PARAMS.arm * np.array([np.cos(angle), np.sin(angle), 0]), atol=1e-12
        )
        assert rotor["k"] == (-1 if i % 2 == 0 else 1)


@needs_node
@pytest.mark.parametrize("name,params", [("tilted", PARAMS), ("parallel", PARALLEL)])
def test_example_wrench(drawn, name, params):
    example = drawn[name]
    gamma = np.array(example["gamma"])
    wrench = allocation(params) @ gamma
    np.testing.assert_allclose(example["force"] + example["torque"], wrench, atol=1e-9)
    # Honest thrusts: within the limits of the rotors, carrying the weight.
    assert np.all((gamma > 0) & (gamma < HexaParams().max_thrust))
    assert wrench[2] == pytest.approx(params.mass * params.gravity)
    if name == "tilted":
        assert abs(wrench[1]) > 1  # a level drone pushes sideways
    else:
        np.testing.assert_allclose(wrench[:2], 0, atol=1e-9)


@needs_node
def test_state_is_consistent(drawn):
    s = drawn["state"]
    R, omega, J = np.array(s["R"]), np.array(s["omega"]), np.diag(PARAMS.inertia)
    wrench = allocation(PARAMS) @ s["gamma"]
    np.testing.assert_allclose(s["actuation"], R @ wrench[:3], atol=1e-9)
    np.testing.assert_allclose(s["torque"], wrench[3:], atol=1e-9)
    np.testing.assert_allclose(s["gravity"], [0, 0, -PARAMS.mass * PARAMS.gravity])
    np.testing.assert_allclose(s["gyro"], -np.cross(omega, J @ omega), atol=1e-12)
    assert np.linalg.norm(s["gyro"]) > 0.1
    assert np.all(np.array(s["gamma"]) < HexaParams().max_thrust)


@needs_node
def test_sense_of_rotation(drawn):
    np.testing.assert_allclose(drawn["arc"][-1], [-1, 0, 0], atol=1e-12)  # +y to -x about +z
    rotor = drawn["rotor"]
    axis = np.array(rotor["axis"])
    assert rotor["k"] == -1  # counter-clockwise
    assert turns_about(rotor["spin"], axis) == 1
    assert turns_about(rotor["reaction"], axis) == -1
    # The same sense as the reaction torque in the allocation matrix.
    i = rotor["index"]
    r = np.array(rotor["lever"])
    reaction = allocation(PARAMS)[3:, i] - np.cross(r, axis)
    assert reaction @ axis < 0


TERMS = {
    "frames": {"world", "body", "rotor", "position"},
    "rotor": {"thrust", "spin", "reaction"},
    "tilted": {"thrust", "actuation", "torque"},
    "parallel": {"thrust", "actuation", "torque"},
    "freebody": {"gravity", "actuation", "push", "torque", "twist", "gyro", "omega"},
    "model": {"gravity", "actuation", "push", "torque", "twist", "gyro", "omega", "thrust"},
    "problem": {"push", "phantom"},
    "paths": {"real", "physics", "gap"},
    "paths-knode": {"real", "physics", "knode", "gap"},
    "data": {"true", "sensors", "estimator", "recorded", "predicted"},
    "data-phone": {"true", "sensors", "estimator", "recorded", "predicted"},
}


@needs_node
@pytest.mark.parametrize("name", TERMS)
def test_figure(drawn, name):
    figure = drawn["figures"][name]
    assert set(figure["groups"]) == TERMS[name]
    # Words that belong to no term (titles, "start") carry none.
    assert {term for _, term in figure["labels"]} - {None} == TERMS[name]
    assert max(figure["widths"]) <= 1.5
    if name in ("tilted", "parallel", "model"):
        assert sum(term == "thrust" for _, term in figure["labels"]) == 6


@needs_node
@pytest.mark.parametrize("name,keys", [("paths", 2), ("paths-knode", 3)])
def test_paths_end_at_the_data(drawn, name, keys):
    lines = drawn["figures"][name]["lines"]
    for key in ("real", "physics", "knode")[:keys]:
        (path,) = lines[key]
        assert len(path) == len(TALK["paths"][key])
        np.testing.assert_allclose(path[-1], drawn["ends"][name][key], atol=0.01)


@needs_node
def test_gap_labels_come_from_the_data(drawn):
    paths = TALK["paths"]
    for key in ("physics", "knode"):
        gap = np.linalg.norm(np.subtract(paths[key][-1], paths["real"][-1]))
        assert paths["gap"][key] == pytest.approx(gap, abs=1e-3)
    apart = f"{drawn['lengths']['physics']} apart after {paths['horizon']:g} s"
    for name in ("paths", "paths-knode"):
        assert apart in drawn["figures"][name]["words"]
        assert apart in drawn["figures"][name]["aria"]
    assert drawn["lengths"]["knode"] in drawn["figures"]["paths-knode"]["words"]
    assert drawn["lengths"]["knode"] in drawn["figures"]["paths-knode"]["aria"]
    assert {f"1.23 m apart after {paths['horizon']:g} s", "5.6 cm"} <= set(drawn["other"])


@needs_node
def test_no_length_is_labelled_phi(drawn):
    """phi is an acceleration: the distance between the drones has no symbol."""
    for name in ("paths", "paths-knode"):
        assert not [html for html, _ in drawn["figures"][name]["labels"] if html and "phi" in html]
        assert "phi" not in drawn["figures"][name]["aria"]
    assert "@phi" not in CONTENT_LABELS


@needs_node
def test_attitude_of_the_ghosts(drawn):
    w, x, y, z = TALK["paths"]["end_attitude"]["physics"]
    R = np.array(drawn["attitude"])
    np.testing.assert_allclose(R @ R.T, np.eye(3), atol=1e-5)
    np.testing.assert_allclose(R @ [x, y, z], [x, y, z], atol=1e-6)  # the axis stays
    assert np.trace(R) == pytest.approx(4 * w * w - 1, abs=1e-5)


def test_no_line_above_1_5_px():
    source = (HERE / "drawing.js").read_text()
    assert re.search(r"const THIN = 1, MAIN = 1\.5;", source)
    widths = re.findall(r'(?:width|"stroke-width"): (\d+(?:\.\d+)?)[,} ]', source)
    assert all(float(w) <= 1.5 for w in widths if float(w) < 10)


@pytest.mark.parametrize("name", STILLS)
def test_still(name):
    data = (HERE / "stills" / f"{name}.webp").read_bytes()
    assert data[:4] == b"RIFF" and data[8:16] == b"WEBPVP8X"
    assert data[20] & 0x10, "the still must be transparent"
    assert len(data) < 60 * 1024
