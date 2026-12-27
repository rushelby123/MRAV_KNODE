"""The video of the README: its two flights, those of screens 12 and 14, show what it declares."""

import json
import re
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).parents[1]

# What video.html flies, with the data that runs.py writes for it.
FLY = """
globalThis.DATA = JSON.parse(require("fs").readFileSync(0));
globalThis.Lab = require("./web/lab.js");
globalThis.Drawing = require("./web/explainer/drawing.js");
const F = require("./web/explainer/flights.js");
const size = (v) => (v ? Math.hypot(...v) : 0);
const free = F.flyFree(), pushed = F.flyPushed(), gaps = free.run.numbers();
const models = ["physics", "learned", "linear"], wrenches = ["real", "physics", "learned"];
console.log(JSON.stringify({
  seconds: free.film.at(-1).t,
  apart: Object.fromEntries(models.map((k) => [k, gaps[k].dist])),
  quiet: F.QUIET, push: size(F.PUSH),
  forces: pushed.film.map((p) => [p.t, ...wrenches.map((k) => size(p.forces[k]))]),
}));
"""


@pytest.mark.skipif(shutil.which("node") is None, reason="node is not installed")
def test_the_video_shows_what_it_declares(tmp_path):
    data = tmp_path / "video.json"
    subprocess.run(
        [sys.executable, ROOT / "web" / "scene" / "runs.py", "video", data], check=True, cwd=ROOT
    )
    out = subprocess.run(
        ["node", "-e", FLY], input=data.read_text(), capture_output=True, text=True, check=True,
        cwd=ROOT,
    )  # fmt: skip
    flown = json.loads(out.stdout)

    # The free run: the physics model leaves the real drone, the network stays on it.
    assert flown["seconds"] == pytest.approx(2.0)
    assert flown["apart"]["physics"] > 3 and flown["apart"]["learned"] < 1e-3
    assert flown["apart"]["physics"] == pytest.approx(3.356, rel=0.01)
    # The video says that a linear fit does as well.
    assert flown["apart"]["linear"] <= flown["apart"]["learned"]

    # One second to let the observers settle. A push that has risen is read 0.5 s later.
    quiet = [f for f in flown["forces"] if 1 <= f[0] <= flown["quiet"]]
    steady = [f for f in flown["forces"] if f[0] >= flown["quiet"] + 0.5]
    assert len(quiet) > 100 and len(steady) > 300
    assert flown["push"] == 4
    for _, true, mo, nemo in quiet:
        assert true == 0 and mo > 3 and nemo < 0.1
        assert mo == pytest.approx(3.77, rel=0.01)
    for _, true, mo, nemo in steady:
        assert true == pytest.approx(4.0, abs=0.01)
        # NeMO follows the push, short by the mass the model does not know; MO adds its false force.
        assert nemo == pytest.approx(3.44, rel=0.02)
        assert mo == pytest.approx(5.79, rel=0.02)


def test_the_video_has_no_typed_measurement():
    page = (ROOT / "web" / "scene" / "video.html").read_text()
    code = re.sub(r"<style>.*?</style>|<!--.*?-->|//[^\n]*", "", page, flags=re.DOTALL)
    assert not re.findall(r"(?<![\w.])\d+(?:\.\d+)?\s?(?:mm|cm|m|N|s|%)(?![\w-])", code)
