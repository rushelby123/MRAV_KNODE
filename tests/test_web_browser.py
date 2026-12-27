"""The checks of the built page in a real browser, so that the suite notices a broken talk.

They need Node, Chrome (CHROME, else /usr/bin/google-chrome) and Playwright (PLAYWRIGHT, else a
playwright-core that node can resolve). CI has no Playwright: there they are skipped.
"""

import os
import shutil
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).parents[1]
CHROME = os.environ.get("CHROME") or "/usr/bin/google-chrome"


def _missing(script: Path) -> str:
    if not shutil.which("node"):
        return "node is not installed"
    if not Path(CHROME).exists():
        return f"no Chrome at {CHROME}: set CHROME"
    # Resolved as the script itself resolves it, from its own folder.
    probe = "require.resolve(process.env.PLAYWRIGHT || 'playwright-core')"
    if subprocess.run(["node", "-e", probe], cwd=script.parent, capture_output=True).returncode:
        return "no Playwright: set PLAYWRIGHT to the folder of playwright-core"
    return ""


@pytest.mark.parametrize("name", ["web/explainer/check.mjs", "web/check.mjs"])
def test_the_page_passes_its_checks_in_a_browser(name):
    script = ROOT / name
    if reason := _missing(script):
        pytest.skip(reason)
    run = subprocess.run(["node", script], capture_output=True, text=True, timeout=600)
    assert run.returncode == 0, run.stdout + run.stderr
