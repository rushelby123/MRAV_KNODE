"""The table of the README holds the numbers of results/lab.json."""

import json
from pathlib import Path

import pytest

ROOT = Path(__file__).parents[1]
README = (ROOT / "README.md").read_text()
LAB = json.loads((ROOT / "results" / "lab.json").read_text())
NOISE = json.loads((ROOT / "results" / "noise_gain.json").read_text())
ROWS = {
    "wrong-parameters": "Wrong parameters",
    "unknown-load": "Unknown load",
    "quadrotor-battery": "Battery",
    "MG-1": "As in the paper",
}


def length(values) -> str:
    low, high = 100 * min(values), 100 * max(values)
    if high < 0.01:
        return "< 0.1 mm"
    if low >= 100:
        return f"{low / 100:.2g} m"
    ends = [f"{v:.2g}" for v in (low, high)]
    return f"{ends[0]} cm" if ends[0] == ends[1] else f"{ends[0]} to {ends[1]} cm"


def force(values) -> str:
    ends = {f"{v:.2f}" if v < 1 else f"{v:.1f}" for v in values}
    assert len(ends) == 1, "the seeds differ: write the range"
    return f"{ends.pop()} N"


@pytest.mark.parametrize(("preset", "title"), ROWS.items())
def test_the_table_of_the_readme(preset, title):
    kinds = {
        kind: [
            run["metrics"]
            for run in [*LAB["runs"], *LAB["quadrotor"]["runs"]]
            if (run["preset"], run["model"], run["noise"]) == (preset, kind, 0)
        ]
        for kind in ("linear", "paper")
    }
    assert len(kinds["paper"]) == 3

    def away(metrics, who):
        return length([m["free"][who]["position"][3] for m in metrics])

    def off(metrics, who):
        return force([m["observer"]["wrench"][who]["force"] for m in metrics])

    wanted = [
        away(kinds["linear"], "physics"),
        away(kinds["linear"], "model"),
        away(kinds["paper"], "model"),
        off(kinds["linear"], "physics"),
        off(kinds["linear"], "model"),
        off(kinds["paper"], "model"),
    ]
    line = next(row for row in README.splitlines() if row.startswith(f"| **{title}**"))
    assert [cell.strip(" *") for cell in line.split("|")[2:-1]] == wanted


def test_the_noise_of_the_readme():
    """The ranges over the four experiments, at the chosen gains, on the new test flights."""
    text = " ".join(README.split())

    def errors(observer):
        return [
            next(r["force"] for r in rows if r["observer"] == observer and not r["before"])
            for rows in NOISE["test"].values()
        ]

    nemo, zero, mo = (errors(o) for o in ("NeMO, paper network", "Always zero", "MO"))
    ends = [f"{end(values):.2g}" for values in (nemo, zero, mo) for end in (min, max)]
    assert "off by {} to {} N on new flights with pushes".format(*ends[:2]) in text
    assert "always says zero by {} to {} N, MO by {} to {} N".format(*ends[2:]) in text
    gains = NOISE["gains"]
    assert f"{gains['NeMO']:.0f}/s for NeMO and {gains['MO']:.0f}/s for MO" in text
    share = [100 * n / z for n, z in zip(nemo, zero, strict=True)]
    assert (
        "about {:.0f} to {:.0f}% of their size".format(*(round(f(share), -1) for f in (min, max)))
        in text
    )
    assert f"it needs {3 / gains['NeMO']:.0f} s to settle" in text
    # "MO set to zero before the push does as well": within 5%, only with the errors of the paper.
    best = {n: [min(of[o]) for o in of if o != "MO"] for n, of in NOISE["validation"].items()}
    ties = [n for n, (zeroed, nemo) in best.items() if abs(nemo / zeroed - 1) < 0.05]
    assert ties == ["MG-1"] and "MO set to zero before the push does as well" in text
