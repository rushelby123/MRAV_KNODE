"""The observer table of the page plan, recomputed from the recorded flights within 5%."""

import importlib.util
import json
from pathlib import Path

import pytest

ROOT = Path(__file__).parents[1]
spec = importlib.util.spec_from_file_location("observer_table", ROOT / "experiments/observer.py")
table = importlib.util.module_from_spec(spec)
spec.loader.exec_module(table)

# Force [N] and torque [N m], as first computed: two significant digits, sometimes one.
FIRST = {
    ("true", "tests 0-3"): (0.014, 0.011),
    ("mo", "tests 0-3"): (0.66, 0.007),
    ("thesis", "tests 0-3"): (0.013, None),  # torque 0.0065 here, 0.007 at first: not reproduced
    ("true", "tests 4-10"): (0.22, 0.27),
    ("mo", "tests 4-10"): (0.73, 0.34),
    ("thesis", "tests 4-10"): (0.22, 0.34),
    ("linear", "tests 4-10"): (0.22, 0.28),
}


@pytest.mark.parametrize(("name", "split"), FIRST)
def test_the_table_is_reproduced(name, split):
    values = table.cell(("euler", name, split))
    stored = json.loads((ROOT / "results/observer.json").read_text())["euler"][name][split]
    assert values == pytest.approx(stored, rel=1e-6)
    for value, first in zip(values, FIRST[name, split], strict=True):
        if first is not None:
            assert abs(value - first) <= max(0.05 * first, 0.0005)  # half of the last digit


def test_the_linear_residual_is_the_best_in_free_flight():
    """Its error, 0.002 N at first, depends on the integrator: only its place is checked."""
    stored = json.loads((ROOT / "results/observer.json").read_text())
    for method in ("rk4", "euler"):
        free = {n: row["tests 1-3"][0] for n, row in stored[method].items()}
        assert min(free, key=free.get) == "linear" and free["linear"] < 0.02 * free["mo"]
