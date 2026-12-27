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


def test_the_script_of_the_thesis_adds_up_flights():
    """paper/KNODE/table.py: norm of the six error components, N and N m together, root mean square
    over the samples, sum over the flights. That gives the row "First Principle" saved in paper/,
    not the one published in Table II, whose flights are others."""
    flights = table.flights_of("tests 0-3") + table.flights_of("tests 4-10")
    # The script divides every flight by the samples of the first: harmless, they are all as long.
    assert {len(f.state) for f in flights} == {2499}
    mo, _ = table.cases()["mo"]
    each = []
    for f in flights[:10]:
        errors = table.observe(mo, f.state, f.command) - f.wrench
        each.append(float((errors**2).sum(1).mean() ** 0.5))
    # Its ranges: flight 0 hovers, 1 and 2 are the next two columns, 3 and 4 the last one.
    columns = [each[0], each[1], each[2], each[3] + each[4], sum(each[:5])]
    saved = (ROOT / "paper/tables/RMSE_ERROR_TABLE.md").read_text().splitlines()
    row = next(line for line in saved if line.startswith("| First Principle"))
    assert columns == pytest.approx([float(c) for c in row.split("|")[2:-1]], rel=0.03)
    # The ten flights of its comments: far from the 435.0 of the paper.
    assert sum(each) == pytest.approx(7.5, abs=0.1)
