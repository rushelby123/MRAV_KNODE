"""The gain of the wrench observers with sensor noise, chosen on validation flights.

    uv run python experiments/noise_gain.py

`results/lab.md` shows other gains on the test flights of the page, which therefore cannot choose
one. Here every observer gets its gain on new validation flights with pushes and noise, and is then
scored once on new test flights. All the data seeds are fixed in this file before the first run.
Writes results/noise_gain.json and, from it, results/noise_gain.md. A flight that the drone cannot
do is left out, and counted.
"""

from __future__ import annotations

import json
import multiprocessing as mp
import os
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")

import numpy as np  # noqa: E402

from knode import runs  # noqa: E402
from knode.residual import observer_error  # noqa: E402
from knode_drone.platforms import make_model_dynamics  # noqa: E402
from knode_drone.setup import EXPERIMENTS, PRESETS, Setup  # noqa: E402

ROOT = Path(__file__).parents[1]
OUT = ROOT / "results" / "noise_gain.json"
VALIDATION_SEEDS = (21, 22)
TEST_SEEDS = (31, 32, 33)
# Only random maneuvers for validation: no path is shared with a test flight.
VALIDATION = runs.Config(wrench_random=8, named=False)
TEST = runs.Config()
CANDIDATES = (1.0, 2.0, 3.0, 5.0, 10.0, 20.0)  # 1/s
BEFORE = 10.0  # 1/s, of every observer with noise until this study
SKIP = 250  # samples left out by `observer_error`: the first second
PROCESSES = 6

ZERO = "Always zero"
MO, TARED, NEMO = "MO", "MO, minus its mean before the push", "NeMO"
NETWORK, LINEAR = "NeMO, paper network", "NeMO, linear fit"
# {observer: (model of the page, trained on noisy data; samples of the tare)}
OBSERVERS = {
    MO: (None, None),
    TARED: (None, runs.BEFORE_PUSH),
    NETWORK: ("paper", None),
    LINEAR: ("linear", None),
}
# The observers whose gain is chosen, and what each stands for.
CHOSEN = {MO: MO, TARED: TARED, NEMO: NETWORK}


def fly(job):
    try:
        return runs._fly(*job)
    except RuntimeError:  # the drone cannot do it, in any of the attempts
        return None


def error(job) -> dict:
    """{"force", "torque"} of an observer of a setup at a gain, over some flights."""
    name, observer, gain, flights, measured = job
    kind, tare = OBSERVERS[observer]
    model = None
    if kind:
        model = json.loads((ROOT / "web" / "models" / f"{name}.{kind}.noisy.json").read_text())
    dynamics = make_model_dynamics(PRESETS[name])
    return observer_error(dynamics, flights, model, gain, measured=measured, tare=tare)


def zero_error(flight) -> dict:
    """What `observer_error` would give an observer that always answers zero."""
    squares = flight.wrench[SKIP:] ** 2
    parts = {"force": slice(0, 3), "torque": slice(3, 6)}
    return {k: float(np.sqrt(squares[:, part].sum(1).mean())) for k, part in parts.items()}


def flown(pool, seeds, config) -> dict:
    """{(experiment, seed): (indexes in the plan, flights, the same with noise)}.

    Setups with the same effects are the same drone: it flies once.
    """
    drones = {}
    for name in EXPERIMENTS:
        setup = PRESETS[name]
        drones[name] = runs.identity(Setup(setup.platform, effects=setup.effects))
    jobs, where = [], []
    for name, drone in drones.items():
        if any(drones[other] == drone for other, _ in where):
            continue
        for seed in seeds:
            for i, item in enumerate(runs.plan("wrench", config, seed, drone.platform)):
                jobs.append((drone, *item, config.seconds))
                where.append((name, (seed, i)))
    found = dict(zip(where, pool.map(fly, jobs, chunksize=1), strict=True))
    sets = {}
    for name, drone in drones.items():
        twin = next(other for other, d in drones.items() if d == drone)
        for seed in seeds:
            kept = [(i, f) for (n, (s, i)), f in found.items() if (n, s) == (twin, seed) and f]
            flights = [f for _, f in kept]
            sets[name, seed] = [i for i, _ in kept], flights, runs.add_noise(flights, seed)
    return sets


def left_out(sets, seeds, config) -> dict:
    planned = config.wrench_random + 4 * config.named
    return {n: [planned - len(sets[n, s][0]) for s in seeds] for n in EXPERIMENTS}


def validate(pool, sets) -> tuple[dict, dict, dict]:
    """(errors per gain, pooled over the experiments, chosen gains)."""
    jobs = []
    for name in EXPERIMENTS:
        flights = [f for s in VALIDATION_SEEDS for f in sets[name, s][1]]
        noisy = [f for s in VALIDATION_SEEDS for f in sets[name, s][2]]
        jobs += [(name, of, k, flights, noisy) for of in CHOSEN.values() for k in CANDIDATES]
    found = iter(pool.map(error, jobs, chunksize=1))
    table = {
        n: {o: [next(found)["force"] for _ in CANDIDATES] for o in CHOSEN} for n in EXPERIMENTS
    }
    pooled = {o: pool_errors([table[n][o] for n in EXPERIMENTS]) for o in CHOSEN}
    gains = {o: CANDIDATES[int(np.argmin(pooled[o]))] for o in CHOSEN}
    return table, pooled, gains


def pool_errors(errors) -> list:
    """sqrt(mean of the squares) over the first axis."""
    return np.sqrt(np.mean(np.square(errors), axis=0)).tolist()


def test(pool, sets, gains: dict) -> dict:
    """{experiment: rows}, the flights of every row scored one at a time."""
    rows = [(ZERO, None, False)]
    rows += [(MO, gains[MO], False), (TARED, gains[TARED], False)]
    rows += [(NETWORK, gains[NEMO], False), (LINEAR, gains[NEMO], False)]
    rows += [(MO, BEFORE, True), (NETWORK, BEFORE, True)]
    jobs = [
        (name, observer, gain, [flight], [noisy])
        for name in EXPERIMENTS
        for observer, gain, _ in rows[1:]
        for seed in TEST_SEEDS
        for flight, noisy in zip(*sets[name, seed][1:], strict=True)
    ]
    found = iter(pool.map(error, jobs, chunksize=2))
    result = {}
    for name in EXPERIMENTS:
        zero = [[zero_error(f) for f in sets[name, s][1]] for s in TEST_SEEDS]
        result[name] = []
        for observer, gain, before in rows:
            of = zero
            if observer != ZERO:
                of = [[next(found) for _ in sets[name, s][1]] for s in TEST_SEEDS]
            every = [e for one in of for e in one]
            base = [e["force"] for one in zero for e in one]
            result[name].append(
                {
                    "observer": observer,
                    "gain": gain,
                    "before": before,
                    "force": pool_errors([e["force"] for e in every]),
                    "sets": [pool_errors([e["force"] for e in one]) for one in of],
                    "torque": pool_errors([e["torque"] for e in every]),
                    "below_zero": sum(e["force"] < z for e, z in zip(every, base, strict=True)),
                    "flights": len(every),
                    "per_flight": [[e["force"] for e in one] for one in of],
                }
            )
    return result


def rounded(value):
    """Five significant digits, everywhere."""
    if isinstance(value, dict):
        return {k: rounded(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [rounded(v) for v in value]
    return float(f"{value:.5g}") if isinstance(value, float) else value


def number(value: float) -> str:
    """Two significant digits, without exponent."""
    return np.format_float_positional(float(f"{value:.2g}"), trim="-")


def verdicts(data: dict) -> list[str]:
    lines = []
    for name, rows in data["test"].items():
        zero = rows[0]["force"]
        nemo = next(r for r in rows if r["observer"] == NETWORK and not r["before"])
        verb = "beats" if nemo["force"] < zero else "does not beat"
        lines.append(
            f"- {EXPERIMENTS[name]}: NeMO at {number(nemo['gain'])}/s **{verb}** an observer that "
            f"always says zero ({number(nemo['force'])} N against {number(zero)} N; lower in "
            f"{nemo['below_zero']} of {nemo['flights']} flights)."
        )
    return lines


def rivals(data: dict) -> list[str]:
    """NeMO against MO set to zero before the push, a rival that needs no learned model."""
    scores = [
        {r["observer"]: r["force"] for r in of if not r["before"]} for of in data["test"].values()
    ]
    ahead = sum(of[NETWORK] < of[TARED] for of in scores)
    lines = [
        f"At the chosen gains, on the test flights: in {ahead} of {len(scores)} experiments. But",
        "one gain has to serve them all. With the gain that suits each experiment best, on the",
        "validation flights:",
        "",
    ]
    for name, of in data["validation"].items():
        nemo, tared = min(of[NEMO]), min(of[TARED])
        line = f"- {EXPERIMENTS[name]}: NeMO {number(nemo)} N, MO set to zero {number(tared)} N"
        if abs(nemo / tared - 1) < 0.05:
            line += ", **a tie**: the errors\n  of that model are small, and the noise hides them"
        lines.append(line + ".")
    return lines


def report(data: dict) -> str:
    """results/noise_gain.md, from the data of the json alone."""
    candidates, gains = data["candidates"], data["gains"]
    seeds = {k: ", ".join(map(str, v)) for k, v in data["seeds"].items()}
    lines = [
        "# The gain of the observers with sensor noise",
        "",
        "Written by `experiments/noise_gain.py`. Everything is simulated: drones, pushes and",
        "sensor noise. The flights were generated after every other choice, from data seeds",
        f"fixed beforehand and used nowhere else: validation {seeds['validation']}; "
        f"test {seeds['test']}.",
        "Each observer got one gain for all four experiments on the validation flights (random",
        "maneuvers only), and was then scored on the test flights (random and named maneuvers).",
        "",
        "## Gains chosen",
        "",
    ]
    lines += [f"- {observer}: {number(gain)}/s" for observer, gain in gains.items()]
    lines += [
        "",
        "## Test flights: force error of the observers with a push [N]",
        "",
        f'Rows marked "before", {number(data["before"])}/s: the gain until this study.',
        f'"{EXPERIMENTS["wrong-parameters"]}" and "{EXPERIMENTS["MG-1"]}" are the same drone with',
        "another model: they share their flights.",
        "",
        "| Experiment | Observer | Gain [1/s] | Force [N] | Lowest to highest set [N] "
        "| Torque [N m] | Flights below always zero |",
        "|---|---|---|---|---|---|---|",
    ]
    for name, rows in data["test"].items():
        for i, row in enumerate(rows):
            gain = "" if row["gain"] is None else number(row["gain"])
            gain += " (before)" if row["before"] else ""
            below = "" if row["gain"] is None else f"{row['below_zero']} of {row['flights']}"
            first = f"**{EXPERIMENTS[name]}**" if not i else ""
            spread = f"{number(min(row['sets']))} to {number(max(row['sets']))}"
            lines.append(
                f"| {first} | {row['observer']} | {gain} | {number(row['force'])} | {spread} "
                f"| {number(row['torque'])} | {below} |"
            )
    missing = [
        f"{split} {EXPERIMENTS[n].lower()} {sum(c)}"
        for split, of in data["left_out"].items()
        for n, c in of.items()
        if sum(c)
    ]
    lines += [
        "",
        "Flights that the drone could not do, left out: " + (", ".join(missing) or "none") + ".",
        "",
        "## Does NeMO beat an observer that always says zero?",
        "",
        "Paper network, at the chosen gain, on the test flights.",
        "",
        *verdicts(data),
        "",
        "## Does it beat MO set to zero before the push?",
        "",
        *rivals(data),
        "",
        "## What a lower gain costs",
        "",
        "After a sudden push the reading needs time to settle. That of NeMO settles at the push",
        "times believed over real mass.",
        "",
        "| Gain [1/s] | Time constant [s] | 95% of the final reading after [s] |",
        "|---|---|---|",
    ]
    for gain in sorted({*gains.values(), data["before"], data["noiseless"]}):
        lines.append(f"| {number(gain)} | {number(1 / gain)} | {number(3 / gain)} |")
    lines += [
        "",
        "## Validation flights: force error [N] by gain",
        "",
        'The best gain of every row is in bold. "All four" is the root mean square over the',
        "experiments, the value that chose the gain.",
        "",
        "| Experiment | Observer | " + " | ".join(f"{number(k)}/s" for k in candidates) + " |",
        "|---" * (2 + len(candidates)) + "|",
    ]
    table = {EXPERIMENTS[n]: of for n, of in data["validation"].items()}
    for title, of in (table | {"All four": data["pooled"]}).items():
        for i, (observer, errors) in enumerate(of.items()):
            cells = [number(e) for e in errors]
            best = int(np.argmin(errors))
            cells[best] = f"**{cells[best]}**"
            first = f"**{title}**" if not i else ""
            lines.append(f"| {first} | {observer} | " + " | ".join(cells) + " |")
    lines += [
        "",
        "## Limits",
        "",
        "- The pushes of these flights are smooth and last 2 s. A short contact would be read",
        "  later and smaller.",
        "- The noise is independent from one sample to the next. Real sensors are different, and",
        "  need their own choice of gain.",
    ]
    edges = {min(candidates): "lowest", max(candidates): "highest"}
    for observer, gain in gains.items():
        if gain in edges:
            lines.append(
                f"- The gain of {observer}, {number(gain)}/s, is the {edges[gain]} candidate: the "
                "best one may lie beyond it."
            )
    if any(gains[o] == min(candidates) for o in (MO, TARED)):
        lines += [
            "- Low gains suit MO because what it reports is mostly its own false force, and a",
            "  slow observer reads less of it in the first seconds of a flight. On longer flights",
            "  its gain would hardly matter.",
        ]
    lines += [
        "- The mean taken off MO is that of 0.2 to 1 s, before the first push. A slow observer",
        "  has not settled by then: with more time low gains would do better on that row.",
    ]
    return "\n".join(lines) + "\n"


def main():
    with mp.get_context("spawn").Pool(PROCESSES) as pool:
        validation = flown(pool, VALIDATION_SEEDS, VALIDATION)
        table, pooled, gains = validate(pool, validation)
        print("gains chosen on validation:", gains, flush=True)
        # The test flights come into being only now, with the gains fixed.
        tests = flown(pool, TEST_SEEDS, TEST)
        scores = test(pool, tests, gains)
    data = rounded(
        {
            "candidates": list(CANDIDATES),
            "before": BEFORE,
            "noiseless": runs.GAIN,
            "seeds": {"validation": list(VALIDATION_SEEDS), "test": list(TEST_SEEDS)},
            "gains": gains,
            "validation": table,
            "pooled": pooled,
            "test": scores,
            "test_flights": {n: [tests[n, s][0] for s in TEST_SEEDS] for n in EXPERIMENTS},
            "left_out": {
                "validation": left_out(validation, VALIDATION_SEEDS, VALIDATION),
                "test": left_out(tests, TEST_SEEDS, TEST),
            },
        }
    )
    OUT.write_text(json.dumps(data, indent=1) + "\n")
    OUT.with_suffix(".md").write_text(report(data))


if __name__ == "__main__":
    main()
