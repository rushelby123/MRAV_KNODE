"""What if the training flights are recorded in a room with motion capture?

    uv run python experiments/motion_capture.py            # about two minutes

The lab trains on the true state, or on a state with large errors on every value. A common case lies
between the two: cameras such as OptiTrack see position and attitude with small errors, and the
velocity is computed after landing, when the samples that follow are known too. Here cameras and
gyroscope are simulated as independent errors: no missing markers, no wrong calibration, no
vibration. Their size and the smoothing were fixed before the first training.

Writes results/motion_capture.md. The other models are the ones of the page, first training seed.
"""

from __future__ import annotations

import json
import multiprocessing as mp
import os
from dataclasses import fields, replace
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")

import numpy as np  # noqa: E402

from knode import runs  # noqa: E402
from knode.residual import (  # noqa: E402
    HORIZONS,
    fit_linear,
    fit_network,
    layout,
    observer_error,
    rollout_error,
)
from knode_drone.platforms import make_model_dynamics  # noqa: E402
from knode_drone.rigid import normalize  # noqa: E402
from knode_drone.setup import EXPERIMENTS, PRESETS  # noqa: E402

ROOT = Path(__file__).parents[1]
OUT = ROOT / "results" / "motion_capture.md"
# Standard deviations. Makers declare a few tenths of a millimetre; on markers about 15 cm from the
# centre that is a tenth of a degree. The gyroscope and the voltage are those of the noisy sensors.
POSITION, ANGLE = 0.2e-3, np.radians(0.1)
CAMERAS = np.repeat([POSITION, 0.0, ANGLE / 2, runs.NOISE[10]], [3, 3, 4, 3])
# Smoothing: a cubic through 25 samples, 0.1 s, centred on the instant wanted, so without delay.
HALF, ORDER, DT = 12, 3, 0.004
VALUE, SLOPE = np.linalg.pinv(
    np.vander(np.arange(-HALF, HALF + 1) * DT, ORDER + 1, increasing=True)
)[:2]
KINDS = {"linear": "Linear", "paper": "Network"}
TRAINED = {"": "True state", "cameras": "Motion capture", ".noisy": "Noisy sensors"}
LEVELS = (1.0, 0.3, 0.1)  # parts of the standard noise, in flight
AHEAD = HORIZONS.index(2.0)
# Gain of the observers with noise in this study [1/s]. It was made before a gain was chosen for
# each observer (results/noise_gain.md), and is not run again.
SLOW = 10.0


def smooth(values, weights):
    return np.stack([np.correlate(column, weights, "valid") for column in values.T], axis=1)


def recorded(flight, rng):
    """The flight as cameras and gyroscope give it, smoothed after landing. It loses HALF samples at
    each end, where the cubic has no data on one side."""
    seen = normalize(flight.state + rng.normal(size=flight.state.shape) * CAMERAS)
    place, others = seen[:, :3], seen[:, 6:]
    state = np.hstack([smooth(place, VALUE), smooth(place, SLOPE), smooth(others, VALUE)])
    cut = {
        f.name: getattr(flight, f.name)[HALF:-HALF]
        for f in fields(flight)
        if getattr(flight, f.name) is not None
    }
    if flight.voltage is not None:
        volts = flight.voltage + rng.normal(size=flight.voltage.shape) * runs.VOLTAGE_NOISE
        cut["voltage"] = smooth(volts[:, None], VALUE)[:, 0]
    return replace(flight, **cut | {"state": normalize(state)})


def errors_of_state(flights, seen, cut) -> np.ndarray:
    """RMS error of velocity [m/s] and body rates [rad/s] on one axis."""
    e = np.concatenate([s.state - f.state[cut] for f, s in zip(flights, seen, strict=True)])
    return np.array([np.sqrt(np.mean(e[:, i] ** 2)) for i in (slice(3, 6), slice(10, 13))])


def study(job):
    name, kind = job
    setup = PRESETS[name]
    data, dynamics = runs.generated_flights(setup), make_model_dynamics(setup)
    names, branches = layout(setup.platform)
    rng = np.random.default_rng([5, 0])
    seen = {split: [recorded(f, rng) for f in data[split]] for split in ("train", "validation")}
    model = {"format": 1, "inputs": list(names), "linear": None, "nets": [], "lag": None}
    if kind == "linear":
        model["linear"] = fit_linear(dynamics, seen["train"], names)
    else:
        model["nets"], _ = fit_network(
            dynamics,
            seen["train"],
            seen["validation"],
            None,
            seed=0,
            names=names,
            branches=branches,
        )
    models = {
        tag: model
        if tag == "cameras"
        else json.loads((ROOT / "web" / "models" / f"{name}.{kind}{tag}.json").read_text())
        for tag in TRAINED
    }
    wrench, fast, slow = data["wrench"], runs.GAIN, SLOW
    flown = [runs.add_noise(wrench, len("wrench"), level) for level in LEVELS]

    def force(model):
        noisy = [observer_error(dynamics, wrench, model, slow, measured=m) for m in flown]
        return [e["force"] for e in [*noisy, observer_error(dynamics, wrench, model, fast)]]

    return {
        "state": {
            "cameras": errors_of_state(data["train"], seen["train"], slice(HALF, -HALF)),
            ".noisy": errors_of_state(
                data["train"], runs.add_noise(data["train"], len("train")), slice(None)
            ),
        },
        "position": {
            tag: rollout_error(dynamics, data["free"], m)["position"][AHEAD]
            for tag, m in models.items()
        },
        "physics": rollout_error(dynamics, data["free"], None)["position"][AHEAD],
        "force": {"MO": force(None)} | {tag: force(m) for tag, m in models.items()},
    }


def digits(value: float) -> str:
    return f"{value:.2g}" if value < 99.5 else f"{value:.0f}"


def main():
    jobs = [(name, kind) for name in EXPERIMENTS for kind in KINDS]
    with mp.get_context("spawn").Pool(len(EXPERIMENTS)) as pool:
        found = dict(zip(jobs, pool.map(study, jobs, chunksize=1), strict=True))
    first = found[jobs[0]]
    fast, slow = runs.GAIN, SLOW
    lines = [
        "# Training flights recorded with motion capture",
        "",
        "Written by `experiments/motion_capture.py`. Everything is simulated, cameras included.",
        "",
        f"Cameras: {1000 * POSITION:g} mm and {np.degrees(ANGLE):g} degrees, independent from "
        "sample to sample, 250 Hz. They do not see the velocity:",
        f"it is the slope of a cubic through {2 * HALF + 1} samples ({(2 * HALF + 1) * DT:g} s), "
        "centred, computed after landing. The body rates come",
        f"from the gyroscope ({runs.NOISE[10]:g} rad/s), smoothed in the same way.",
        "",
        "Error of the recorded state on one axis, training flights of the first experiment:",
        "",
        "| | Velocity [mm/s] | Body rates [rad/s] |",
        "|---|---|---|",
    ]
    for tag, (velocity, rates) in first["state"].items():
        lines.append(f"| {TRAINED[tag]} | {1000 * velocity:.2g} | {rates:.2g} |")
    lines += [
        "",
        "Position error [cm] 2 s ahead on the test flights, from the true state, by what the model",
        "was trained on. One training seed.",
        "",
        "| Experiment | Physics | Model | " + " | ".join(TRAINED.values()) + " |",
        "|---" * (3 + len(TRAINED)) + "|",
    ]
    for (name, kind), r in found.items():
        cells = " | ".join(digits(100 * r["position"][tag]) for tag in TRAINED)
        head = (
            f"**{EXPERIMENTS[name]}** | {digits(100 * r['physics'])}" if kind == "linear" else " | "
        )
        lines.append(f"| {head} | {KINDS[kind]} | {cells} |")
    lines += [
        "",
        "Force error [N] of the observers on the test flights with a push. NeMO reads the network.",
        f"Noise in flight as a part of that of the noisy sensors, gain {slow:g}/s; without noise, "
        f"gain {fast:g}/s.",
        "",
        "| Experiment | Observer | " + " | ".join(f"Noise × {v:g}" for v in LEVELS) + " | None |",
        "|---" * (3 + len(LEVELS)) + "|",
    ]
    for name, title in EXPERIMENTS.items():
        for i, (who, errors) in enumerate(found[name, "paper"]["force"].items()):
            label = who if who == "MO" else f"NeMO, trained on: {TRAINED[who].lower()}"
            cells = " | ".join(digits(e) for e in errors)
            lines.append(f"| {f'**{title}**' if i == 0 else ''} | {label} | {cells} |")
    OUT.write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
