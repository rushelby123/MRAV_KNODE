"""Train a model for a setup, and remember the result in runs/<hash>/model.json.

    from knode.runs import train
    model = train({"platform": "hexarotor", "errors": {"mass": -0.025}}, "linear+network")

The flights are cached too, in runs/flights/. They depend on the effects of the setup only (the
errors change what the model believes, not how the drone flies), so models and setups share them.
"""

from __future__ import annotations

import hashlib
import json
import os
import subprocess
import time
from collections.abc import Mapping
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np
import torch

from knode_drone import hexarotor
from knode_drone.platforms import fly_setup, make_model_dynamics, pulses
from knode_drone.recorded import load_recorded
from knode_drone.rigid import normalize
from knode_drone.setup import Setup, key, run_hash
from knode_drone.simulate import Flight

from .residual import (
    HORIZONS,
    INPUTS,
    STAGES,
    fit_linear,
    fit_network,
    rollout_error,
)

ROOT = Path(__file__).parents[2]
MODELS = ("linear", "linear+network", "paper")
# Standard deviation of the sensor noise on [p, v, q, w], as in experiments/battery.py.
NOISE = np.repeat([0.005, 0.03, 0.002, 0.02], [3, 3, 4, 3])


class Stopped(RuntimeError):
    """Stop requested before there was any model to keep."""


@dataclass(frozen=True)
class Config:
    """Size of the data and of the training. The defaults are the published ones.

    A different configuration is not part of the run hash: use it with its own `runs_dir`.
    """

    seconds: float = 10.0
    train_random: int = 24
    validation_random: int = 6
    test_random: int = 4
    wrench_random: int = 4
    named: bool = True
    stages: tuple = STAGES
    lr: float = 1e-3
    check_every: int = 25


# Named maneuvers as (name, amplitude factor, frequency factor). Training and test use different
# factors, so no test path is a training path. The accelerating ones are slowed down where needed
# to stay inside the thrust limits.
TRAIN_NAMED = (("hover", 1, 1), ("circle", 1, 1), ("eight", 0.9, 1), ("aggressive", 0.7, 1))
TEST_NAMED = (
    ("hover", 1, 1),
    ("circle", 0.85, 1.15),
    ("eight", 0.8, 1.05),
    ("aggressive", 0.7, 0.9),
)
# Largest push per axis [N, N m]. A level hexarotor resists little sideways within its limits.
PUSH = (1.2, 1.2, 2.0, 0.2, 0.2, 0.2)
# First seed of every split: the splits never share one.
SEEDS = {"train": 0, "validation": 1000, "free": 2000, "wrench": 3000}


def scaled(name: str, amplitude: float, frequency: float):
    """A named maneuver with other size and speed; the body leans as much as the new one needs."""

    def change(axis):
        a, f, phase = axis
        return (amplitude * a, frequency * f, phase)

    axes = hexarotor.MANEUVERS[name]
    return hexarotor.lean([change(a) for a in axes[:3]], yaw=change(axes[5]))


def _pushes(rng, seconds):
    """Three smooth pushes of random direction, at most PUSH per axis."""
    items = []
    for k in range(3):
        size = np.array(PUSH)
        items.append(
            (seconds * (0.1 + 0.3 * k), seconds * 0.2, rng.uniform(-1, 1, 6) * size),
        )
    return pulses(*items)


def plan(split: str, config: Config, seed: int = 0) -> list[tuple]:
    """The flights of a split as (maneuver, seed, pushed). `seed` is the seed of the data."""
    first = SEEDS[split] + 10_000 * seed
    random = {
        "train": config.train_random,
        "validation": config.validation_random,
        "free": config.test_random,
        "wrench": config.wrench_random,
    }[split]
    maneuvers = ["random"] * random
    if config.named and split == "train":
        maneuvers += [scaled(*m) for m in TRAIN_NAMED]
    if config.named and split in ("free", "wrench"):
        maneuvers += [scaled(*m) for m in TEST_NAMED]
    return [(m, first + i, split == "wrench") for i, m in enumerate(maneuvers)]


def _fly(effects: Setup, maneuver, seed: int, pushed: bool, seconds: float) -> Flight:
    """One flight inside the thrust limits: a draw that leaves them is replaced by another one."""
    limit = hexarotor.HexaParams().max_thrust
    for attempt in range(20):
        # Steps of 100 keep the seeds of one split away from those of the others.
        draw = seed + 100 * attempt
        wrench = _pushes(np.random.default_rng([draw, 1]), seconds) if pushed else None
        flight = fly_setup(effects, maneuver, seconds, draw, wrench=wrench, excitation=1.0)
        if flight.thrust.min() >= 0 and flight.thrust.max() <= limit:
            return flight
    raise RuntimeError(f"no flight inside the thrust limits (seed {seed}, effects {effects})")


def _write(path: Path, write) -> None:
    """Atomic, so that several processes can share the cache."""
    path.parent.mkdir(parents=True, exist_ok=True)
    partial = path.with_name(f"{os.getpid()}-{path.name}")
    write(partial)
    os.replace(partial, path)


def generated_flights(
    setup: Setup, config: Config = Config(), seed: int = 0, runs_dir=None, should_stop=None
) -> dict:
    """{"train", "validation", "free", "wrench"}: lists of flights, cached on disk."""
    effects = Setup(setup.platform, effects=setup.effects)
    identity = {"setup": effects.to_dict(), "data": [config.seconds, config.train_random,
                config.validation_random, config.test_random, config.wrench_random,
                int(config.named)]}  # fmt: skip
    name = hashlib.sha256((key(effects) + json.dumps(identity["data"])).encode()).hexdigest()[:12]
    path = Path(runs_dir or ROOT / "runs") / "flights" / f"{name}-{seed}.npz"
    plans = {split: plan(split, config, seed) for split in SEEDS}
    parts = ("time", "state", "command", "voltage", "soc", "thrust", "wrench")
    if not path.exists():
        arrays = {}
        for split, items in plans.items():
            for i, (maneuver, flight_seed, pushed) in enumerate(items):
                if should_stop and should_stop():
                    raise Stopped("stopped while the flights were generated: no model yet")
                flight = _fly(effects, maneuver, flight_seed, pushed, config.seconds)
                arrays |= {f"{split}/{i}/{p}": getattr(flight, p) for p in parts}
        _write(path, lambda p: np.savez(p, **arrays))
    with np.load(path) as data:
        return {
            split: [Flight(*(data[f"{split}/{i}/{p}"] for p in parts)) for i in range(len(items))]
            for split, items in plans.items()
        }


def recorded_flights(source: str) -> dict:
    """The recordings of the thesis. The last two training flights are held out for validation."""
    flights = load_recorded(source, "train")
    result = {"train": flights[:-2], "validation": flights[-2:]}
    if source == "recorded-5e86b7e":
        result |= {s: load_recorded(source, s) for s in ("free", "wrench")}
    return result


def add_noise(flights, seed: int) -> list[Flight]:
    """The same flights seen by noisy sensors: only the state changes."""
    rng = np.random.default_rng([seed, 2])
    return [
        replace(f, state=normalize(f.state + rng.normal(size=f.state.shape) * NOISE))
        for f in flights
    ]


def thrust_range(data: dict) -> list[float]:
    flights = [f for split in data.values() for f in split]
    return [
        float(min(f.thrust.min() for f in flights)),
        float(max(f.thrust.max() for f in flights)),
    ]


def evaluate_model(
    setup: Setup,
    exported: dict | None,
    data: dict,
    noise: int = 0,
    seed: int = 0,
    should_stop=None,
):
    """The metrics of section 3: test flights, free and pushed, for the physics and the model.

    After a stop request the predictions start ten times more rarely, so that the model is saved
    in time.
    """
    dynamics = make_model_dynamics(setup)
    metrics = {"horizons": list(HORIZONS)}
    for split in ("free", "wrench"):
        flights = data.get(split)
        if not flights:
            metrics[split] = None
            continue
        measured = add_noise(flights, seed + len(split)) if noise else None
        every = 200 if should_stop and should_stop() else 20
        metrics[split] = {
            name: rollout_error(dynamics, flights, residual, measured=measured, every=every)
            for name, residual in (("physics", None), ("model", exported))
            if name == "physics" or residual is not None
        }
    return metrics


def commit() -> str:
    """Short hash of the code, with "-dirty" if the sources differ from it."""

    def git(*args):
        return subprocess.run(
            ["git", "-C", str(ROOT), *args], capture_output=True, text=True, check=True
        ).stdout.strip()

    try:
        dirty = git("status", "--porcelain", "--untracked-files=no", "--", "src", "experiments")
        return git("rev-parse", "--short", "HEAD") + ("-dirty" if dirty else "")
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


def train(
    setup: Setup | Mapping,
    model: str = "linear+network",
    seed: int = 0,
    data: Mapping | None = None,
    on_progress=None,
    should_stop=None,
    *,
    runs_dir=None,
    config: Config = Config(),
    force: bool = False,
) -> dict:
    """The exported model of docs/interfaces.md, section 3, from the cache if it is there.

    `data` holds "source" (generated, recorded-5e86b7e, recorded-main), "noise" (0 or 1) and
    "seed". A stopped run keeps its best weights and is saved with "stopped": true; asking for it
    again trains it from the start.
    """
    setup = setup if isinstance(setup, Setup) else Setup.from_dict(setup)
    if setup.platform != "hexarotor":
        raise ValueError("only the hexarotor can be trained for now")
    if setup.effect("motor_lag"):
        raise ValueError("training with motor lag is not supported yet")
    if model not in MODELS:
        raise ValueError(f"unknown model {model!r}, use one of {MODELS}")
    data = {"source": "generated", "noise": 0, "seed": 0} | dict(data or {})
    identifier = run_hash(setup, data, model, seed)
    path = Path(runs_dir or ROOT / "runs") / identifier / "model.json"
    if path.exists() and not force:
        cached = json.loads(path.read_text())
        if not cached.get("stopped"):
            return cached

    began = time.perf_counter()
    threads = torch.get_num_threads()
    torch.set_num_threads(1)  # faster than several for tensors this small
    try:
        if data["source"] == "generated":
            flights = generated_flights(setup, config, data["seed"], runs_dir, should_stop)
        else:
            flights = recorded_flights(data["source"])
        fitted = dict(flights)
        if data["noise"]:
            for split in ("train", "validation"):
                fitted[split] = add_noise(flights[split], data["seed"] + len(split))
        dynamics = make_model_dynamics(setup)
        linear = None if model == "paper" else fit_linear(dynamics, fitted["train"])
        nets, info = [], {"stopped": False}
        if model != "linear":
            nets, info = fit_network(
                dynamics,
                fitted["train"],
                fitted["validation"],
                linear,
                seed=seed,
                stages=config.stages,
                lr=config.lr,
                check_every=config.check_every,
                on_progress=on_progress,
                should_stop=should_stop,
            )
        exported = {
            "format": 1,
            "setup": setup.to_dict(),
            "key": key(setup),
            "model": model,
            "hash": identifier,
            "inputs": list(INPUTS),
            "linear": linear,
            "nets": nets,
            "lag": None,
        }
        exported["metrics"] = evaluate_model(
            setup, exported, flights, data["noise"], data["seed"], should_stop
        )
    finally:
        torch.set_num_threads(threads)
    exported |= {
        "data": data,
        "seed": seed,
        "seconds": round(time.perf_counter() - began, 2),
        "commit": commit(),
        "thrust_range": thrust_range(flights),
    }
    if "best" in info:
        exported["validation"] = {k: info[k] for k in ("physics", "start", "best", "iterations")}
    if info["stopped"] or (should_stop and should_stop()):
        exported["stopped"] = True
    if model == "linear" and on_progress:
        on_progress(
            {"phase": "linear", "step": 1, "steps": 1, "loss": None, "physics_loss": None,
             "elapsed": exported["seconds"]}
        )  # fmt: skip
    _write(path, lambda p: p.write_text(json.dumps(exported, separators=(",", ":")) + "\n"))
    return exported
