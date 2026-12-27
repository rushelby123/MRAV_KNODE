"""Train a model for a setup, and remember the result in runs/<hash>/model.json.

    from knode.runs import train
    model = train({"platform": "hexarotor", "errors": {"mass": -0.025}}, "linear+network")

The flights are cached too, in runs/flights/. They depend on the effects of the setup only (the
errors change what the model believes, not how the drone flies), so models and setups share them.
"""

from __future__ import annotations

import hashlib
import json
import multiprocessing as mp
import os
import subprocess
import threading
import time
from collections.abc import Mapping
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np
import torch

from knode_drone import hexarotor, trajectories
from knode_drone.platforms import fly_setup, make_model_dynamics, pulses
from knode_drone.recorded import load_recorded
from knode_drone.rigid import normalize
from knode_drone.setup import Setup, key, run_hash
from knode_drone.simulate import Flight

from .residual import (
    HORIZONS,
    STAGES,
    fit_linear,
    fit_network,
    hover_input,
    lag_filtered,
    layout,
    learn_lag,
    observer_error,
    rollout_error,
)

ROOT = Path(__file__).parents[2]
MODELS = ("linear", "linear+network", "paper")
# The run hash does not see the code. Bump these by hand when the same request must give another
# result: CACHE_VERSION for training and scoring, FLIGHTS_VERSION for the generated flights. Cached
# files without a version are version 1. The quadrotor has its own number, so that a change of its
# training leaves the hexarotor results alone.
CACHE_VERSION = {"hexarotor": 2, "quadrotor": 2}
FLIGHTS_VERSION = {"hexarotor": 1, "quadrotor": 1}
# Processes that generate flights.
FLIGHT_PROCESSES = 3
# Standard deviation of the sensor noise on [p, v, q, w], as in experiments/battery.py. Motion
# capture does much better: with it, flights without noise are the closer case.
NOISE = np.repeat([0.005, 0.03, 0.002, 0.02], [3, 3, 4, 3])
VOLTAGE_NOISE = 0.05  # V, as in experiments/battery.py
# Gain of the wrench observers [1/s]. An observer differentiates the velocity, so with sensor noise
# a fast one shows little else. Without noise they all have the same gain. With noise each has its
# own, chosen on validation flights by experiments/noise_gain.py (results/noise_gain.md):
# "physics" is the MO, "model" the NeMO, "zeroed" the MO minus its mean before the push.
GAIN = 100.0
NOISY_GAIN = {"physics": 1.0, "model": 3.0, "zeroed": 5.0}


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


# Named maneuvers as (name, amplitude factor, frequency factor). Training and test use different
# factors, so no test path is a training path, apart from hover, which is a point. The accelerating
# ones are made smaller or slower where needed to stay inside the thrust limits.
TRAIN_NAMED = (("hover", 1, 1), ("circle", 1, 1), ("eight", 0.9, 1), ("aggressive", 0.7, 1))
TEST_NAMED = (
    ("hover", 1, 1),
    ("circle", 0.85, 1.15),
    ("eight", 0.8, 1.05),
    ("aggressive", 0.7, 0.9),
)
# Largest push per axis [N, N m]. A level hexarotor resists little sideways within its limits.
PUSH = (1.2, 1.2, 2.0, 0.2, 0.2, 0.2)
# First seed of every split: the splits never share one, see `_draw`.
SEEDS = {"train": 0, "validation": 1000, "free": 2000, "wrench": 3000}
ATTEMPTS = 20


# The same for the quadrotor, whose yaw and roll torques are much weaker.
QUADROTOR_PUSH = (1.0, 1.0, 1.5, 0.05, 0.05, 0.01)
# Samples of a published flight with the observer settled and the first push still to come: 0.2-1 s.
BEFORE_PUSH = slice(50, 250)
# Charges at takeoff of the generated flights of a drone with a battery.
CHARGES = (0.3, 1.0)


def identity(setup: Setup) -> Setup:
    """The setup that names a model. The charge at takeoff changes from flight to flight, so any
    charge above zero stands for "the drone has a battery", written as 1."""
    if setup.effect("battery"):
        return replace(setup, effects={**setup.effects, "battery": 1.0})
    return setup


def scaled(name: str, amplitude: float, frequency: float, platform: str = "hexarotor"):
    """A named maneuver with other size and speed; the body leans as much as the new one needs."""

    def change(axis):
        a, f, phase = axis
        return (amplitude * a, frequency * f, phase)

    if platform == "quadrotor":
        return tuple(change(a) for a in trajectories.MANEUVERS[name])
    axes = hexarotor.MANEUVERS[name]
    return hexarotor.lean([change(a) for a in axes[:3]], yaw=change(axes[5]))


def _pushes(rng, seconds, limit):
    """Three smooth pushes of random direction, at most `limit` per axis."""
    items = []
    for k in range(3):
        size = np.array(limit)
        items.append(
            (seconds * (0.1 + 0.3 * k), seconds * 0.2, rng.uniform(-1, 1, 6) * size),
        )
    return pulses(*items)


def plan(split: str, config: Config, seed: int = 0, platform: str = "hexarotor") -> list[tuple]:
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
        maneuvers += [scaled(*m, platform) for m in TRAIN_NAMED]
    if config.named and split in ("free", "wrench"):
        maneuvers += [scaled(*m, platform) for m in TEST_NAMED]
    return [(m, first + i, split == "wrench") for i, m in enumerate(maneuvers)]


def _draw(seed: int, attempt: int, pushed: bool) -> int:
    """The seed of an attempt at a flight, never one of another flight or split.

    Steps of 100 keep ten attempts inside the thousand of their split. The next ten jump over all
    the splits, except those of the pushed flights: the last split has room after it.
    """
    return seed + 100 * attempt + (4000 if attempt >= 10 and not pushed else 0)


def _fly(effects: Setup, maneuver, seed: int, pushed: bool, seconds: float) -> Flight:
    """One flight that the drone can do: a draw that fails is replaced by another one.

    The hexarotor must stay inside its thrust limits. The quadrotor must stay off the ground, and
    with a battery it takes off at a charge drawn from CHARGES, so that the voltage varies from
    flight to flight.
    """
    hexa = effects.platform == "hexarotor"
    limit = hexarotor.HexaParams().max_thrust
    for attempt in range(ATTEMPTS):
        draw = _draw(seed, attempt, pushed)
        drone = effects
        if not hexa and effects.effect("battery"):
            charge = float(np.random.default_rng([draw, 3]).uniform(*CHARGES))
            drone = replace(effects, effects={**effects.effects, "battery": charge})
        push = PUSH if hexa else QUADROTOR_PUSH
        wrench = _pushes(np.random.default_rng([draw, 1]), seconds, push) if pushed else None
        flight = fly_setup(drone, maneuver, seconds, draw, wrench=wrench, excitation=1.0)
        if hexa:
            fine = flight.thrust.min() >= 0 and flight.thrust.max() <= limit
        else:
            fine = flight.state[:, 2].min() > 0.1
        if fine:
            return flight
    # Shown to the reader of the page.
    raise RuntimeError(
        f"this setup cannot be flown: in {ATTEMPTS} attempts the autopilot could not keep the "
        "real drone in the air within the limits of its rotors. Try weaker extra dynamics."
    )


def _die_with_parent() -> None:
    """In a process of the pool: end as soon as the parent is gone, however it ended."""
    parent = mp.parent_process()

    def watch():
        parent.join()
        os._exit(1)

    threading.Thread(target=watch, daemon=True).start()


def _fly_all(jobs: list[tuple], processes: int, on_progress=None, should_stop=None) -> list:
    """`_fly` for every job, in the order of the jobs, whatever process made each flight."""
    began = time.perf_counter()
    flights = [None] * len(jobs)

    def report(done):
        if on_progress:
            elapsed = time.perf_counter() - began
            on_progress({"phase": "flights", "step": done, "steps": len(jobs), "elapsed": elapsed})

    def check():
        if should_stop and should_stop():
            raise Stopped("stopped while the flights were generated: no model yet")

    processes = min(processes, len(jobs), os.cpu_count() or 1)
    # A daemonic process, like the workers of multiprocessing.Pool, cannot have children.
    if processes < 2 or mp.current_process().daemon:
        for i, job in enumerate(jobs):
            check()
            flights[i] = _fly(*job)
            report(i + 1)
        return flights
    check()
    pool = ProcessPoolExecutor(
        processes, mp_context=mp.get_context("spawn"), initializer=_die_with_parent
    )
    try:
        pending = {pool.submit(_fly, *job): i for i, job in enumerate(jobs)}
        while pending:
            done, _ = wait(pending, timeout=0.2, return_when=FIRST_COMPLETED)
            for future in done:
                flights[pending.pop(future)] = future.result()
                report(len(jobs) - len(pending))
            check()
    finally:
        pool.shutdown(cancel_futures=True)
    return flights


def _write(path: Path, write) -> None:
    """Atomic, so that several processes can share the cache."""
    path.parent.mkdir(parents=True, exist_ok=True)
    partial = path.with_name(f"{os.getpid()}-{path.name}")
    write(partial)
    os.replace(partial, path)


def generated_flights(
    setup: Setup,
    config: Config = Config(),
    seed: int = 0,
    runs_dir=None,
    should_stop=None,
    on_progress=None,
    processes: int = FLIGHT_PROCESSES,
) -> dict:
    """{"train", "validation", "free", "wrench"}: lists of flights, cached on disk."""
    effects = identity(Setup(setup.platform, effects=setup.effects))
    described = {"setup": effects.to_dict(), "data": [config.seconds, config.train_random,
                config.validation_random, config.test_random, config.wrench_random,
                int(config.named)]}  # fmt: skip
    version = FLIGHTS_VERSION[setup.platform]
    if version != 1:
        described["data"].append(version)
    name = hashlib.sha256((key(effects) + json.dumps(described["data"])).encode()).hexdigest()[:12]
    path = Path(runs_dir or ROOT / "runs") / "flights" / f"{name}-{seed}.npz"
    plans = {split: plan(split, config, seed, setup.platform) for split in SEEDS}
    parts = ("time", "state", "command", "voltage", "soc", "thrust", "wrench")
    if not path.exists():
        names = [f"{split}/{i}" for split, items in plans.items() for i in range(len(items))]
        jobs = [(effects, *item, config.seconds) for items in plans.values() for item in items]
        flights = _fly_all(jobs, processes, on_progress, should_stop)
        arrays = {
            f"{name}/{p}": getattr(flight, p)
            for name, flight in zip(names, flights, strict=True)
            for p in parts
        }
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


def add_noise(flights, seed: int, level: float = 1.0) -> list[Flight]:
    """The same flights seen by noisy sensors: the state and the voltage change. `level` is the part
    of NOISE and VOLTAGE_NOISE that they have."""
    rng, volts = np.random.default_rng([seed, 2]), np.random.default_rng([seed, 4])
    return [
        replace(
            f,
            state=normalize(f.state + rng.normal(size=f.state.shape) * (NOISE * level)),
            voltage=None
            if f.voltage is None
            else f.voltage + volts.normal(size=f.voltage.shape) * (VOLTAGE_NOISE * level),
        )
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

    Both uses of a model are scored: predicting the motion, and telling the external wrench.

    After a stop request the predictions start ten times more rarely, so that the model is saved
    in time.
    """
    dynamics = make_model_dynamics(setup)
    metrics = {"horizons": list(HORIZONS)}
    models = {"physics": None} | ({"model": exported} if exported is not None else {})
    for split in ("free", "wrench"):
        flights = data.get(split)
        if not flights:
            metrics[split] = None
            continue
        measured = add_noise(flights, seed + len(split)) if noise else None
        every = 200 if should_stop and should_stop() else 20
        metrics[split] = {
            name: rollout_error(dynamics, flights, residual, measured=measured, every=every)
            for name, residual in models.items()
        }
    return metrics | {"observer": observer_metrics(dynamics, exported, data, noise, seed)}


def observer_metrics(
    dynamics, exported: dict | None, data: dict, noise: int = 0, seed: int = 0
) -> dict:
    """The "observer" block of the metrics: the errors of the MO and, with a model, of the NeMO.

    "gain" is that of the NeMO, "gain_physics" that of the MO, written when it is another.
    """
    gains = NOISY_GAIN if noise else dict.fromkeys(NOISY_GAIN, GAIN)
    found = {"gain": gains["model"]}
    if gains["physics"] != gains["model"]:
        found["gain_physics"] = gains["physics"]
    models = {"physics": None} | ({"model": exported} if exported is not None else {})
    for split in ("free", "wrench"):
        flights = data.get(split)
        if not flights:
            found[split] = None
            continue
        measured = add_noise(flights, seed + len(split)) if noise else None
        found[split] = {
            name: observer_error(dynamics, flights, residual, gains[name], measured=measured)
            for name, residual in models.items()
        }
    return found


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

    With motor lag the model gets the estimated motor states: its inputs pass through a first-order
    lag whose time constant is learned from the training and validation flights first
    (results/motor_lag.md compares this with the alternatives).

    `data` holds "source" (generated, recorded-5e86b7e, recorded-main), "noise" (0 or 1) and
    "seed". A stopped run keeps its best weights and is saved with "stopped": true; asking for it
    again trains it from the start.
    """
    setup = identity(setup if isinstance(setup, Setup) else Setup.from_dict(setup))
    if model not in MODELS:
        raise ValueError(f"unknown model {model!r}, use one of {MODELS}")
    data = {"source": "generated", "noise": 0, "seed": 0} | dict(data or {})
    if setup.platform != "hexarotor" and data["source"] != "generated":
        raise ValueError("the recordings are of the hexarotor")
    version = CACHE_VERSION[setup.platform]
    identifier = run_hash(setup, data, model, seed)
    path = Path(runs_dir or ROOT / "runs") / identifier / "model.json"
    if path.exists() and not force:
        cached = json.loads(path.read_text())
        if not cached.get("stopped") and cached.get("version", 1) == version:
            return cached

    began = time.perf_counter()
    threads = torch.get_num_threads()
    torch.set_num_threads(1)  # faster than several for tensors this small
    try:
        if data["source"] == "generated":
            flights = generated_flights(
                setup, config, data["seed"], runs_dir, should_stop, on_progress
            )
        else:
            flights = recorded_flights(data["source"])
        fitted = dict(flights)
        if data["noise"]:
            for split in ("train", "validation"):
                fitted[split] = add_noise(flights[split], data["seed"] + len(split))
        dynamics = make_model_dynamics(setup)
        names, branches = layout(setup.platform)
        lag = None
        if setup.effect("motor_lag"):

            def searching(step, steps):
                if should_stop and should_stop():
                    raise Stopped("stopped while the motor lag was learned: no model yet")
                if on_progress:
                    elapsed = time.perf_counter() - began
                    on_progress({"phase": "lag", "step": step, "steps": steps, "elapsed": elapsed})

            train_set, validation_set = fitted["train"], fitted["validation"]
            tau = learn_lag(dynamics, train_set, validation_set, names, on_step=searching)
            lag = {"tau": tau}
            for split in ("train", "validation"):
                fitted[split] = lag_filtered(fitted[split], tau, hover_input(dynamics))
        linear = None if model == "paper" else fit_linear(dynamics, fitted["train"], names)
        nets, info = [], {"stopped": False}
        if model != "linear":
            nets, info = fit_network(
                dynamics,
                fitted["train"],
                fitted["validation"],
                linear,
                seed=seed,
                names=names,
                branches=branches,
                stages=config.stages,
                on_progress=on_progress,
                should_stop=should_stop,
            )
        exported = {
            "format": 1,
            "version": version,
            "setup": setup.to_dict(),
            "key": key(setup),
            "model": model,
            "hash": identifier,
            "inputs": list(names),
            "linear": linear,
            "nets": nets,
            "lag": lag,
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
