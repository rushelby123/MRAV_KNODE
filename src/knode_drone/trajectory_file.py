"""Trajectory files for the scene (docs/interfaces.md, section 6), with the external wrench.

    python -m knode_drone.trajectory_file    # rewrites tests/data/trajectory_wrench.json

Hexarotor with the errors MG-1 and the thesis network. Predictions restart from the real state at
every horizon and receive the same commands. Nobody tells them about the push: their `wrench` is
what the observer estimates, MO for the physics and NeMO for the network.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from .hexarotor import HexaParams
from .observer import observe
from .platforms import fly_setup, make_model_dynamics, pulses
from .residuals import residual_function
from .rigid import ModelDynamics
from .setup import PRESETS
from .simulate import Flight
from .thesis import load_thesis_model

PUSHES = pulses(
    (1.0, 1.6, [0, 3.0, 0, 0, 0, 0]),
    (3.2, 1.6, [0, 0, 0, 0, 0, 0.6]),
    (4.6, 1.2, [-2.5, 0, 1.0, 0, 0.3, 0]),
)


def short_predictions(dynamics: ModelDynamics, flight: Flight, horizon: float, residual=None):
    """States predicted from the commands, restarting from the real state at every horizon."""
    dt = flight.time[1] - flight.time[0]
    restart = round(horizon / dt)
    states = flight.state.copy()
    for k in range(1, len(states)):
        if k % restart:
            states[k] = dynamics.step(states[k - 1], flight.command[k - 1], None, residual, dt)
    return states


def hexarotor_file(flight: Flight, models: dict, horizon=0.5, every=4, gain=100.0) -> dict:
    """`models` maps each ghost to (label, dynamics, residual)."""
    dt = float(flight.time[1] - flight.time[0])
    speeds = np.sqrt(np.maximum(flight.thrust, 0) / HexaParams().c_f)

    def drone(label, ghost, states, wrench):
        frames = np.column_stack([flight.time, states[:, :3], states[:, 6:10]])[::every]
        frames = np.column_stack([frames.round(4), speeds[::every].round(1)])
        pushes = np.column_stack([flight.time, wrench])[::every].round(4)
        return {
            "label": label,
            "ghost": ghost,
            "frames": frames.tolist(),
            "wrench": (pushes + 0.0).tolist(),  # + 0.0 turns -0.0 into 0.0
        }

    drones = {"real": drone("Real drone", False, flight.state, flight.wrench)}
    for name, (label, dynamics, residual) in models.items():
        states = short_predictions(dynamics, flight, horizon, residual)
        estimate = observe(dynamics, flight.state, flight.command, dt, gain, residual)
        drones[name] = drone(label, True, states, estimate)
    return {
        "platform": "hexarotor",
        "dt": round(every * dt, 6),
        "horizon": horizon,
        "drones": drones,
    }


def main(argv=None) -> None:
    default = Path(__file__).parents[2] / "tests" / "data" / "trajectory_wrench.json"
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--out", type=Path, default=default)
    parser.add_argument("--maneuver", default="eight")
    parser.add_argument("--seconds", type=float, default=6.5)
    args = parser.parse_args(argv)
    setup = PRESETS["MG-1"]
    physics, learned = make_model_dynamics(setup), residual_function(load_thesis_model())
    flight = fly_setup(setup, args.maneuver, args.seconds, wrench=PUSHES)
    models = {
        "physics": ("Physics model", physics, None),
        "learned": ("Physics + learned residual", physics, learned),
    }
    data = hexarotor_file(flight, models)
    args.out.write_text(json.dumps(data, separators=(",", ":")) + "\n")
    print(args.out, f"{args.out.stat().st_size / 1e3:.0f} kB")


if __name__ == "__main__":
    main()
