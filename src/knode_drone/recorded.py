"""Recorded flights of the thesis, converted once from CSV to compressed float32.

python -m knode_drone.recorded    # regenerate data/recorded-*.npz from the git history
"""

from __future__ import annotations

import io
import subprocess
import tarfile
from pathlib import Path

import numpy as np

from .rigid import matrix_to_quat
from .simulate import Flight

DATA = Path(__file__).parent / "data"
DT = 0.004
# Commit that holds the CSV files of each source.
COMMITS = {"recorded-5e86b7e": "5e86b7e", "recorded-main": "f4ca792"}
# Test_data_0 is the same file as Training_data_0, so it is left out of the test sets.
SPLITS = {
    "train": [f"Training_data_{i}" for i in range(11)],
    "free": [f"Test_data_{i}" for i in range(1, 4)],
    "wrench": [f"Test_data_{i}" for i in range(4, 11)],
}


def load_recorded(source: str = "recorded-5e86b7e", split: str = "train") -> list[Flight]:
    """Flights of the hexarotor with the true parameters, 2499 samples each.

    The command is the rotor thrust, the wrench is the recorded one, body frame. The platform has no
    battery: the voltage is 0. "recorded-main" has training flights only.
    """
    if source not in COMMITS:
        raise ValueError(f"unknown source {source!r}, use one of {sorted(COMMITS)}")
    if split not in SPLITS:
        raise ValueError(f"unknown split {split!r}, use one of {sorted(SPLITS)}")
    with np.load(DATA / f"{source}.npz") as data:
        if f"{SPLITS[split][0]}/twist" not in data:
            raise ValueError(f"{source} has no {split!r} flights")
        return [_flight(*(data[f"{n}/{k}"] for k in _PARTS)) for n in SPLITS[split]]


_PARTS = ("twist", "thrust", "wrench", "quat")


def _flight(twist, thrust, wrench, quat) -> Flight:
    twist, thrust, wrench, quat = (a.astype(float) for a in (twist, thrust, wrench, quat))
    n = len(twist)
    # The position is not in the CSV files. The thesis simulator integrates it with this sum.
    position = np.zeros((n, 3))
    position[1:] = DT * np.cumsum(twist[:-1, :3], 0)
    quat /= np.linalg.norm(quat, axis=1, keepdims=True)
    state = np.concatenate([position, twist[:, :3], quat, twist[:, 3:]], 1)
    return Flight(np.arange(n) * DT, state, thrust, np.zeros(n), np.ones(n), thrust, wrench)


def convert(source: str, repo: Path) -> Path:
    """Read the CSV files of `source` from the git history of `repo` and write the npz."""
    archive = subprocess.run(
        ["git", "-C", str(repo), "archive", COMMITS[source], "KNODE/data"],
        capture_output=True,
        check=True,
    ).stdout
    arrays = {}
    with tarfile.open(fileobj=io.BytesIO(archive)) as tar:
        for member in tar:
            if not member.name.endswith("simulated_data.csv"):
                continue
            name = member.name.split("/")[-2]
            if name == "Test_data_0":
                continue
            table = np.loadtxt(tar.extractfile(member), delimiter=",", skiprows=1)
            quat = matrix_to_quat(table[:, 25:34].reshape(-1, 3, 3))
            parts = (table[:, 1:7], table[:, 7:13], table[:, 13:19], quat)
            for part, values in zip(_PARTS, parts, strict=True):
                arrays[f"{name}/{part}"] = values.astype(np.float32)
    DATA.mkdir(exist_ok=True)
    path = DATA / f"{source}.npz"
    np.savez_compressed(path, **arrays)
    return path


if __name__ == "__main__":
    for name in COMMITS:
        out = convert(name, Path(__file__).parents[2])
        print(out, f"{out.stat().st_size / 1e6:.2f} MB")
