import sys
from pathlib import Path

import numpy as np
import pytest

from knode import Trajectory

sys.path.insert(0, str(Path(__file__).parents[1] / "ros2" / "knode_ros" / "knode_ros"))
from sync import synchronize  # noqa: E402


def signals(n=500, dt=0.004, seed=0):
    """A yaw rotation at constant speed, with jittered stamps and random quaternion signs."""
    rng = np.random.default_rng(seed)
    t = np.arange(n) * dt + rng.uniform(0, dt / 4, n)
    x = np.zeros((n, 13))
    x[:, 0] = np.sin(t)
    x[:, 6], x[:, 9] = np.cos(t), np.sin(t)
    x[:, 6:10] *= rng.choice([-1, 1], n)[:, None]
    battery_t = np.arange(0, t[-1], 0.1)
    return (t, x), (t, np.tile(t[:, None], 4)), (battery_t, 16 - battery_t[:, None])


def test_signals_land_on_a_uniform_grid():
    odom, command, battery = signals()
    data = synchronize(odom, command, battery, 0.004)
    start = max(s[0][0] for s in (odom, command, battery))
    grid = start + 0.004 * np.arange(len(data["x"]))
    assert np.abs(data["x"][:, 0] - np.sin(grid)).max() < 1e-4
    sign = np.sign(data["x"][0, 6])
    assert np.abs(sign * data["x"][:, 6] - np.cos(grid)).max() < 1e-4  # no sign flips left
    lag = grid - data["u"][:, 0]  # the command holds its own stamp
    assert lag.min() >= -1e-6 and lag.max() < 0.0055
    assert np.all(np.diff(data["extra"][:, 0]) <= 0)


def test_unordered_messages_are_sorted():
    odom, command, battery = signals()
    order = np.random.default_rng(1).permutation(len(odom[0]))
    shuffled = (odom[0][order], odom[1][order])
    a, b = (synchronize(o, command, battery, 0.004)["x"] for o in (odom, shuffled))
    assert np.allclose(np.abs(a), np.abs(b))


def test_gaps_and_missing_signals_are_errors():
    odom, command, battery = signals()
    keep = (odom[0] < 0.5) | (odom[0] > 0.8)
    with pytest.raises(ValueError, match="without messages"):
        synchronize((odom[0][keep], odom[1][keep]), command, battery, 0.004)
    with pytest.raises(ValueError, match="battery"):
        synchronize(odom, command, ([], []), 0.004)
    with pytest.raises(ValueError, match="overlap"):
        synchronize(odom, command, (battery[0] + 100, battery[1]), 0.004)


def test_trajectory_roundtrip(tmp_path):
    data = synchronize(*signals(), 0.004)
    Trajectory(data["x"], data["u"], 0.004, data["extra"]).save(tmp_path / "t.npz")
    again = Trajectory.load(tmp_path / "t.npz")
    assert again.dt == 0.004 and np.allclose(again.x, data["x"])
