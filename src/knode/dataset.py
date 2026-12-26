"""Logged trajectories, and the short windows used for training."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
import torch
from torch import Tensor


def as_tensor(value) -> Tensor:
    return torch.as_tensor(value, dtype=torch.float32)


@dataclass
class Trajectory:
    """One recording, uniformly sampled. `u[k]` and `extra[k]` are held from `x[k]` to `x[k+1]`."""

    x: Tensor  # (N, state_dim)
    u: Tensor  # (N, input_dim)
    dt: float
    extra: Tensor | None = None  # (N, number of extra signals)

    def __post_init__(self):
        self.x, self.u = as_tensor(self.x), as_tensor(self.u)
        n = len(self.x)
        self.extra = torch.zeros(n, 0) if self.extra is None else as_tensor(self.extra)
        for name in ("x", "u", "extra"):
            value = getattr(self, name)
            if value.ndim != 2 or len(value) != n:
                raise ValueError(f"{name} must have shape (N, dim) with N={n}: {value.shape}")
            if not torch.isfinite(value).all():
                raise ValueError(f"{name} contains NaN or infinite values")

    def __len__(self) -> int:
        return len(self.x)

    def save(self, path) -> None:
        arrays = {k: getattr(self, k).numpy() for k in ("x", "u", "extra")}
        np.savez_compressed(path, dt=self.dt, **arrays)

    @classmethod
    def load(cls, path) -> Trajectory:
        with np.load(path) as data:
            return cls(data["x"], data["u"], float(data["dt"]), data["extra"])


class Dataset:
    """A set of trajectories that share the same sampling time."""

    def __init__(self, trajectories: Sequence[Trajectory]):
        self.trajectories = list(trajectories)
        if not self.trajectories:
            raise ValueError("the dataset is empty")
        self.dt = self.trajectories[0].dt
        if any(abs(t.dt - self.dt) > 1e-9 for t in self.trajectories):
            raise ValueError("all trajectories must share the same dt")

    def __len__(self) -> int:
        return len(self.trajectories)

    def split(self, fraction: float, seed: int = 0) -> tuple[Dataset, Dataset]:
        """Split by whole trajectories: samples of one recording never end up on both sides."""
        n = len(self)
        if n < 2:
            raise ValueError("at least two trajectories are needed to hold one out")
        held_out = min(max(round(fraction * n), 1), n - 1)
        order = np.random.default_rng(seed).permutation(n)
        pick = [self.trajectories[i] for i in order]
        return Dataset(pick[held_out:]), Dataset(pick[:held_out])

    def windows(self, horizon: int) -> Windows:
        return Windows(self, horizon)

    def stacked(self) -> tuple[Tensor, Tensor, Tensor]:
        """All samples, as (x, u, extra)."""
        ts = self.trajectories
        return tuple(torch.cat([getattr(t, k) for t in ts]) for k in ("x", "u", "extra"))


class Windows:
    """Every start index that has `horizon` further samples in the same trajectory."""

    def __init__(self, dataset: Dataset, horizon: int):
        starts, offset = [], 0
        for t in dataset.trajectories:
            starts.append(torch.arange(offset, offset + max(len(t) - horizon, 0)))
            offset += len(t)
        self.starts = torch.cat(starts)
        if not len(self.starts):
            raise ValueError(f"no trajectory is longer than the horizon ({horizon})")
        self.horizon = horizon
        self.x, self.u, self.extra = dataset.stacked()

    def __len__(self) -> int:
        return len(self.starts)

    def batch(self, index: Tensor) -> tuple[Tensor, Tensor, Tensor]:
        """States (horizon + 1, B, n), inputs and extra signals (horizon, B, m)."""
        at = self.starts[index] + torch.arange(self.horizon + 1)[:, None]
        return self.x[at], self.u[at[:-1]], self.extra[at[:-1]]

    def sample(self, size: int, generator: torch.Generator):
        return self.batch(torch.randint(len(self), (size,), generator=generator))
