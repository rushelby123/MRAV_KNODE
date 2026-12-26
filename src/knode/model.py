"""The hybrid model: x_dot = f_physics(x, u) + network(x, u, extra)."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import asdict, dataclass

import torch
from torch import Tensor, nn

from .dataset import Dataset, as_tensor
from .integrators import rk4_step


@dataclass(frozen=True)
class Branch:
    """One small network: which states it reads, and which state derivatives it corrects.

    Every branch also reads all inputs and all extra signals.
    """

    states: tuple[int, ...]
    corrects: tuple[int, ...]


class HybridModel(nn.Module):
    """A physics model plus a network that learns the missing part of the dynamics.

    physics: a function (x, u) -> x_dot on batched tensors, or None for a network alone.
    extra: names of measured signals that the physics ignores, for example ["voltage"].
    branches: by default one network reads every state and corrects every derivative.
    project: optional function applied to the state after each step, for example to
        normalize a quaternion.
    """

    def __init__(
        self,
        physics: Callable[[Tensor, Tensor], Tensor] | None,
        state_dim: int,
        input_dim: int,
        extra: Sequence[str] = (),
        *,
        hidden: Sequence[int] = (64,),
        branches: Sequence[Branch] | None = None,
        project: Callable[[Tensor], Tensor] | None = None,
    ):
        super().__init__()
        everything = tuple(range(state_dim))
        self.physics = physics
        self.project = project
        self.state_dim = state_dim
        self.input_dim = input_dim
        self.extra = tuple(extra)
        self.hidden = tuple(hidden)
        self.branches = tuple(branches or (Branch(everything, everything),))
        corrected = [i for b in self.branches for i in b.corrects]
        if len(corrected) != len(set(corrected)):
            raise ValueError("two branches correct the same state derivative")

        self.nets = nn.ModuleList()
        for b in self.branches:
            sizes = [len(b.states) + input_dim + len(self.extra), *self.hidden]
            layers: list[nn.Module] = []
            for a, c in zip(sizes, sizes[1:], strict=False):
                layers += [nn.Linear(a, c), nn.ReLU()]
            last = nn.Linear(sizes[-1], len(b.corrects))
            nn.init.zeros_(last.weight)  # an untrained model is exactly the physics model
            nn.init.zeros_(last.bias)
            self.nets.append(nn.Sequential(*layers, last))

        for name, size in (("x", state_dim), ("u", input_dim), ("z", len(self.extra))):
            self.register_buffer(f"{name}_mean", torch.zeros(size))
            self.register_buffer(f"{name}_std", torch.ones(size))
        self.register_buffer("residual_std", torch.ones(state_dim))
        self.history: list[dict] = []

    # ----- dynamics -----

    def residual(self, x: Tensor, u: Tensor, z: Tensor) -> Tensor:
        """The learned part of x_dot."""
        xn = (x - self.x_mean) / self.x_std
        shared = torch.cat([(u - self.u_mean) / self.u_std, (z - self.z_mean) / self.z_std], -1)
        out = torch.zeros_like(x)
        for b, net in zip(self.branches, self.nets, strict=True):
            value = net(torch.cat([xn[..., list(b.states)], shared], -1))
            out[..., list(b.corrects)] = value * self.residual_std[list(b.corrects)]
        return out

    def forward(self, x: Tensor, u: Tensor, z: Tensor) -> Tensor:
        learned = self.residual(x, u, z)
        return learned if self.physics is None else self.physics(x, u) + learned

    def _step(self, x: Tensor, u: Tensor, z: Tensor, dt: float) -> Tensor:
        x = rk4_step(lambda s: self(s, u, z), x, dt)
        return x if self.project is None else self.project(x)

    def _rollout(self, x: Tensor, u: Tensor, z: Tensor, dt: float) -> Tensor:
        states = [x]
        for uk, zk in zip(u, z, strict=True):
            states.append(self._step(states[-1], uk, zk, dt))
        return torch.stack(states)

    def _extra(self, extra, like: Tensor) -> Tensor:
        if extra is None:
            if self.extra:
                raise ValueError(f"this model needs the extra signals {self.extra}")
            return like.new_zeros(*like.shape[:-1], 0)
        z = as_tensor(extra)
        if z.shape != (*like.shape[:-1], len(self.extra)):
            expected = (*like.shape[:-1], len(self.extra))
            raise ValueError(f"extra has shape {tuple(z.shape)}, expected {expected}")
        return z

    @torch.no_grad()
    def step(self, x, u, extra=None, dt: float = 0.01) -> Tensor:
        """Next state, for one sample or for a batch."""
        u = as_tensor(u)
        return self._step(as_tensor(x), u, self._extra(extra, u), dt)

    @torch.no_grad()
    def rollout(self, x, u, extra=None, dt: float = 0.01) -> Tensor:
        """States from `x` under the input sequence `u` (time first). Includes the start."""
        u = as_tensor(u)
        return self._rollout(as_tensor(x), u, self._extra(extra, u), dt)

    # ----- training -----

    def fit(self, dataset: Dataset, horizon: int | Sequence[int] = 25, **options) -> HybridModel:
        """Train on multi-step prediction error. See `knode.training.fit` for the options."""
        from .training import fit

        return fit(self, dataset, horizon, **options)

    # ----- persistence -----

    def save(self, path) -> None:
        """Save weights, normalization and structure. Physics and projection are your code."""
        config = {
            "state_dim": self.state_dim,
            "input_dim": self.input_dim,
            "extra": list(self.extra),
            "hidden": list(self.hidden),
            "branches": [{k: list(v) for k, v in asdict(b).items()} for b in self.branches],
            "has_physics": self.physics is not None,
            "has_project": self.project is not None,
        }
        torch.save({"config": config, "weights": self.state_dict()}, path)

    @classmethod
    def load(cls, path, physics=None, project=None) -> HybridModel:
        """Load a saved model. Pass the same physics and projection used for training."""
        data = torch.load(path, weights_only=True)
        config = data["config"]
        for name, given in (("physics", physics), ("project", project)):
            if config.pop(f"has_{name}") != (given is not None):
                raise ValueError(f"`{name}` does not match the saved model")
        branches = [Branch(**{k: tuple(v) for k, v in b.items()}) for b in config.pop("branches")]
        model = cls(physics, **config, branches=branches, project=project)
        model.load_state_dict(data["weights"])
        return model
