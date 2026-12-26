"""Training on multi-step prediction error."""

from __future__ import annotations

import copy
from collections.abc import Sequence

import torch
from torch import Tensor

from .dataset import Dataset

EPS = 1e-6


def _spread(value: Tensor) -> tuple[Tensor, Tensor]:
    """Mean and standard deviation; constant signals get unit scale."""
    if value.shape[1] == 0:  # no extra signals
        return value.new_zeros(0), value.new_ones(0)
    std = value.std(0)
    return value.mean(0), torch.where(std > EPS, std, torch.ones_like(std))


@torch.no_grad()
def _set_scales(model, train: Dataset) -> Tensor:
    """Set the normalization from training data. Returns the scale of one-step state changes."""
    x, u, z = train.stacked()
    for name, value in (("x", x), ("u", u), ("z", z)):
        mean, std = _spread(value)
        getattr(model, f"{name}_mean").copy_(mean)
        getattr(model, f"{name}_std").copy_(std)
    states, inputs, extra = train.windows(1).batch(torch.arange(len(train.windows(1))))
    # The network output is still zero here, so this step is the physics alone.
    missing = (states[1] - model._step(states[0], inputs[0], extra[0], train.dt)) / train.dt
    model.residual_std.copy_(missing.pow(2).mean(0).sqrt().clamp_min(EPS))
    return (states[1] - states[0]).pow(2).mean(0).sqrt().clamp_min(EPS)


def fit(
    model,
    dataset: Dataset,
    horizon: int | Sequence[int] = 25,
    *,
    validation: Dataset | float = 0.2,
    max_epochs: int = 200,
    batches_per_epoch: int = 20,
    batch_size: int = 256,
    lr: float = 1e-3,
    patience: int = 20,
    seed: int = 0,
    threads: int = 1,
    verbose: bool = False,
):
    """Minimize the mean squared prediction error over `horizon` steps.

    loss = mean over windows, steps k = 1..horizon and states of ((x_hat_k - x_k) / scale)^2,
    where scale is the typical one-step change of each state times the horizon.

    horizon: an integer, or a sequence such as (1, 25) to train in stages.
    validation: a dataset, or the fraction of whole trajectories to hold out.
    threads: CPU threads during training. These tensors are small: on a 12-core CPU one thread
        was five times faster than twelve.
    Each stage stops after `patience` epochs without improvement and keeps the best weights.
    """
    if isinstance(validation, Dataset):
        train, held_out = dataset, validation
    else:
        train, held_out = dataset.split(validation, seed)
    dims = (train.trajectories[0].x.shape[1], train.trajectories[0].u.shape[1])
    if dims != (model.state_dim, model.input_dim):
        raise ValueError(f"data has (state, input) sizes {dims}, the model expects other sizes")
    if train.trajectories[0].extra.shape[1] != len(model.extra):
        raise ValueError(f"the dataset must provide the extra signals {model.extra}")

    generator = torch.Generator().manual_seed(seed)
    change = _set_scales(model, train)
    model.history = []
    previous_threads = torch.get_num_threads()
    torch.set_num_threads(threads)
    try:
        for h in [horizon] if isinstance(horizon, int) else horizon:
            _fit_stage(
                model, train.windows(h), held_out.windows(h), change * h, train.dt, generator,
                max_epochs, batches_per_epoch, batch_size, lr, patience, verbose,
            )  # fmt: skip
    finally:
        torch.set_num_threads(previous_threads)
    return model


def _fit_stage(
    model, train, held_out, scale, dt, generator, max_epochs, batches, size, lr, patience, verbose
):
    def loss_on(batch) -> Tensor:
        x, u, z = batch
        predicted = model._rollout(x[0], u, z, dt)
        return ((predicted[1:] - x[1:]) / scale).pow(2).mean()

    # A fixed validation sample, so that epochs are comparable.
    check = held_out.sample(min(len(held_out), 2048), generator)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    with torch.no_grad():
        best = loss_on(check).item()
    best_weights, stale = copy.deepcopy(model.state_dict()), 0
    for epoch in range(max_epochs):
        total = 0.0
        for _ in range(batches):
            optimizer.zero_grad()
            loss = loss_on(train.sample(size, generator))
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 10.0)
            optimizer.step()
            total += loss.item() / batches
        with torch.no_grad():
            score = loss_on(check).item()
        row = {"horizon": train.horizon, "epoch": epoch, "train": total, "validation": score}
        model.history.append(row)
        if verbose and epoch % 10 == 0:
            print("horizon {horizon} epoch {epoch}: {train:.4g} / {validation:.4g}".format(**row))
        if score < best:
            best, best_weights, stale = score, copy.deepcopy(model.state_dict()), 0
        else:
            stale += 1
            if stale >= patience:
                break
    model.load_state_dict(best_weights)
