"""The only place where the lab touches the training code (knode.runs, docs/interfaces.md, 4)."""

from __future__ import annotations

import inspect


def train(setup, model, seed, data, on_progress, should_stop, runs_dir) -> dict:
    """Train, or load from the cache. Returns the exported model, saved in runs/<hash>/."""
    try:
        from knode.runs import train as run
    except ImportError as error:
        raise RuntimeError(f"the training code is not available: {error}") from error
    extra = {}
    if "runs_dir" in inspect.signature(run).parameters:
        extra["runs_dir"] = runs_dir
    return run(setup, model, seed, data, on_progress, should_stop, **extra)
