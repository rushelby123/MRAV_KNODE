"""A stand-in for knode.runs.train, run by the real worker process. Holds no tests.

The seed of the request chooses what it does.
"""

import json
import os
import time
from pathlib import Path

from knode_drone.setup import key, run_hash

QUICK, CRASH, DIE, HANG, UNTIL_STOPPED = range(5)


def train(setup, model, seed, data, on_progress, should_stop, runs_dir):
    identifier = run_hash(setup, data, model, seed)
    print("noise on stdout does not break the messages", flush=True)
    on_progress({"phase": "fake", "step": 1, "steps": 10, "loss": float("nan"), "elapsed": 0.0})
    if seed == CRASH:
        raise ValueError("the training blew up")
    if seed == DIE:
        os._exit(3)
    if seed == HANG:
        time.sleep(3600)
    step = 1
    while seed == UNTIL_STOPPED and not should_stop() and step < 600:
        step += 1
        on_progress({"phase": "fake", "step": step, "steps": 600, "loss": 1 / step})
        time.sleep(0.02)
    errors = [0.1, 0.2, 0.3, 0.4]
    scores = {"linear": errors, "angular": errors}
    exported = {
        "format": 1,
        "setup": setup,
        "key": key(setup),
        "model": model,
        "hash": identifier,
        "inputs": [f"u{i}" for i in range(6)],
        "linear": {"A": [[0.0] * 6] * 6, "b": [0.0] * 6},
        "nets": [],
        "lag": None,
        "metrics": {
            "horizons": [0.1, 0.5, 1, 2],
            "free": {"physics": scores, "model": scores},
            "wrench": None,
        },
        "data": data,
        "seed": seed,
        "seconds": 0.1,
        "commit": "fake",
    }
    if should_stop():
        exported["stopped"] = True
    folder = Path(runs_dir) / identifier
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "model.json").write_text(json.dumps(exported))
    return exported
