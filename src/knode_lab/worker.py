"""The training process: one job, then it exits.

stdin: one JSON line with the job, then "stop" lines. End of file means that the server is gone.
stdout: JSON lines, {"progress": ...} and at the end {"done": ...} or {"error": "..."}.
"""

from __future__ import annotations

import importlib
import json
import os
import sys
import threading
import traceback


def main() -> None:
    # Keep the pipe for the messages, so that whatever the trainer prints goes to stderr.
    pipe = os.fdopen(os.dup(1), "w", encoding="utf-8")
    os.dup2(2, 1)
    stop = threading.Event()
    lines = os.fdopen(os.dup(0), "r", encoding="utf-8")
    job = json.loads(lines.readline())

    def listen():
        for line in lines:
            if line.strip() == "stop":
                stop.set()
        os._exit(1)  # the server died: nobody is waiting for this training

    threading.Thread(target=listen, daemon=True).start()

    def send(message):
        pipe.write(json.dumps(message, default=float) + "\n")
        pipe.flush()

    try:
        module, name = job["trainer"].split(":")
        train = getattr(importlib.import_module(module), name)
        exported = train(
            job["setup"],
            job["model"],
            job["seed"],
            job["data"],
            lambda progress: send({"progress": progress}),
            stop.is_set,
            job["runs_dir"],
        )
        send({"done": {"hash": exported["hash"], "stopped": bool(exported.get("stopped"))}})
    except BaseException as error:
        traceback.print_exc()
        text = str(error) if isinstance(error, ValueError | RuntimeError) else ""
        send({"error": text or f"{type(error).__name__}: {error}"})
        sys.exit(1)


if __name__ == "__main__":
    main()
