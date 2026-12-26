"""One training job at a time, each in its own process, so that a stop always works."""

from __future__ import annotations

import json
import os
import secrets
import signal
import subprocess
import sys
import tempfile
import threading

# Time a stopped training has to save its best weights before the process is killed.
STOP_GRACE = 30.0
# The same when the server is closing.
CLOSE_GRACE = 5.0


class Busy(Exception):
    """A job is already running."""


class Job:
    def __init__(self, request: dict, env: dict | None):
        self.id = secrets.token_hex(6)
        self.key, self.model = request["key"], request["model"]
        self.state, self.progress, self.hash, self.error = "running", {}, None, None
        self.stopping = False
        self._timer = None
        self._stderr = tempfile.TemporaryFile()
        self._process = subprocess.Popen(
            [sys.executable, "-m", "knode_lab.worker"],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=self._stderr,
            env={**os.environ, **(env or {})},
            start_new_session=True,  # Ctrl-C reaches the server only, which then stops the job
        )
        self._write(json.dumps({k: v for k, v in request.items() if k != "key"}))

    def _write(self, line: str) -> None:
        try:
            self._process.stdin.write(line.encode() + b"\n")
            self._process.stdin.flush()
        except (OSError, ValueError):
            pass  # the process has already ended

    def status(self) -> dict:
        return {
            "state": self.state,
            "progress": self.progress,
            "hash": self.hash,
            "error": self.error,
        }

    def stop(self, grace: float) -> None:
        if self.state != "running" or self.stopping:
            return
        self.stopping = True
        self._write("stop")
        self._timer = threading.Timer(grace, self.kill)
        self._timer.daemon = True
        self._timer.start()

    def kill(self) -> None:
        if self._process.poll() is None:
            try:
                os.killpg(self._process.pid, signal.SIGKILL)
            except (AttributeError, OSError):
                self._process.kill()

    def follow(self, on_done) -> None:
        """Read the messages until the process ends, then set the final state."""
        done = error = None
        for line in self._process.stdout:
            try:
                message = json.loads(line)
                if "progress" in message:
                    self.progress = dict(message["progress"])
                elif "done" in message:
                    done = message["done"]
                elif "error" in message:
                    error = str(message["error"])
            except (ValueError, TypeError):
                continue  # a line cut by the kill
        try:
            code = self._process.wait(CLOSE_GRACE)
        except subprocess.TimeoutExpired:
            self.kill()
            code = self._process.wait()
        if self._timer:
            self._timer.cancel()
        if done:
            self.hash = done["hash"]
            on_done(self)
            self.state = "stopped" if self.stopping and done["stopped"] else "done"
        elif self.stopping:
            self.state = "stopped"
        else:
            self.error = error or self._crash(code)
            self.state = "failed"
        for stream in (self._process.stdin, self._process.stdout, self._stderr):
            try:
                stream.close()
            except OSError:
                pass

    def _crash(self, code: int) -> str:
        self._stderr.seek(0, os.SEEK_END)
        self._stderr.seek(max(0, self._stderr.tell() - 4000))
        lines = self._stderr.read().decode(errors="replace").strip().splitlines()
        reason = f"signal {-code}" if code < 0 else f"exit code {code}"
        return f"the training process ended unexpectedly ({reason})" + (
            f": {lines[-1][:300]}" if lines else ""
        )


class Jobs:
    def __init__(self, env: dict | None = None, grace: float = STOP_GRACE):
        self.env, self.grace = env, grace
        self.latest = {}  # (setup key, model) -> hash of the last finished job
        self._jobs, self._current, self._thread = {}, None, None
        self._lock = threading.Lock()
        self._closed = False

    def start(self, request: dict) -> Job:
        with self._lock:
            if self._closed:
                raise Busy("the server is closing")
            if self._current and self._current.state == "running":
                raise Busy("a job is already running")
            job = self._current = Job(request, self.env)
            self._jobs[job.id] = job
            self._thread = threading.Thread(target=job.follow, args=(self._done,), daemon=True)
            self._thread.start()
            return job

    def _done(self, job: Job) -> None:
        self.latest[(job.key, job.model)] = job.hash

    def get(self, identifier: str) -> Job | None:
        return self._jobs.get(identifier)

    def stop(self, job: Job) -> None:
        job.stop(self.grace)

    def close(self) -> None:
        """End the training process of this server, keeping its best weights if it is quick."""
        with self._lock:
            self._closed = True
            job, thread = self._current, self._thread
        if job is None:
            return
        job.stop(CLOSE_GRACE)
        thread.join(min(CLOSE_GRACE, self.grace))
        job.kill()
        thread.join()
