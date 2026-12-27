"""The HTTP side of the lab: the endpoints of docs/interfaces.md, section 5, on 127.0.0.1 only."""

from __future__ import annotations

import argparse
import json
import re
import signal
import subprocess
import threading
import unicodedata
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlsplit

from knode_drone.setup import Setup, key

from .jobs import STOP_GRACE, Busy, Jobs
from .store import HASH, Store, finite, to_csv

ROOT = Path(__file__).parents[2]
HOST = "127.0.0.1"
PORT = 8765
MODELS = ("linear", "linear+network", "paper")
MAX_BODY = 64 * 1024
MAX_NAME = 100


class Refused(Exception):
    def __init__(self, status: int, message: str):
        super().__init__(message)
        self.status = status


def training_request(body: dict) -> dict:
    """The job described by the body of POST /api/train, or a 400."""
    if set(body) - {"setup", "model", "seed", "noise"}:
        raise Refused(400, "expected only setup, model, seed and noise")
    setup, model = body.get("setup"), body.get("model")
    seed, noise = body.get("seed", 0), body.get("noise", 0)
    if model not in MODELS:
        raise Refused(400, f"model must be one of {', '.join(MODELS)}")
    if type(seed) is not int or not 0 <= seed < 2**31:
        raise Refused(400, "seed must be a non-negative integer")
    if type(noise) is not int or noise not in (0, 1):
        raise Refused(400, "noise must be 0 or 1")
    if not isinstance(setup, dict):
        raise Refused(400, "setup must be an object")
    for part in ("errors", "effects"):
        values = setup.get(part, {})
        if not isinstance(values, dict) or any(
            type(v) not in (int, float) for v in values.values()
        ):
            raise Refused(400, f"setup.{part} must be an object of numbers")
    try:
        checked = Setup.from_dict(setup)
        key(checked)  # every number must have its place in the key
    except (ValueError, TypeError) as error:
        raise Refused(400, f"invalid setup: {error}") from error
    except ArithmeticError as error:
        raise Refused(400, "invalid setup: a number is out of range") from error
    return {
        "setup": checked.to_dict(),
        "model": model,
        "seed": seed,
        "data": {"source": "generated", "noise": noise, "seed": 0},
    }


def run_name(body: dict) -> str:
    name = body.get("name")
    if set(body) != {"name"} or not isinstance(name, str):
        raise Refused(400, 'expected {"name": "..."}')
    name = name.strip()
    if len(name) > MAX_NAME or any(unicodedata.category(c) in ("Cc", "Cs") for c in name):
        raise Refused(400, f"a name has at most {MAX_NAME} characters and no control characters")
    return name


class Handler(BaseHTTPRequestHandler):
    timeout = 10  # a client that stops sending does not hold a thread
    server: LabServer

    def log_message(self, *args):
        pass  # the page polls twice per second

    def version_string(self):
        return "knode-lab"

    def _send(self, status: int, content: bytes, kind: str, headers: dict | None = None):
        self.send_response(status)
        for name, value in {
            "Content-Type": kind,
            "Content-Length": str(len(content)),
            "Cache-Control": "no-store",
            "X-Content-Type-Options": "nosniff",
            "Content-Security-Policy": "frame-ancestors 'none'",
            **(headers or {}),
        }.items():
            self.send_header(name, value)
        self.end_headers()
        if self.command != "HEAD":
            self.wfile.write(content)

    def _json(self, value, status: int = 200, headers: dict | None = None):
        content = json.dumps(finite(value), allow_nan=False).encode()
        self._send(status, content, "application/json", headers)

    def send_error(self, code, message=None, explain=None):
        """Also the errors of the standard library, such as an unknown method, are JSON."""
        self._json({"error": message or self.responses[code][0]}, code)

    def _check_sender(self):
        # Another site, even one whose name resolves to 127.0.0.1, sends another Host or Origin.
        own = f"{HOST}:{self.server.server_port}"
        if self.headers.get_all("Host") != [own]:
            raise Refused(403, f"open the lab as http://{own}/")
        if any(o != f"http://{own}" for o in self.headers.get_all("Origin") or []):
            raise Refused(403, "requests from another origin are refused")

    def _receive(self) -> bytes:
        """Read the body whatever the answer will be: closing on unread data would lose it."""
        length = self.headers.get("Content-Length", "")
        if not re.fullmatch(r"[0-9]{1,9}", length):
            return b""
        return self.rfile.read(min(int(length), 16 * MAX_BODY))

    def _body(self) -> dict:
        if self.headers.get_content_type() != "application/json":
            raise Refused(415, "the body must be application/json")
        length = self.headers.get("Content-Length", "")
        if self.headers.get("Transfer-Encoding") or not re.fullmatch(r"[0-9]{1,9}", length):
            raise Refused(411, "a Content-Length is needed")
        if int(length) > MAX_BODY:
            raise Refused(413, "the body is too large")

        def reject(constant):
            raise ValueError(f"{constant} is not JSON")

        try:
            body = json.loads(self.raw, parse_constant=reject)
        except (ValueError, RecursionError) as error:
            raise Refused(400, "the body is not valid JSON") from error
        if not isinstance(body, dict):
            raise Refused(400, "the body must be a JSON object")
        return body

    def _answer(self):
        try:
            self.raw = self._receive()
            self._check_sender()
            url = urlsplit(self.path)
            self._route(url.path, parse_qs(url.query))
        except Refused as refusal:
            self._json({"error": str(refusal)}, refusal.status)
        except (ConnectionError, TimeoutError):
            self.close_connection = True
        except Exception as error:  # a bug must answer too, not drop the connection
            self._json({"error": f"server error: {type(error).__name__}: {error}"}, 500)

    do_GET = do_POST = do_PATCH = _answer

    def _route(self, path: str, query: dict):
        lab, method = self.server, self.command
        if path == "/" and method == "GET":
            try:
                page = lab.page.read_bytes()
            except OSError as error:
                raise Refused(500, "the page is missing: run python web/build.py") from error
            return self._send(200, page, "text/html; charset=utf-8")
        if path == "/api/status" and method == "GET":
            return self._json({"lab": True, "commit": lab.commit, "models": list(MODELS)})
        if path == "/api/model" and method == "GET":
            identifier = query.get("hash", [""])[0]
            if not HASH.fullmatch(identifier):
                raise Refused(400, "a run is identified by 12 hex digits")
            found = lab.store.model(identifier)
            if not found:
                raise Refused(404, "no such run")
            return self._json(found)
        if path == "/api/train" and method == "POST":
            request = training_request(self._body())
            request |= {"trainer": lab.trainer, "runs_dir": str(lab.store.root)}
            try:
                job = lab.jobs.start(request)
            except Busy as busy:
                raise Refused(409, str(busy)) from busy
            return self._json({"job": job.id})
        if match := re.fullmatch(r"/api/jobs/([0-9a-f]+)(/stop)?", path):
            job = lab.jobs.get(match[1])
            if job and method == "POST" and match[2]:
                self._body()
                lab.jobs.stop(job)
                return self._json(job.status())
            if job and method == "GET" and not match[2]:
                return self._json(job.status())
        if path == "/api/runs" and method == "GET":
            return self._json([lab.store.listed(r) for r in lab.store.records()])
        if path in ("/api/runs.csv", "/api/runs.json") and method == "GET":
            return self._export(path.rsplit(".", 1)[1], query.get("hash"))
        if (match := re.fullmatch(r"/api/runs/([^/]+)", path)) and method == "PATCH":
            if not HASH.fullmatch(match[1]):
                raise Refused(400, "a run is identified by 12 hex digits")
            record = lab.store.rename(match[1], run_name(self._body()))
            if not record:
                raise Refused(404, "no such run")
            return self._json(lab.store.listed(record))
        raise Refused(404, "not found")

    def _export(self, kind: str, hashes: list[str] | None):
        store = self.server.store
        if hashes is None:
            records = store.records()
        else:
            if not all(HASH.fullmatch(h) for h in hashes):
                raise Refused(400, "a run is identified by 12 hex digits")
            records = [store.record(h) for h in hashes]
            if not all(records):
                raise Refused(404, "no such run")
        attachment = {"Content-Disposition": f'attachment; filename="runs.{kind}"'}
        if kind == "json":
            return self._json(records, headers=attachment)
        self._send(200, to_csv(records).encode(), "text/csv; charset=utf-8", attachment)


def _commit() -> str:
    try:
        return subprocess.run(
            ["git", "-C", str(ROOT), "rev-parse", "--short", "HEAD"],
            capture_output=True,
            text=True,
            check=True,
        ).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


class LabServer(ThreadingHTTPServer):
    daemon_threads = True

    def __init__(
        self,
        port: int = PORT,
        runs_dir: Path | None = None,
        trainer: str = "knode_lab.trainer:train",
        env: dict | None = None,
        grace: float = STOP_GRACE,
        page: Path | None = None,
    ):
        self.jobs = Jobs(env, grace)
        super().__init__((HOST, port), Handler)
        self.store = Store(runs_dir or ROOT / "runs")
        self.trainer = trainer
        self.page = Path(page or ROOT / "web" / "index.html")
        self.commit = _commit()
        self.url = f"http://{HOST}:{self.server_port}/"

    def server_close(self):
        super().server_close()
        self.jobs.close()


def _interrupt(*_):
    raise KeyboardInterrupt


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="knode-lab", description="The local KNODE lab.")
    parser.add_argument("--port", type=int, help=f"default {PORT}, or a free one if it is taken")
    parser.add_argument("--no-browser", action="store_true", help="do not open the page")
    args = parser.parse_args(argv)
    try:
        server = LabServer(PORT if args.port is None else args.port)
    except (OSError, OverflowError) as error:
        if args.port is not None:
            parser.error(f"cannot listen on port {args.port}: {error}")
        server = LabServer(0)
    for name in ("SIGTERM", "SIGHUP"):
        if hasattr(signal, name):
            signal.signal(getattr(signal, name), _interrupt)
    print(f"KNODE lab on {server.url} (Ctrl-C to close)", flush=True)
    if not args.no_browser:
        threading.Thread(target=webbrowser.open, args=(server.url,), daemon=True).start()
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
