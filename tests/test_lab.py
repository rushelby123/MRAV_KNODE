"""The lab server over real HTTP, with a real training process and a fake trainer."""

import csv
import http.client
import io
import json
import os
import subprocess
import sys
import threading
import time
from contextlib import contextmanager
from pathlib import Path
from types import ModuleType

import pytest

from knode_drone.setup import key
from knode_lab import trainer
from knode_lab.server import LabServer
from knode_lab.store import finite

TESTS = Path(__file__).parent
QUICK, CRASH, DIE, HANG, UNTIL_STOPPED = range(5)
SETUP = {"platform": "hexarotor", "errors": {"mass": -0.025}, "effects": {}}
ENV = {"PYTHONPATH": os.pathsep.join([str(TESTS), str(TESTS.parent / "src")])}


@contextmanager
def serving(runs_dir, **options):
    server = LabServer(
        0, runs_dir=runs_dir, trainer="test_lab_fake_trainer:train", env=ENV, **options
    )
    thread = threading.Thread(target=server.serve_forever, args=(0.01,), daemon=True)
    thread.start()
    try:
        yield Client(server)
    finally:
        server.shutdown()
        server.server_close()


class Client:
    def __init__(self, server):
        self.server = server
        self.own = f"127.0.0.1:{server.server_port}"

    def request(self, method, path, body=None, headers=None, raw=None):
        sent = {"Host": self.own}
        if body is not None or raw is not None:
            sent["Content-Type"] = "application/json"
            raw = json.dumps(body).encode() if raw is None else raw
            sent["Content-Length"] = str(len(raw))
        sent |= headers or {}
        connection = http.client.HTTPConnection("127.0.0.1", self.server.server_port, timeout=10)
        try:
            connection.putrequest(method, path, skip_host=True, skip_accept_encoding=True)
            for name, value in sent.items():
                if value is not None:
                    connection.putheader(name, value)
            connection.endheaders(raw)
            response = connection.getresponse()
            content = response.read()
            kind = response.headers.get_content_type()
            value = json.loads(content) if kind == "application/json" else content.decode()
            return response.status, value, response.headers
        finally:
            connection.close()

    def get(self, path):
        return self.request("GET", path)[:2]

    def train(self, seed=QUICK, **changes):
        body = {"setup": SETUP, "model": "linear", "seed": seed, "noise": 0} | changes
        return self.request("POST", "/api/train", body)[:2]

    def wait(self, job, until=lambda s: s["state"] != "running", seconds=8):
        end = time.monotonic() + seconds
        while time.monotonic() < end:
            status = self.get(f"/api/jobs/{job}")[1]
            if until(status):
                return status
            time.sleep(0.02)
        raise AssertionError(f"the job is still {status}")

    def finished(self, seed=QUICK, **changes):
        code, answer = self.train(seed, **changes)
        assert code == 200, answer
        return self.wait(answer["job"])

    def stop(self, job):
        return self.request("POST", f"/api/jobs/{job}/stop", {})[:2]


@pytest.fixture
def lab(tmp_path):
    with serving(tmp_path / "runs") as client:
        yield client


def test_loopback_only_page_and_status(lab):
    assert lab.server.server_address[0] == "127.0.0.1"
    code, page, headers = lab.request("GET", "/?preset=M")
    assert code == 200 and page.startswith("<!DOCTYPE html>")
    assert headers.get_content_type() == "text/html"
    code, status = lab.get("/api/status")
    assert status["lab"] is True and status["commit"]
    assert status["models"] == ["linear", "linear+network", "paper"]
    origin = {"Origin": f"http://{lab.own}"}
    assert lab.request("GET", "/api/status", headers=origin)[0] == 200


@pytest.mark.parametrize(
    "headers",
    [
        {"Host": "evil.example"},
        {"Host": "127.0.0.1"},
        {"Host": "127.0.0.1:1"},
        {"Host": "localhost:{port}"},
        {"Host": None},
        {"Origin": "http://evil.example"},
        {"Origin": "null"},
        {"Origin": "https://127.0.0.1:{port}"},
        {"Origin": "http://127.0.0.1:1"},
    ],
)
def test_foreign_host_and_origin_are_refused(lab, headers):
    headers = {k: v and v.format(port=lab.server.server_port) for k, v in headers.items()}
    body = {"setup": SETUP, "model": "linear"}
    for method, path, sent in (("GET", "/", None), ("GET", "/api/runs", None),
                               ("POST", "/api/train", body)):  # fmt: skip
        code, answer, _ = lab.request(method, path, sent, headers)
        assert code == 403 and answer["error"]
    assert lab.get("/api/jobs/abc")[0] == 404


def test_body_rules(lab):
    good = {"setup": SETUP, "model": "linear"}
    for method, path in (("POST", "/api/train"), ("PATCH", "/api/runs/000000000000")):
        for kind in ("text/plain", "application/x-www-form-urlencoded", None):
            headers = {"Content-Type": kind}
            assert lab.request(method, path, good, headers)[0] == 415
        assert lab.request(method, path, raw=b"x" * 70_000)[0] == 413
        assert lab.request(method, path, raw=b"{not json")[0] == 400
        assert lab.request(method, path, raw=b"[1]")[0] == 400
        assert lab.request(method, path, raw=b'{"a": NaN}')[0] == 400
        assert lab.request(method, path, raw=b"[" * 60_000)[0] == 400
        assert lab.request(method, path, headers={"Content-Type": "application/json"})[0] == 411
    charset = {"Content-Type": "application/json; charset=utf-8"}
    assert lab.request("POST", "/api/train", good, charset)[0] == 200


@pytest.mark.parametrize(
    "change",
    [
        {"setup": None},
        {"setup": "MG-1"},
        {"setup": {"platform": "plane"}},
        {"setup": {"platform": []}},
        {"setup": {"errors": {"colour": 1}}},
        {"setup": {"errors": {"mass": "1"}}},
        {"setup": {"errors": {"mass": True}}},
        {"setup": {"errors": {"mass": -2}}},
        {"setup": {"errors": {"mass": 10**400}}},
        {"setup": {"errors": {"mass": 1e300}}},
        {"setup": {"errors": [1]}},
        {"setup": {"effects": {"battery": 0.5}}},
        {"setup": {"surprise": 1}},
        {"model": "thesis"},
        {"model": ["linear"]},
        {"seed": -1},
        {"seed": 1.5},
        {"noise": 2},
        {"noise": True},
        {"trainer": "os:system"},
    ],
)
def test_bad_training_requests(lab, change):
    code, answer = lab.train(**change)
    assert code == 400 and answer["error"], answer


def test_unknown_paths_and_methods(lab):
    for path in (
        "/index.html",
        "/web/app.js",
        "/../pyproject.toml",
        "/%2e%2e/pyproject.toml",
        "//etc/passwd",
        "/api",
        "/api/jobs/zz",
        "/api/jobs/0123",
        "/api/train",
    ):
        code, answer = lab.get(path)
        assert code == 404 and answer["error"], path
    for method in ("PUT", "DELETE", "OPTIONS"):
        code, answer, headers = lab.request(method, "/api/runs")
        assert code == 501 and answer["error"]
        assert "Access-Control-Allow-Origin" not in headers


def test_run_identifiers_cannot_leave_the_folder(lab, tmp_path):
    outside = tmp_path / "secret"
    outside.mkdir()
    for bad in ("..", "..%2Fsecret", "ABCDEF012345", "0123456789ab0", "a" * 11):
        assert lab.request("PATCH", f"/api/runs/{bad}", {"name": "x"})[0] == 400
        assert lab.get(f"/api/runs.json?hash={bad}")[0] == 400
        assert lab.get(f"/api/runs.csv?hash={bad}")[0] == 400
    assert lab.request("PATCH", "/api/runs/../secret", {"name": "x"})[0] == 404
    assert lab.request("PATCH", "/api/runs/000000000000", {"name": "x"})[0] == 404
    assert lab.get("/api/runs.json?hash=000000000000")[0] == 404
    assert not list(outside.iterdir())


def test_train_load_rename_export_and_restart(tmp_path):
    runs = tmp_path / "runs"
    with serving(runs) as lab:
        assert lab.get("/api/model?hash=000000000000")[0] == 404
        assert lab.get("/api/model?hash=../secret")[0] == lab.get("/api/model")[0] == 400
        assert lab.get("/api/runs") == (200, [])
        assert lab.get("/api/runs.csv?")[1].startswith('"hash","name"')
        done = lab.finished()
        assert done["state"] == "done" and done["error"] is None
        assert done["progress"]["phase"] == "fake" and done["progress"]["loss"] is None
        identifier = done["hash"]
        code, model = lab.get(f"/api/model?hash={identifier}")
        assert code == 200 and model["hash"] == identifier and model["nets"] == []

        other = lab.finished(noise=1)["hash"]
        assert other != identifier
        assert lab.get(f"/api/model?hash={other}")[1]["data"]["noise"] == 1

        for name in (1, None, "a\nb", "x" * 101):
            assert lab.request("PATCH", f"/api/runs/{identifier}", {"name": name})[0] == 400
        assert lab.request("PATCH", f"/api/runs/{identifier}", {"nome": "x"})[0] == 400
        formula = '=HYPERLINK("http://evil.example","x")'
        renamed = {"name": f"  {formula} "}
        code, run, _ = lab.request("PATCH", f"/api/runs/{identifier}", renamed)
        assert code == 200 and run["name"] == formula
        assert set(run) == {
            "hash",
            "name",
            "setup",
            "model",
            "seed",
            "seconds",
            "metrics",
            "commit",
            "noise",
            "version",
        }
        assert run["version"] == 1  # the fake trainer writes none: a run of the first version
        assert json.loads((runs / identifier / "name.json").read_text()) == {"name": formula}

    with serving(runs) as lab:  # a restart finds the old runs
        code, listed = lab.get("/api/runs")
        assert {r["hash"] for r in listed} == {identifier, other}
        assert next(r for r in listed if r["hash"] == identifier)["name"] == formula

        code, text, headers = lab.request("GET", f"/api/runs.csv?hash={identifier}&hash={other}")
        assert code == 200 and headers.get_content_type() == "text/csv"
        assert headers["Content-Disposition"] == 'attachment; filename="runs.csv"'
        first, second = csv.DictReader(io.StringIO(text))
        assert first["name"] == "'" + formula and second["name"] == ""
        assert first["setup"] == key(SETUP) and first["commit"] == "fake"
        assert (first["seed"], first["data_source"], first["data_noise"]) == ("0", "generated", "0")
        assert second["data_noise"] == "1" and first["linear_0.5s"] == "0.2"
        # What the run does not have is empty: the fake trainer measures no position.
        assert first["position_0.5s"] == first["observer_force_wrench"] == ""

        code, records, headers = lab.request("GET", f"/api/runs.json?hash={other}")
        assert headers["Content-Disposition"] == 'attachment; filename="runs.json"'
        assert [r["hash"] for r in records] == [other]
        assert records[0]["data"] == {"source": "generated", "noise": 1, "seed": 0}
        assert records[0]["seed"] == 0 and records[0]["commit"] == "fake" and records[0]["setup"]


@pytest.mark.parametrize("name", ["=1", "+1", "-1", "@a", "\tx"])
def test_every_formula_start_is_neutralised(name):
    from knode_lab.store import to_csv

    record = {k: None for k in ("hash", "model", "seed", "data", "seconds", "commit", "metrics")}
    row = next(csv.DictReader(io.StringIO(to_csv([record | {"name": name, "setup": SETUP}]))))
    assert row["name"] == "'" + name


def test_broken_folders_are_ignored(lab):
    good = lab.finished()["hash"]
    runs = lab.server.store.root
    model = (runs / good / "model.json").read_text()
    broken = {
        "000000000001": model[: len(model) // 2],
        "000000000002": "[]",
        "000000000003": model,  # the hash inside is another one
        "000000000004": '{"hash": "000000000004", "model": "linear"}',
        "000000000005": None,
        "flights": model,
    }
    for name, content in broken.items():
        (runs / name).mkdir()
        if content is not None:
            (runs / name / "model.json").write_text(content)
    (runs / "000000000006").write_text("not a folder")
    (runs / good / "name.json").write_text('{"name": "half')
    code, listed = lab.get("/api/runs")
    assert code == 200 and [r["hash"] for r in listed] == [good] and listed[0]["name"] == ""
    assert lab.request("PATCH", "/api/runs/000000000001", {"name": "x"})[0] == 404
    assert finite({"a": [float("nan"), float("inf"), 1.0]}) == {"a": [None, None, 1.0]}


def test_one_job_at_a_time_and_stop(lab):
    job = lab.train(UNTIL_STOPPED)[1]["job"]
    running = lab.wait(job, lambda s: s["progress"].get("step", 0) > 2)
    assert running["state"] == "running" and running["hash"] is None
    code, answer = lab.train()
    assert code == 409 and "already running" in answer["error"]
    assert lab.request("POST", f"/api/jobs/{job}/stop", raw=b"{}",
                       headers={"Content-Type": "text/plain"})[0] == 415  # fmt: skip
    assert lab.stop(job)[0] == 200
    stopped = lab.wait(job)
    assert stopped["state"] == "stopped" and stopped["error"] is None
    assert lab.server.store.model(stopped["hash"])["stopped"]  # the best weights are kept
    assert lab.stop(job)[1]["state"] == "stopped"
    assert lab.finished()["state"] == "done"


@pytest.mark.parametrize(
    ("seed", "message"), [(CRASH, "the training blew up"), (DIE, "exit code 3")]
)
def test_a_crashed_job_fails_with_a_readable_error(lab, seed, message):
    status = lab.finished(seed)
    assert status["state"] == "failed" and message in status["error"] and status["hash"] is None
    assert lab.finished()["state"] == "done"


def test_stop_works_when_training_hangs(tmp_path):
    with serving(tmp_path, grace=0.3) as lab:
        job = lab.train(HANG)[1]["job"]
        lab.wait(job, lambda s: s["progress"])
        lab.stop(job)
        assert lab.get("/api/status")[0] == 200
        assert lab.wait(job)["state"] == "stopped"
        assert lab.server.jobs.get(job)._process.poll() is not None


def test_closing_the_server_ends_the_training(tmp_path):
    with serving(tmp_path, grace=0.3) as lab:
        job = lab.train(HANG)[1]["job"]
        lab.wait(job, lambda s: s["progress"])
        process = lab.server.jobs.get(job)._process
    assert process.poll() is not None


def test_the_worker_ends_when_the_server_dies(tmp_path):
    job = {"trainer": "test_lab_fake_trainer:train", "setup": SETUP, "model": "linear",
           "seed": HANG, "data": {"source": "generated", "noise": 0, "seed": 0},
           "runs_dir": str(tmp_path)}  # fmt: skip
    worker = subprocess.Popen(
        [sys.executable, "-m", "knode_lab.worker"],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        env={**os.environ, **ENV},
    )
    worker.stdin.write(json.dumps(job).encode() + b"\n")
    worker.stdin.flush()
    assert b"progress" in worker.stdout.readline()
    worker.stdin.close()  # what the death of the server does to the pipe
    assert worker.wait(5) == 1
    worker.stdout.close()


def test_command_line():
    process = subprocess.Popen(
        [sys.executable, "-c", "from knode_lab.server import main; main()", "--port", "0",
         "--no-browser"],
        stdout=subprocess.PIPE,
        text=True,
        env={**os.environ, **ENV},
    )  # fmt: skip
    try:
        url = process.stdout.readline().split()[3]
        assert url.startswith("http://127.0.0.1:")
        connection = http.client.HTTPConnection(url[7:-1], timeout=10)
        connection.request("GET", "/api/status")
        assert json.loads(connection.getresponse().read())["lab"]
        connection.close()
        process.terminate()
        assert process.wait(5) == 0
    finally:
        process.kill()
        process.stdout.close()


def test_adapter_to_the_training_code(monkeypatch, tmp_path):
    calls = []

    def run(setup, model, seed, data, on_progress, should_stop, *, runs_dir=None):
        calls.append((setup, model, seed, data, runs_dir))
        return {"hash": "0"}

    stub = ModuleType("knode.runs")
    stub.train = run
    monkeypatch.setitem(sys.modules, "knode.runs", stub)
    assert trainer.train(SETUP, "linear", 1, {}, None, None, tmp_path) == {"hash": "0"}
    assert calls == [(SETUP, "linear", 1, {}, tmp_path)]
    monkeypatch.setitem(sys.modules, "knode.runs", None)
    with pytest.raises(RuntimeError, match="training code is not available"):
        trainer.train(SETUP, "linear", 1, {}, None, None, tmp_path)
