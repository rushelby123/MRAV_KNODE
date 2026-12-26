"""The runs on disk, runs/<hash>/{model.json, name.json}, and their export."""

from __future__ import annotations

import csv
import io
import json
import math
import os
import re
import tempfile
from pathlib import Path

from knode_drone.setup import key

HASH = re.compile(r"[0-9a-f]{12}")
HORIZONS = (0.1, 0.5, 1.0, 2.0)
_LISTED = ("hash", "name", "setup", "model", "seed", "seconds", "metrics", "commit")


def finite(value):
    """The same data with null in place of NaN and infinity, which are not JSON."""
    if isinstance(value, dict):
        return {k: finite(v) for k, v in value.items()}
    if isinstance(value, list):
        return [finite(v) for v in value]
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value


def _read(path: Path):
    """The JSON in a file, or None if it is missing, half-written or not JSON."""
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError, RecursionError):
        return None


class Store:
    def __init__(self, root: Path):
        self.root = Path(root)

    def _folder(self, identifier: str) -> Path | None:
        # Twelve hex digits only: nothing else ever becomes a path.
        return self.root / identifier if HASH.fullmatch(identifier) else None

    def model(self, identifier: str) -> dict | None:
        """The exported model of a run, if the folder holds a complete one."""
        folder = self._folder(identifier)
        found = folder and _read(folder / "model.json")
        try:
            if found["hash"] != identifier or not isinstance(found["model"], str):
                return None
            key(found["setup"])
            if not isinstance(found["metrics"], dict):
                return None
        except (KeyError, TypeError, ValueError, ArithmeticError, AttributeError):
            return None
        return finite(found)

    def _record(self, exported: dict) -> dict:
        saved = _read(self.root / exported["hash"] / "name.json")
        name = saved.get("name") if isinstance(saved, dict) else None
        return {
            "hash": exported["hash"],
            "name": name if isinstance(name, str) else "",
            "setup": exported["setup"],
            "model": exported["model"],
            "seed": exported.get("seed"),
            "seconds": exported.get("seconds"),
            "metrics": exported["metrics"],
            "commit": exported.get("commit"),
            "data": exported.get("data"),
        }

    def record(self, identifier: str) -> dict | None:
        found = self.model(identifier)
        return found and self._record(found)

    @staticmethod
    def listed(record: dict) -> dict:
        data = record.get("data")
        noise = data.get("noise", 0) if isinstance(data, dict) else 0
        return {k: record[k] for k in _LISTED} | {"noise": noise}

    def records(self) -> list[dict]:
        """Every complete run, oldest first."""
        aged = []
        try:
            folders = list(self.root.iterdir())
        except OSError:
            return []
        for folder in folders:
            record = self.record(folder.name)
            if record:
                try:
                    age = (folder / "model.json").stat().st_mtime
                except OSError:
                    continue
                aged.append((age, record["hash"], record))
        return [record for *_, record in sorted(aged, key=lambda a: a[:2])]

    def find(self, setup_key: str, model: str, preferred: str | None = None) -> dict | None:
        """The model for a setup: the preferred run if it still fits, else the newest."""
        matches = [
            r["hash"]
            for r in self.records()
            if r["model"] == model and key(r["setup"]) == setup_key
        ]
        if not matches:
            return None
        return self.model(preferred if preferred in matches else matches[-1])

    def rename(self, identifier: str, name: str) -> dict | None:
        if not self.record(identifier):
            return None
        folder = self._folder(identifier)
        handle, partial = tempfile.mkstemp(dir=folder, prefix=".name-")
        try:
            with os.fdopen(handle, "w", encoding="utf-8") as file:
                json.dump({"name": name}, file)
            os.replace(partial, folder / "name.json")
        finally:
            Path(partial).unlink(missing_ok=True)
        return self.record(identifier)


def _cell(value) -> str:
    if value is None:
        return ""
    if isinstance(value, int | float):
        return str(value)
    text = str(value)
    # A leading quote stops a spreadsheet from reading a text cell as a formula.
    return "'" + text if text.startswith(("=", "+", "-", "@", "\t", "\r")) else text


def _error(record: dict, metric: str, horizon: float):
    try:
        at = record["metrics"]["horizons"].index(horizon)
        return record["metrics"]["free"]["model"][metric][at]
    except (KeyError, TypeError, ValueError, IndexError, AttributeError):
        return None


def to_csv(records: list[dict]) -> str:
    out = io.StringIO()
    writer = csv.writer(out, quoting=csv.QUOTE_ALL, lineterminator="\n")
    errors = [(m, h) for h in HORIZONS for m in ("linear", "angular")]
    writer.writerow(
        ["hash", "name", "setup", "model", "seed", "data_source", "data_noise", "data_seed"]
        + ["seconds", "commit"]
        + [f"{m}_{h:g}s" for m, h in errors]
    )
    for r in records:
        data = r["data"] if isinstance(r["data"], dict) else {}
        row = [r["hash"], r["name"], key(r["setup"]), r["model"], r["seed"]]
        row += [data.get("source"), data.get("noise"), data.get("seed"), r["seconds"], r["commit"]]
        writer.writerow([_cell(v) for v in row + [_error(r, m, h) for m, h in errors]])
    return out.getvalue()
