"""What identifies a problem to learn: platform, errors of the model, effects on the real drone."""

from __future__ import annotations

import hashlib
import json
import math
from collections.abc import Mapping
from dataclasses import dataclass, field
from decimal import ROUND_HALF_UP, Decimal

# Relative errors of the model: believed = true * (1 + error).
ERRORS = {
    "hexarotor": ("mass", "inertia", "tilt", "arm", "c_t", "c_f"),
    "quadrotor": ("mass", "inertia", "arm", "c_t", "c_f"),
}
_COMMON = ("air_drag", "rotor_friction", "saturation", "motor_lag", "payload", "wind")
EFFECTS = {
    "hexarotor": _COMMON,
    "quadrotor": (*_COMMON, "quadratic_thrust", "battery"),
}
# Allowed range of each strength. Zero always means off.
_RANGES = {
    "air_drag": (0, math.inf),
    "rotor_friction": (0, 1),
    "quadratic_thrust": (0, 1),
    "saturation": (0, 1),
    "motor_lag": (0, math.inf),
    "battery": (0, 1),
    "payload": (0, math.inf),
    "wind": (-math.inf, math.inf),
}


@dataclass(frozen=True)
class Setup:
    """`errors` change what the model believes, `effects` change what the real drone does."""

    platform: str = "hexarotor"
    errors: Mapping[str, float] = field(default_factory=dict)
    effects: Mapping[str, float] = field(default_factory=dict)

    def __post_init__(self):
        if self.platform not in ERRORS:
            raise ValueError(f"unknown platform {self.platform!r}")
        for kind, given, known in (
            ("error", self.errors, ERRORS[self.platform]),
            ("effect", self.effects, EFFECTS[self.platform]),
        ):
            for name, value in given.items():
                if name not in known:
                    raise ValueError(f"{self.platform} does not support the {kind} {name!r}")
                if not math.isfinite(value):
                    raise ValueError(f"{name} must be finite")
        for name, value in self.errors.items():
            if value <= -1:
                raise ValueError(f"the error on {name} must be greater than -1")
        for name, value in self.effects.items():
            low, high = _RANGES[name]
            if not low <= value <= high:
                raise ValueError(f"{name} must be between {low} and {high}")

    @classmethod
    def from_dict(cls, data: Mapping) -> Setup:
        unknown = set(data) - {"platform", "errors", "effects"}
        if unknown:
            raise ValueError(f"unknown keys in the setup: {sorted(unknown)}")
        return cls(
            data.get("platform", "hexarotor"),
            dict(data.get("errors") or {}),
            dict(data.get("effects") or {}),
        )

    def to_dict(self) -> dict:
        """Plain dictionary, without the values that count as zero."""
        return {
            "platform": self.platform,
            "errors": {k: v for k, v in self.errors.items() if _number(v) != "0"},
            "effects": {k: v for k, v in self.effects.items() if _number(v) != "0"},
        }

    def effect(self, name: str) -> float:
        return float(self.effects.get(name, 0.0))


def _number(value) -> str:
    """At most 6 decimals, no trailing zeros. Ties round away from zero, like toFixed in JS."""
    text = format(Decimal(value).quantize(Decimal("0.000001"), ROUND_HALF_UP), "f")
    text = text.rstrip("0").rstrip(".")
    return "0" if text in ("-0", "") else text


def _canonical(value) -> str:
    if isinstance(value, Mapping):
        items = (f"{json.dumps(k)}:{_canonical(value[k])}" for k in sorted(value))
        return "{" + ",".join(items) + "}"
    if isinstance(value, str):
        return json.dumps(value)
    return _number(value)


def key(setup: Setup | Mapping) -> str:
    """Canonical JSON of the setup."""
    if not isinstance(setup, Setup):
        setup = Setup.from_dict(setup)
    return _canonical(setup.to_dict())


def run_hash(setup: Setup | Mapping, data: Mapping, model: str, seed: int = 0) -> str:
    """Identifier. `data` holds source, noise, seed. Zeros are dropped only in the setup."""
    if not isinstance(setup, Setup):
        setup = Setup.from_dict(setup)
    if set(data) != {"source", "noise", "seed"}:
        raise ValueError("data must have exactly source, noise and seed")
    run = {"setup": setup.to_dict(), "data": data, "model": model, "seed": seed}
    return hashlib.sha256(_canonical(run).encode()).hexdigest()[:12]


_M = {"mass": -0.025, "inertia": 0.035}
_G1 = {"tilt": 0.05, "arm": -0.025, "c_t": -0.2, "c_f": 0.2}
_G2 = {"tilt": 0.1, "arm": -0.05, "c_t": -0.4, "c_f": 0.4}
_D = {"air_drag": 0.1, "rotor_friction": 0.1}

PRESETS = {
    "perfect": Setup(),
    "M": Setup(errors=_M),
    "G": Setup(errors=_G2),
    "MG-1": Setup(errors=_M | _G1),
    "MG-2": Setup(errors=_M | _G2),
    "D": Setup(effects=_D),
    "MGD": Setup(errors=_M | _G1, effects=_D),
    # Errors LARGER than those of the paper, chosen to make the effect visible on screen.
    "wrong-parameters": Setup(
        errors={"mass": -0.15, "inertia": 0.2, "tilt": 0.1, "arm": -0.05, "c_t": -0.2, "c_f": 0.2}
    ),
    # Exact parameters, but physics that the model does not have.
    "unknown-load": Setup(effects={"payload": 0.4, "air_drag": 0.1, "rotor_friction": 0.05}),
    "quadrotor-battery": Setup(
        "quadrotor",
        effects={"air_drag": 0.1, "quadratic_thrust": 1, "saturation": 1, "battery": 1},
    ),
}
# The fixed experiments of the page, in its order: title and what it shows.
EXPERIMENTS = {
    "wrong-parameters": "Wrong parameters",
    "unknown-load": "Unknown load",
    "quadrotor-battery": "Battery",
    "MG-1": "As in the paper",
}
