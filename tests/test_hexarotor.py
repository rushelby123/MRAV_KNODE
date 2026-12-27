import json

import numpy as np
import pytest
import torch

from knode.integrators import rk4_step
from knode_drone import DroneParams, NominalModel, RealModel, replay
from knode_drone.hexarotor import (
    MANEUVERS,
    HexaParams,
    RealHexarotor,
    allocation,
    believed,
    model_dynamics,
    reference,
)
from knode_drone.learning import to_trajectory
from knode_drone.platforms import _QuadrotorModel, fly_setup, make_model_dynamics, make_real, pulses
from knode_drone.recorded import load_recorded
from knode_drone.residuals import residual_function, twist_errors
from knode_drone.rigid import matrix_to_quat, normalize, rigid_body, to_body, to_world
from knode_drone.rotations import quat_to_matrix
from knode_drone.setup import EFFECTS, PRESETS, Setup, key, run_hash
from knode_drone.thesis import load_thesis_model

P = HexaParams()
HOVER = np.full(6, P.hover_thrust)


def hexa(**effects):
    return make_real({"platform": "hexarotor", "effects": effects})


def turned_state(vel=(0, 0, 0), omega=(0, 0, 0)):
    """Yaw of 90 degrees: body x is world y, so a wrong frame cannot go unnoticed."""
    h = np.sqrt(0.5)
    return np.array([0, 0, 2, *vel, h, 0, 0, h, *omega], dtype=float)


# --- Setup


def test_key_is_canonical():
    a = Setup("hexarotor", {"tilt": 0.05, "mass": -0.0250000001, "arm": 0.0}, {"air_drag": 1.0})
    assert key(a) == (
        '{"effects":{"air_drag":1},"errors":{"mass":-0.025,"tilt":0.05},"platform":"hexarotor"}'
    )
    assert key(a) == key(json.loads(json.dumps(a.to_dict()))) == key(json.loads(key(a)))
    assert key(Setup(errors={"mass": -1e-9})) == key(PRESETS["perfect"])
    assert '"mass":0.000001}' in key(Setup(errors={"mass": 1e-6}))  # never 1e-06
    assert '"mass":0.007813}' in key(Setup(errors={"mass": 2**-7}))  # exact tie, as toFixed in JS


def test_run_hash_depends_on_everything():
    data = {"source": "generated", "noise": 0, "seed": 0}
    base = run_hash(PRESETS["MG-1"], data, "linear", 0)
    assert len(base) == 12
    others = [
        run_hash(PRESETS["MG-2"], data, "linear", 0),
        run_hash(PRESETS["MG-1"], data | {"noise": 1}, "linear", 0),
        run_hash(PRESETS["MG-1"], data, "paper", 0),
        run_hash(PRESETS["MG-1"], data, "linear", 1),
    ]
    assert len({base, *others}) == 5


def test_setup_rejects_what_the_platform_does_not_support():
    for bad in (
        {"platform": "hexarotor", "effects": {"battery": 0.5}},
        {"platform": "quadrotor", "errors": {"tilt": 0.1}},
        {"platform": "hexarotor", "effects": {"air_drag": -1}},
        {"platform": "hexarotor", "errors": {"mass": float("nan")}},
        {"platform": "car"},
        {"platform": "hexarotor", "error": {}},
    ):
        with pytest.raises(ValueError):
            Setup.from_dict(bad)


# --- Frames and rigid body


def test_rotations_agree_with_the_matrices():
    q = np.random.default_rng(0).normal(size=(200, 4))
    q /= np.linalg.norm(q, axis=1, keepdims=True)
    rot = np.array([quat_to_matrix(a) for a in q])
    v = np.random.default_rng(1).normal(size=(200, 3))
    assert np.allclose(to_world(q, v), np.einsum("nij,nj->ni", rot, v))
    assert np.allclose(to_body(q, v), np.einsum("nji,nj->ni", rot, v))
    again = matrix_to_quat(rot)
    assert np.allclose(np.abs((again * q).sum(1)), 1)


def test_dynamics_is_batched_and_differentiable():
    f = make_model_dynamics(PRESETS["MG-1"])
    x = load_recorded(split="free")[0].state[:50]
    u = np.random.default_rng(0).uniform(0, 10, (50, 6))
    batch = f(x, u, u / 10, u / 20)
    assert np.allclose(batch, [f(a, b, b / 10, b / 20) for a, b in zip(x, u, strict=True)])
    r = torch.zeros(50, 6, dtype=torch.float64, requires_grad=True)
    out = f(torch.tensor(x), torch.tensor(u), torch.tensor(u / 10), r + torch.tensor(u / 20))
    assert np.allclose(out.detach(), batch)
    out.sum().backward()
    assert r.grad.abs().sum() > 0


def test_residual_is_a_body_wrench():
    f = model_dynamics(P)
    x = turned_state()
    dx = f(x, HOVER, None, np.array([P.mass, 0, 0, 0, 0, P.jz]))
    assert np.allclose(dx[3:6], [0, 1, 0], atol=1e-9)  # body x points along world y
    assert np.allclose(dx[10:13], [0, 0, 1], atol=1e-9)
    w_ext = np.array([P.mass, 0, 0, 0, 0, P.jz])
    assert np.allclose(dx, f(x, HOVER, w_ext))


# --- Hexarotor


def test_allocation_geometry():
    G = allocation(P)
    assert np.allclose(np.linalg.norm(G[:3], axis=0), 1)  # each rotor pushes along its axis
    assert np.allclose(G @ HOVER, [0, 0, P.mass * P.gravity, 0, 0, 0])
    assert np.linalg.matrix_rank(G) == 6  # fully actuated
    flat = allocation(believed(P, {"tilt": -1 + 1e-12}))
    assert np.allclose(flat[:3], [[0] * 6, [0] * 6, [1] * 6])
    assert np.allclose(flat[3], P.arm * np.sin(np.arange(6) * np.pi / 3))


def test_believed_parameters():
    b = believed(P, PRESETS["MG-1"].errors)
    assert b.mass == pytest.approx(2.73975)
    assert b.inertia == pytest.approx(P.inertia * 1.035)
    assert (b.tilt, b.arm) == pytest.approx((0.3665191, 0.3802305))
    assert b.c_t / b.c_f == pytest.approx(P.c_t / P.c_f * 0.8 / 1.2)


@pytest.mark.parametrize("maneuver", MANEUVERS)
def test_reference_derivatives(maneuver):
    h = 1e-5
    for t in np.linspace(0, 6, 13):
        before, now, after = (reference(maneuver, t + d) for d in (-h, 0, h))

        def slope(name, a=after, b=before):
            return (a[name] - b[name]) / (2 * h)

        assert np.allclose(slope("pos"), now["vel"], atol=1e-6)
        assert np.allclose(slope("vel"), now["acc"], atol=1e-6)
        skew = now["rot"].T @ slope("rot")
        assert np.allclose([skew[2, 1], skew[0, 2], skew[1, 0]], now["omega"], atol=1e-6)
        assert np.allclose(slope("omega"), now["domega"], atol=1e-6)


@pytest.mark.parametrize("maneuver", MANEUVERS)
def test_autopilot_tracks_inside_the_thrust_limits(maneuver):
    flight = fly_setup(Setup(effects={"saturation": 1}), maneuver, 3)
    path = np.array([reference(maneuver, t)["pos"] for t in flight.time])
    assert np.abs(flight.state[:, :3] - path).max() < 0.005
    assert flight.command.min() > 0 and flight.command.max() < P.max_thrust


def test_perfect_setup_equals_the_model():
    for platform, tolerance in (("hexarotor", 1e-12), ("quadrotor", 5e-3)):
        # The quadrotor is simulated by MuJoCo at 1 ms, the model by RK4 at 4 ms.
        flight = fly_setup(Setup(platform), "eight", 1)
        f, x = make_model_dynamics(Setup(platform)), flight.state[0]
        for u in flight.command[:-1]:
            x = f.step(x, u)
        assert np.abs(x - flight.state[-1]).max() < tolerance


def test_euler_alone_would_miss_by_centimetres():
    """Why Runge-Kutta: 2 s ahead, with the exact parameters, and one step per sample for both."""
    exact, dt = make_model_dynamics(PRESETS["perfect"]), 0.004
    missed = {}
    for name in ("circle", "eight", "aggressive"):
        flight = fly_setup(PRESETS["perfect"], name, 3.1)
        euler = rk4 = fine = flight.state[250]
        for u in flight.command[250:750]:
            euler, rk4 = normalize(euler + dt * exact(euler, u)), exact.step(rk4, u, dt=dt)
            for _ in range(4):
                fine = exact.step(fine, u, dt=dt / 4)
        missed[name] = [np.linalg.norm((x - fine)[:3]) for x in (euler, rk4)]
    assert [missed[n][0] for n in missed] == pytest.approx([0.013, 0.025, 0.038], rel=0.02)
    assert max(m[1] for m in missed.values()) < 1e-7


def test_errors_change_only_the_model_and_effects_only_the_drone():
    a, b = fly_setup(PRESETS["perfect"], "circle", 0.2), fly_setup(PRESETS["MG-2"], "circle", 0.2)
    assert np.array_equal(a.state, b.state)
    x, u = a.state[10], a.command[10]
    same = make_model_dynamics(PRESETS["D"])(x, u)
    assert np.array_equal(same, make_model_dynamics(PRESETS["perfect"])(x, u))


def derivative(real, x, thrust=HOVER, w_ext=(0,) * 6):
    return real.derivative(np.asarray(x, float), np.asarray(thrust, float), np.array(w_ext, float))


def test_air_drag_acts_on_the_world_velocity():
    x = turned_state(vel=(2, 0, 0), omega=(0, 0, 1))
    dx = derivative(hexa(air_drag=0.1), x)
    # Along world x, although body x points along world y. Rotating it as if it were a
    # body-frame force, as the thesis code does, would push along world y.
    assert np.allclose(dx[3:6], [-0.2 / P.mass, 0, 0], atol=1e-9)
    assert np.allclose(dx[10:13], [0, 0, -0.1 / P.jz], atol=1e-9)


def test_wind_is_a_world_force_and_payload_a_mass():
    dx = derivative(hexa(wind=2), turned_state())
    assert np.allclose(dx[3:6], [2 / P.mass, 0, 0], atol=1e-9)
    dx = derivative(hexa(payload=0.5), turned_state())
    assert np.allclose(dx[3:6], [0, 0, P.gravity * (P.mass / (P.mass + 0.5) - 1)], atol=1e-9)
    assert np.allclose(dx[10:13], 0, atol=1e-9)


def test_rotor_friction_is_a_lost_fraction():
    dx = derivative(hexa(rotor_friction=0.1), turned_state())
    assert dx[5] == pytest.approx(-0.1 * P.gravity)


def test_saturation_and_lag_of_the_hexarotor():
    real = hexa(saturation=1)
    real.step([-5, 0, 5, 9, 20, 100])
    assert np.allclose(real.thrust, [0, 0, 5, 9, P.max_thrust, P.max_thrust])
    real = hexa(motor_lag=0.05)
    for _ in range(round(0.05 / P.dt)):
        real.step(HOVER + 1)
    steps = round(0.05 / P.dt)
    assert real.thrust - HOVER == pytest.approx(1 - np.exp(-steps * P.dt / 0.05))
    assert np.array_equal(hexa().step(HOVER + 1), hexa(motor_lag=0).step(HOVER + 1))


def test_random_flights_are_reproducible():
    a, b, c = (fly_setup(Setup(), "random", 0.3, seed, excitation=1) for seed in (1, 1, 2))
    assert np.array_equal(a.state, b.state) and not np.allclose(a.command, c.command)
    assert np.ptp(a.command, axis=0).min() > 0


# --- Quadrotor


def test_quadrotor_model_is_the_nominal_model():
    flight = fly_setup(Setup("quadrotor"), "aggressive", 1)
    f, nominal = make_model_dynamics(Setup("quadrotor")), NominalModel()
    for x, u in zip(flight.state[::25], flight.command[::25], strict=True):
        rot = quat_to_matrix(x[6:10])
        force, torque = nominal.step(u, rot, x[3:6], x[10:13], 0.001)
        wrench = np.concatenate([rot.T @ force, torque])
        p = DroneParams()
        assert np.allclose(f(x, u), rigid_body(x, wrench, p.mass, p.inertia, p.gravity))
    pure = replay(nominal, flight.command, flight.state[0])
    assert np.abs(pure.state - flight.state).max() < 1e-9


def test_quadrotor_with_full_effects_is_the_existing_simulator():
    q = DroneParams(drag_lin=0.1, drag_ang=0.1)
    effects = dict(
        air_drag=0.1, quadratic_thrust=1, saturation=1, motor_lag=q.motor_tau, battery=0.6
    )
    flight = fly_setup({"platform": "quadrotor", "effects": effects}, "circle", 1)
    old = replay(RealModel(q), flight.command, flight.state[0], 0.6)
    for name in ("state", "voltage", "soc", "thrust"):
        assert np.allclose(getattr(flight, name), getattr(old, name), atol=1e-9)


@pytest.mark.parametrize("name", EFFECTS["quadrotor"])
def test_every_quadrotor_effect_changes_the_flight(name):
    u, start = np.array([0.9, 1.05, 0.95, 1.0]), turned_state(vel=(1, 0, 0), omega=(0, 0, 1))

    def fly(effects):
        real = make_real({"platform": "quadrotor", "effects": effects})
        real.reset(start)
        for _ in range(10):
            real.step(u)
        return real.state

    assert np.abs(fly({name: 0.5}) - fly({})).max() > 1e-4
    assert np.array_equal(fly({name: 0}), fly({}))


def test_quadrotor_effects_frames():
    def wrench(vel=(0, 0, 0), omega=(0, 0, 0), push=(0,) * 6, **strengths):
        x = turned_state(vel, omega)
        model = _QuadrotorModel(DroneParams(), strengths)
        model.w_ext = np.array(push, dtype=float)
        u = np.full(4, model.params.hover_command)
        return model.step(u, quat_to_matrix(x[6:10]), x[3:6], x[10:13], 0.001)

    assert np.allclose(wrench(vel=(2, 0, 0), air_drag=0.1)[0], [-0.2, 0, 9.81])
    assert np.allclose(wrench(omega=(0, 0, 1), air_drag=0.1)[1], [0, 0, -0.1])
    assert np.allclose(wrench(wind=2)[0], [2, 0, 9.81])
    assert np.allclose(wrench(rotor_friction=0.1)[0], [0, 0, 0.9 * 9.81])
    assert np.allclose(wrench(push=(1, 0, 0, 0, 0, 0))[0], [0, 1, 9.81])  # body x is world y


@pytest.mark.parametrize("platform", ["hexarotor", "quadrotor"])
def test_push_moves_the_drone_and_is_stored(platform):
    push = pulses((0.1, 0.4, [1, 0, 0, 0, 0, 0]))
    pushed, free = (fly_setup(Setup(platform), "hover", 0.6, wrench=w) for w in (push, None))
    assert pushed.wrench.max() == pytest.approx(1)
    assert not free.wrench.any() and np.all(pushed.wrench[:25] == 0)
    assert pushed.state[:, 3].max() > free.state[:, 3].max() + 0.01
    to_trajectory(pushed)  # the training data has no place for the wrench


# --- Recorded flights and old weights


def test_recorded_flights():
    train, main = load_recorded(), load_recorded("recorded-main")
    free, wrench = (load_recorded(split=s) for s in ("free", "wrench"))
    assert [len(s) for s in (train, main, free, wrench)] == [11, 11, 3, 7]
    assert all(f.state.shape == (2499, 13) for f in train + main + free + wrench)
    assert not any(f.wrench.any() for f in train + main + free)
    assert all(f.wrench.any() for f in wrench)
    with pytest.raises(ValueError, match="no 'free' flights"):
        load_recorded("recorded-main", "free")


@pytest.mark.parametrize("split", ["free", "wrench"])
def test_true_dynamics_reproduce_the_recordings(split):
    """With the two friction terms exactly as the thesis code writes them."""

    def friction(x, u, w_ext):
        # d1 * gamma straight from the wrench; d2 * v as if the world velocity were in body frame.
        return -0.001 * u - 0.001 * np.concatenate([x[..., 3:6], x[..., 10:13]], -1)

    flights = load_recorded(split=split)[:3]
    errors = twist_errors(model_dynamics(P), flights, friction, [0.5])
    assert errors["linear"][0] < 1e-4 and errors["angular"][0] < 1e-4
    if split == "wrench":  # without the rotor term they do not: this explains the 0.015 / 0.040
        errors = twist_errors(model_dynamics(P), flights, None, [0.5])
        assert errors["linear"][0] > 1e-3 and errors["angular"][0] > 1e-2


def test_main_recordings_have_no_friction():
    flights = load_recorded("recorded-main")[1:4]
    errors = twist_errors(model_dynamics(P), flights, None, [0.5])
    assert errors["linear"][0] < 1e-4 and errors["angular"][0] < 1e-4


# Table of KNODE_LAB_PLAN.md: horizon -> physics (linear, angular), network (linear, angular).
TABLE = {
    "free": {
        0.1: (0.0245, 0.0072, 0.0008, 0.0058),
        0.5: (0.1182, 0.0278, 0.0090, 0.0219),
        2.0: (0.7682, 0.1094, 0.4624, 0.0783),
    },
    "wrench": {
        0.1: (0.0247, 0.1595, 0.0023, 0.1585),
        0.5: (0.2287, 0.5899, 0.2045, 0.5825),
    },
}


@pytest.mark.parametrize("split", TABLE)
def test_old_weights_reproduce_the_table(split):
    flights = load_recorded(split=split)
    if split == "free":
        flights = load_recorded()[:1] + flights  # tests 0-3: test 0 is training flight 0
    dynamics, rows = make_model_dynamics(PRESETS["MG-1"]), TABLE[split]
    learned = residual_function(load_thesis_model())
    physics = twist_errors(dynamics, flights, None, list(rows))
    network = twist_errors(dynamics, flights, learned, list(rows))
    got = [physics["linear"], physics["angular"], network["linear"], network["angular"]]
    # Within 5%, plus half of the last digit printed in the table.
    assert np.array(got).T == pytest.approx(np.array(list(rows.values())), rel=0.05, abs=5e-5)


def test_thesis_model_is_in_the_exported_format():
    model = load_thesis_model()
    assert model["key"] == key(PRESETS["MG-1"]) == key(model["setup"])
    assert model["linear"] is None and model["lag"] is None and model["format"] == 1
    assert {"vw0", "f2", "t2"} < set(model["inputs"])
    r = residual_function(model)
    x, u = turned_state()[None], HOVER[None]
    tensors = r(torch.tensor(x), torch.tensor(u), torch.zeros(1, 6, dtype=torch.float64))
    assert np.allclose(r(x, u), tensors)
    step = rk4_step(lambda s: model_dynamics(P)(s, u, None, r), x, 0.004)
    assert np.isfinite(step).all()


def test_real_hexarotor_without_effects_is_the_model():
    x = turned_state(vel=(1, 2, 3), omega=(0.1, 0.2, 0.3))
    u = np.arange(6.0)
    assert np.allclose(derivative(RealHexarotor(), x, u), model_dynamics(P)(x, u))
