"""The equations of the page, written as in web/explainer/content.json, against the code."""

import numpy as np
import pytest

from knode_drone.hexarotor import HexaParams, allocation
from knode_drone.observer import observe
from knode_drone.platforms import make_model_dynamics
from knode_drone.rigid import residual_acceleration, rigid_body
from knode_drone.rotations import quat_to_matrix
from knode_drone.setup import PRESETS

TRUE, NOMINAL = (make_model_dynamics(PRESETS[n]) for n in ("perfect", "MG-1"))
Z = np.array([0.0, 0.0, 1.0])


def skew(a):
    return np.array([[0, -a[2], a[1]], [a[2], 0, -a[0]], [-a[1], a[0], 0]])


def turn_about(axis, angle):
    cross = skew(axis)
    return np.eye(3) + np.sin(angle) * cross + (1 - np.cos(angle)) * cross @ cross


def random_state(rng):
    q = rng.normal(size=4)
    return np.concatenate([rng.normal(size=6), q / np.linalg.norm(q), 2 * rng.normal(size=3)])


def page_allocation(params, rot):
    """Equation (3) of the paper. k = -1 for counter-clockwise; c_d = c_t / c_f as in the code."""
    columns = []
    for i in range(6):
        k, angle = (-1 if i % 2 == 0 else 1), i * np.pi / 3
        about_arm = np.array([np.cos(angle), np.sin(angle), 0.0])
        tilt = k * params.tilt  # rotation about the arm of the rotor
        axis = turn_about(about_arm, tilt) @ Z
        lever = params.arm * about_arm
        torque = (skew(lever) + k * params.c_t / params.c_f * np.eye(3)) @ axis
        columns.append(np.concatenate([rot @ axis, torque]))
    return np.array(columns).T


def ftilde(dynamics, x, w_a, w_e):
    """Equations (8) and (10): forces in the world frame, torques in the body frame."""
    inertia = np.diag(dynamics.inertia)
    big = np.block([[dynamics.mass * np.eye(3), np.zeros((3, 3))], [np.zeros((3, 3)), inertia]])
    omega = x[10:13]
    h = np.concatenate([dynamics.mass * dynamics.gravity * Z, np.cross(omega, inertia @ omega)])
    return np.linalg.solve(big, -h + w_a + w_e)


@pytest.mark.parametrize("seed", range(20))
def test_allocation_and_model_match_the_code(seed):
    rng = np.random.default_rng(seed)
    x, gamma, w_body = random_state(rng), rng.uniform(0, 10, 6), rng.normal(size=6)
    rot = quat_to_matrix(x[6:10])
    frame = np.block([[rot, np.zeros((3, 3))], [np.zeros((3, 3)), np.eye(3)]])
    grid = page_allocation(HexaParams(), rot)
    assert np.allclose(grid, frame @ allocation(HexaParams()), atol=1e-12)
    for dynamics in (TRUE, NOMINAL):
        dx = dynamics(x, gamma, w_body)
        w_a = frame @ dynamics.wrench(gamma)
        expected = ftilde(dynamics, x, w_a, frame @ w_body)
        assert np.allclose(np.concatenate([dx[3:6], dx[10:13]]), expected, atol=1e-10)
    # (7b): the quaternion turns as R [omega]_x.
    step = 1e-6
    ahead, behind = (quat_to_matrix(x[6:10] + s * step * dx[6:10]) for s in (1, -1))
    assert np.allclose((ahead - behind) / (2 * step), rot @ skew(x[10:13]), atol=1e-7)


@pytest.mark.parametrize("seed", range(20))
def test_the_model_written_out_equals_the_compact_one(seed):
    """Screen 6 of the page: every term of f~ on its own, against M^-1 (-h + G gamma + w_e)."""
    rng = np.random.default_rng(100 + seed)
    params, x, speed = HexaParams(), random_state(rng), rng.uniform(-60, 60, 6)
    rot, omega, push, twist = (
        quat_to_matrix(x[6:10]),
        x[10:13],
        rng.normal(size=3),
        rng.normal(size=3),
    )
    gamma = params.c_f * np.abs(speed) * speed
    mass, inertia, gravity = NOMINAL.mass, np.diag(NOMINAL.inertia), NOMINAL.gravity
    force, torque = np.zeros(3), np.zeros(3)
    for i in range(6):
        k, angle = (-1 if i % 2 == 0 else 1), i * np.pi / 3
        about_arm, c_d = np.array([np.cos(angle), np.sin(angle), 0.0]), params.c_t / params.c_f
        axis = turn_about(about_arm, k * params.tilt) @ Z
        force += gamma[i] * axis
        torque += gamma[i] * (skew(params.arm * about_arm) + k * c_d * np.eye(3)) @ axis
    upper = -gravity * Z + rot @ force / mass + push / mass
    lower = np.linalg.solve(inertia, torque - np.cross(omega, inertia @ omega) + twist)
    w_a = page_allocation(params, rot) @ gamma
    compact = ftilde(NOMINAL, x, w_a, np.concatenate([push, twist]))
    assert np.allclose(np.concatenate([upper, lower]), compact, rtol=1e-12, atol=1e-10)


def test_residual_becomes_an_acceleration_in_one_place():
    rng = np.random.default_rng(1)
    x, gamma, r = random_state(rng), rng.uniform(0, 10, 6), rng.normal(size=6)
    added = NOMINAL(x, gamma, residual=r) - NOMINAL(x, gamma)
    phi = residual_acceleration(NOMINAL, x[6:10], r)
    assert np.allclose(np.concatenate([added[3:6], added[10:13]]), phi, atol=1e-12)


@pytest.mark.parametrize("learned", [False, True], ids=["MO", "NeMO"])
def test_the_observer_reaches_the_limit_of_the_page(learned):
    """w_hat -> w_e + M (phi - phi_theta), with M nominal and phi_theta = 0 for the MO."""
    rng = np.random.default_rng(3)
    x = random_state(rng)
    x[10:13] = 0  # no rotation, and thrusts that cancel the torque: every term stays constant
    push = np.array([1.0, -2.0, 0.5, 0.0, 0.0, 0.0])
    gamma = np.linalg.solve(TRUE.allocation, [0.5, -0.3, 25.0, 0, 0, 0])
    states = [x]
    for _ in range(400):
        states.append(TRUE.step(states[-1], gamma, push))
    states = np.array(states)
    inputs = np.tile(gamma, (len(states), 1))
    r = np.array([0.3, 0.1, -0.6, 0.02, -0.01, 0.03]) if learned else None
    held = None if r is None else np.tile(r, (len(states), 1))
    estimate = observe(NOMINAL, states, inputs, residual=held)[-1]
    real, model = TRUE(x, gamma, push), NOMINAL(x, gamma, push)
    phi = (real - model)[[3, 4, 5, 10, 11, 12]]
    assert np.abs(phi[:3]).max() > 0.1  # the wrong model does miss something
    if learned:
        phi = phi - residual_acceleration(NOMINAL, x[6:10], r)
    inertia = np.concatenate([np.full(3, NOMINAL.mass), NOMINAL.inertia])
    rot = quat_to_matrix(x[6:10])
    missing = inertia * phi
    expected = push + np.concatenate([rot.T @ missing[:3], missing[3:]])
    assert np.allclose(estimate, expected, atol=1e-8)


def test_the_push_is_misread_by_the_wrong_mass():
    """The part of the residual that flights without a push cannot teach."""
    push = np.array([2.0, 0, 0, 0, 0, 0.4])
    x = random_state(np.random.default_rng(5))
    x[10:13] = 0
    change = rigid_body(x, push, TRUE.mass, TRUE.inertia, 0.0)
    seen = (
        np.concatenate([np.full(3, NOMINAL.mass), NOMINAL.inertia]) * change[[3, 4, 5, 10, 11, 12]]
    )
    assert np.linalg.norm(seen[:3]) / 2.0 == pytest.approx(0.975)
    assert seen[5] / 0.4 == pytest.approx(1.035)


def test_hover_identity_and_paper_parameters():
    c, w0 = 0.3, 5.0
    w = np.linspace(0, 12, 50)
    assert np.allclose(c * w**2, c * w0**2 + 2 * c * w0 * (w - w0) + c * (w - w0) ** 2)
    # Tilted rotors give six independent directions, parallel ones only four.
    paper = HexaParams(c_t=0.0203, c_f=1.0)
    parallel = HexaParams(c_t=0.0203, c_f=1.0, tilt=0.0)
    assert np.linalg.matrix_rank(allocation(paper), tol=1e-6) == 6
    assert np.linalg.matrix_rank(allocation(parallel), tol=1e-6) == 4
