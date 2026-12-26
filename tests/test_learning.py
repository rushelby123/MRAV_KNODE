import numpy as np
import torch

from knode_drone import Effects, NominalModel, RealModel, fly
from knode_drone.learning import make_model, to_trajectory


def test_differentiable_physics_matches_the_nominal_simulator():
    trajectory = to_trajectory(fly(NominalModel(), "aggressive", 1.0))
    model = make_model("voltage")  # untrained: exactly the physics
    predicted = model.rollout(
        trajectory.x[0], trajectory.u[:-1], trajectory.extra[:-1], trajectory.dt
    )
    # MuJoCo uses a first-order integrator at 1 ms, this is RK4 at 4 ms.
    assert (predicted - trajectory.x)[:, :6].abs().max() < 2e-2


def test_voltage_is_the_only_battery_information_given_to_the_model():
    flight = fly(RealModel(), "hover", 0.5, soc=0.5)
    trajectory = to_trajectory(flight)
    assert trajectory.x.shape[1] == 13 and trajectory.u.shape[1] == 4
    assert np.allclose(trajectory.extra[:, 0], flight.voltage)
    assert to_trajectory(flight, voltage=False).extra.shape[1] == 0


def test_simulators_share_the_same_learning_state():
    a = to_trajectory(fly(NominalModel(), "circle", 0.1))
    b = to_trajectory(fly(RealModel(effects=Effects.none()), "circle", 0.1))
    assert torch.allclose(a.x[0], b.x[0])
