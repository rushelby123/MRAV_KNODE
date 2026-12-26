import importlib.util
import math
from pathlib import Path

import pytest
import torch
from torchdiffeq import odeint

from knode import Branch, Dataset, HybridModel, Trajectory, rk4_step


def swing(x):
    return torch.stack([x[..., 1], -torch.sin(x[..., 0])], -1)


def integrate(steps, total=2.0):
    x = torch.tensor([1.0, 0.0], dtype=torch.float64)
    for _ in range(steps):
        x = rk4_step(swing, x, total / steps)
    return x


def test_rk4_converges_with_order_four():
    exact = integrate(4000)
    errors = [(integrate(n) - exact).norm().item() for n in (20, 40, 80, 160)]
    orders = [math.log2(a / b) for a, b in zip(errors, errors[1:], strict=False)]
    assert all(3.8 < order < 4.2 for order in orders)


def test_rk4_agrees_with_torchdiffeq():
    start = torch.tensor([1.0, 0.0], dtype=torch.float64)
    times = torch.tensor([0.0, 2.0], dtype=torch.float64)
    reference = odeint(lambda t, x: swing(x), start, times, rtol=1e-10, atol=1e-12)[-1]
    assert torch.allclose(integrate(400), reference, atol=1e-8)


def oscillator(x, u):
    return torch.stack([x[..., 1], -x[..., 0] + u[..., 0]], -1)


def recording(n=60, extra=None, seed=0):
    g = torch.Generator().manual_seed(seed)
    x, u = torch.randn(n, 2, generator=g), torch.randn(n, 1, generator=g)
    return Trajectory(x, u, 0.05, None if extra is None else torch.randn(n, extra, generator=g))


def test_untrained_model_is_the_physics_model():
    model = HybridModel(oscillator, 2, 1)
    x, u = torch.randn(5, 2), torch.randn(5, 1)
    expected = rk4_step(lambda s: oscillator(s, u), x, 0.05)
    assert torch.equal(model.step(x, u, dt=0.05), expected)


def test_branch_corrects_only_its_own_outputs():
    model = HybridModel(oscillator, 2, 1, branches=[Branch((1,), (1,))])
    torch.nn.init.ones_(model.nets[0][-1].weight)
    out = model.residual(torch.randn(8, 2), torch.randn(8, 1), torch.zeros(8, 0))
    assert torch.all(out[:, 0] == 0) and torch.any(out[:, 1] != 0)
    with pytest.raises(ValueError):
        HybridModel(oscillator, 2, 1, branches=[Branch((0,), (1,)), Branch((1,), (1,))])


def test_split_keeps_recordings_whole():
    data = Dataset([recording(seed=s) for s in range(10)])
    train, held_out = data.split(0.2)
    assert (len(train), len(held_out)) == (8, 2)
    assert not {id(t) for t in train.trajectories} & {id(t) for t in held_out.trajectories}


def test_windows_never_cross_recordings():
    a, b = recording(30, seed=1), recording(40, seed=2)
    windows = Dataset([a, b]).windows(10)
    assert len(windows) == 20 + 30
    x, u, _ = windows.batch(torch.tensor([19, 20]))
    assert torch.equal(x[:, 0], a.x[19:30]) and torch.equal(x[:, 1], b.x[:11])
    assert torch.equal(u[:, 1], b.u[:10])


def test_bad_data_is_rejected():
    with pytest.raises(ValueError, match="NaN"):
        Trajectory(torch.full((3, 2), torch.nan), torch.zeros(3, 1), 0.1)
    with pytest.raises(ValueError, match="shape"):
        Trajectory(torch.zeros(3, 2), torch.zeros(4, 1), 0.1)
    model = HybridModel(oscillator, 2, 1, extra=["voltage"])
    with pytest.raises(ValueError, match="voltage"):
        model.step(torch.zeros(2), torch.zeros(1))
    with pytest.raises(ValueError, match="voltage"):
        model.fit(Dataset([recording(), recording()]), horizon=1)


def test_save_and_load(tmp_path):
    data = Dataset([recording(extra=1, seed=s) for s in range(3)])
    model = HybridModel(oscillator, 2, 1, extra=["voltage"], hidden=(8, 8))
    model.fit(data, horizon=2, max_epochs=2)
    model.save(tmp_path / "m.pt")
    again = HybridModel.load(tmp_path / "m.pt", physics=oscillator)
    x, u, z = torch.randn(4, 2), torch.randn(4, 1), torch.randn(4, 1)
    assert torch.equal(model.step(x, u, z, 0.05), again.step(x, u, z, 0.05))
    with pytest.raises(ValueError, match="physics"):
        HybridModel.load(tmp_path / "m.pt")


def test_hybrid_beats_physics_on_unseen_pendulum_recordings():
    path = Path(__file__).parents[1] / "examples" / "pendulum.py"
    spec = importlib.util.spec_from_file_location("pendulum", path)
    pendulum = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(pendulum)
    results = pendulum.main()
    for horizon, error in results["physics"].items():
        assert results["hybrid"][horizon] < 0.5 * error, horizon
