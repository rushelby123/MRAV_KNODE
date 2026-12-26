# knode

![A simulated hexarotor. Left to the same commands, the physics model leaves the real drone and the corrected one stays with it. Then the drone is pushed, and the estimated push is compared with the true one](docs/images/lab.gif)

Take an imperfect physics model and some logs, and learn only the part that is missing:

    x_dot = f_physics(x, u) + residual(x, u, z)

`z` are measured signals that the physics ignores, such as the battery voltage. The library works for any
system you can write as `x_dot = f(x, u)`; the lab shows it on two simulated drones.

## Try the lab

Download [`web/index.html`](web/index.html) and open it: no server, no network. The solid drone is the truth, the
ghosts are predictions. Change what the model gets wrong, push the drone, compare the learned models.

To train models for your own settings:

```bash
uv run knode-lab        # opens the page, trains on your CPU, listens on 127.0.0.1 only
```

Longer video, with the true and the estimated external wrench: [`docs/images/lab.mp4`](docs/images/lab.mp4).

## Install

```bash
git clone https://github.com/rushelby123/MRAV_KNODE && cd MRAV_KNODE
uv sync --extra dev        # CPU only, Python 3.11 or later
uv run pytest
```

## Minimal example

```python
import torch
from knode import Dataset, HybridModel, Trajectory


def physics(x, u):  # a pendulum, without its friction
    return torch.stack([x[..., 1], -9.81 * torch.sin(x[..., 0]) + u[..., 0]], -1)


def record(seed, n=500, dt=0.02):  # stand-in for your logs: the real one has friction
    torch.manual_seed(seed)
    x, u = [2 * torch.rand(2) - 1], torch.randn(n // 25, 1).repeat_interleave(25, 0)
    for uk in u[:-1]:
        x_dot = physics(x[-1], uk) - torch.tensor([0.0, 0.5]) * x[-1]
        x.append(x[-1] + dt * x_dot)
    return Trajectory(torch.stack(x), u, dt)


model = HybridModel(physics, state_dim=2, input_dim=1)
model.fit(Dataset([record(s) for s in range(8)]), horizon=10, max_epochs=20)
x_next = model.step([0.5, 1.0], [0.0], dt=0.02)
model.save("model.pt")
```

Extra signals are declared by name, `HybridModel(..., extra=["voltage"])`, and passed to
`step(x, u, extra, dt)`. A `Branch` says which states a network reads and which derivatives it
corrects. [`examples/pendulum.py`](examples/pendulum.py) is a complete case: on recordings never used
for training, the error after 2 s goes from 0.59 to 0.003 rad.

## Results

Velocity error [m/s] at the end of a prediction, on simulated flights never used for training, without
sensor noise. Networks: mean over 3 seeds. "Paper network" is the architecture of the paper, 64 ReLU per branch.

| Drone and what the physics misses | Horizon | Physics | Linear residual | Linear + network | Paper network |
|---|---|---:|---:|---:|---:|
| Hexarotor, wrong mass, inertia, rotors (MG-1) | 0.5 s | 0.13 | 0.000006 | 0.000006 | 0.065 |
| | 2 s | 2.1 | 0.00001 | 0.00002 | 2.1 |
| Hexarotor MG-1, noisy sensors | 0.5 s | 0.14 | 0.068 | 0.068 | 0.13 |
| | 2 s | 2.2 | 0.58 | 0.58 | 2.4 |
| Quadrotor, battery, thrust curve, limits, drag | 0.5 s | 1.9 | 0.12 | **0.049** | 0.055 |
| | 2 s | 15 | 1.1 | **0.27** | 0.32 |

- **Wrong parameters do not need a network.** Their effect is linear in the state and the thrusts, so least
  squares recovers it, in about 5 s. The network adds nothing, and the lab says so.
- **Nonlinear effects do.** With a battery and a quadratic thrust curve the network cuts the error of the
  linear residual by 59% at 0.5 s and by 75% at 2 s.
- **Hidden states need a state.** With a 0.03 s motor lag and little drag, the networks of the paper take the lag for
  negative damping and are off by 8.5 m/s after 2 s. With the motor speeds estimated as extra states, and a lag
  learned from the data (0.032 s), the error is 0.62 m/s. A short history of commands does about as well.
- **The learned model also improves the estimate of an external push.** In the video, the force error goes from
  0.54 to 0.06 N and the torque error from 0.09 to 0.01 N m. That run has no sensor noise: on the recorded
  flights, with the original thesis weights, noise of 0.005 on the velocities almost cancels the gain in force.

All tables, rotation errors included: [`results/lab.md`](results/lab.md), from `experiments/export_models.py`.
The earlier study on the battery, with position errors: [`results/battery.md`](results/battery.md).
Motor lag: [`results/motor_lag.md`](results/motor_lag.md) and, with little drag,
[`results/motor_lag_drag0.002.md`](results/motor_lag_drag0.002.md).

## Limits

- Everything is validated in simulation, not on a real drone. A realistic picture is not validation: the
  scene only draws what the simulators compute. The quadrotor parameters are plausible, not identified.
- The hexarotor takes the rotor thrusts as input, as in the paper; on a real one they must be estimated.
- A network without memory cannot recover hidden states: the motor lag works because its form, a first-order
  filter, is given and only its time constant is learned.
- Predictions are not told about a push: while it lasts, every model drifts.
- The physics must be written with PyTorch operations, and the sampling time must be uniform.

## From robot logs to a model

[`ros2/`](ros2/README.md) has a node that records a flight, a converter from rosbag to dataset, and a
node that publishes predictions in real time. Tried in a ROS 2 Jazzy container with the simulated drone.

## Paper and related work

The method comes from *External-Wrench Estimation for Aerial Robots Exploiting a Learned Model*,
ICUAS 2025 ([arXiv:2504.08156](https://arxiv.org/abs/2504.08156)). **Coming from the paper?** Its
original code is in [`paper/`](paper/README.md).

- [KNODE](https://arxiv.org/abs/2010.03415) introduced knowledge-based neural ODEs, and
  [KNODE-MPC](https://arxiv.org/abs/2109.04821) applied them to a quadrotor.
- [SciML](https://sciml.ai) (Universal Differential Equations, Julia),
  [Diffrax](https://github.com/patrick-kidger/diffrax) (JAX) and
  [torchdiffeq](https://github.com/rtqichen/torchdiffeq) (PyTorch) are general solvers and far more
  complete. If you need stiff or adaptive integration, use them.
- What is different here is the path from robot logs to a hybrid model: held inputs, extra measured
  signals, splits by whole flight, multi-step training on CPU, and ROS 2 at both ends.

## License

Apache-2.0.
