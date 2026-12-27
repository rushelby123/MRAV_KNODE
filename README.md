# knode

![Simulation of a hexarotor in two parts. From one start and with the same thrusts, the physics model ends 3.36 m from the real drone after 2 s, and the learned model stays on it. Then, while nobody pushes, the classical observer reports a force that does not exist and NeMO reports none; during a push of 4 N NeMO follows it](docs/images/lab.gif)

Take an imperfect physics model and some logs, and learn only the part that is missing:

    x_dot = f_physics(x, u) + residual(x, u, z)

`z` are measured signals that the physics ignores, such as the battery voltage. The library works for any
system you can write as `x_dot = f(x, u)`; the page shows it on two simulated drones.

## Install

```bash
git clone https://github.com/rushelby123/MRAV_KNODE && cd MRAV_KNODE
uv sync --extra dev        # CPU only, Python 3.11 or later
uv run pytest
```

## Open the page

Download [`web/index.html`](web/index.html) and open it: no server, no network. Fourteen screens explain the method, one
idea each. `Present` shows them as a talk of about 5 or 15 minutes, and `?` lists its keys. A simulator follows, with
three tabs:

- **Predict.** The real drone and the models start together and get the same commands. Who stays with it?
- **Estimate the wrench.** Push the drone, and compare what the classical observer and the learned one report.
- **Train your own.** Choose what the model gets wrong and train on your CPU, in one to three minutes. This tab needs
  the local lab:

```bash
uv run knode-lab        # opens the page, trains on your CPU, listens on 127.0.0.1 only
```

The clip above as a longer video: [`docs/images/lab.mp4`](docs/images/lab.mp4).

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

Everything is simulated, on test flights never used for training and without sensor noise. The model has two uses:

1. **Predict the motion.** Where is the drone after 2 s, knowing only its start and its commands?
2. **Estimate the external wrench**, the goal of the paper. What is pushing the drone? The classical momentum observer
   (MO) takes the errors of its physics model for a push. NeMO is the same observer with the learned model.

| What the physics model gets wrong | Physics | + linear fit | + network | MO | NeMO, linear fit | NeMO, network |
|---|---:|---:|---:|---:|---:|---:|
| **Wrong parameters**, larger errors than in the paper | 3.7 m | **< 0.1 mm** | 1.1 to 1.3 cm | 3.9 N | 0.15 N | 0.15 N |
| **Unknown load**: 0.4 kg, air drag, rotor friction | 4.1 m | **< 0.1 mm** | 0.15 to 0.44 cm | 5.7 N | 0.14 N | 0.14 N |
| **Battery**, thrust curve, limits, air drag | 11 m | 87 cm | **19 to 20 cm** | 2.2 N | 0.17 N | **0.05 N** |
| **As in the paper**: the errors of MG-1 | 1.4 m | **< 0.1 mm** | 0.13 to 0.15 cm | 0.53 N | 0.03 N | 0.03 N |

Metres: distance from the real drone after 2 s. Newtons: error of the estimated force in flights with pushes of up to
2.4 N. Root mean square over eight flights. The network is the one of the paper, 64 ReLU per branch, lowest and highest
of 3 seeds. The battery is on a quadrotor, the rest on the hexarotor of the paper.

**When is a network worth it?**

- **Not for wrong parameters.** Their effect is linear in the state and the thrusts. Least squares recovers it better
  than the network, and in seconds.
- **Not if you know the form of what is missing.** On the battery, least squares with one more term per motor,
  `(voltage * command)²`, matches the network: 0.20 against 0.22 m/s after 2 s ([`known_form.md`](results/known_form.md)).
- **It helps when you do not know the form.** From raw commands and voltage the network finds the nonlinearity by
  itself, and ends four times closer than the linear fit. On flights generated after every choice, 2 to 5 times closer
  ([`new_flights.md`](results/new_flights.md)).
- **Hidden states need a state, not a bigger network.** With a motor lag of 0.03 s and little drag (0.002), the network
  of the paper is off by 9.0 m/s after 2 s, worse than the physics alone (5.6). With the motor speeds as extra states,
  and a lag learned from the data, it reaches 0.40, and least squares with the known form 0.32. This case was added
  after the planned one, with drag 0.1, where that network does not diverge: 0.59 against 0.29 with the extra states
  ([`motor_lag.md`](results/motor_lag.md), [`motor_lag_drag0.002.md`](results/motor_lag_drag0.002.md)).

**Where it stops**

- **Beyond the training flights.** In an aggressive maneuver with the battery at 30% the network ends 6 m from the real
  drone, the linear fit 3 m, the physics 17 m.
- **Noise in flight.** With noisy sensors the observers must filter, so they are slow. With gains chosen on validation
  flights, 3/s for NeMO and 1/s for MO, NeMO is off by 0.39 to 0.65 N on new flights with pushes, an observer that
  always says zero by 0.83 to 1.1 N, MO by 0.88 to 5.4 N. So NeMO sees these pushes, but its error is still about 50 to
  60% of their size, and after a sudden one it needs 1 s to settle. With the small errors of the paper, MO set to zero
  before the push does as well ([`noise_gain.md`](results/noise_gain.md)).
- **The mass.** When the model believes a wrong mass, NeMO reads the push times believed over real mass: 85% of it in the
  first experiment. That is most of its 0.15 N. The learned part never sees a push, so it cannot correct it. The true mass can.
- **A rival worth knowing.** If nobody pushes for a second, MO can be set to zero there: 0.6 N instead of 3.9 and 5.7.
  NeMO does not need that second.
- **Recordings are not perfect either.** With simulated motion capture, where the velocity is computed after landing,
  NeMO is as good as with the true state (0.16 N instead of 0.15 with the wrong parameters). Predictions suffer more: on
  the hexarotor, after 2 s, the network is off by 8 to 11 cm and the linear fit by 1 to 2
  ([`motion_capture.md`](results/motion_capture.md)).

All tables: [`results/lab.md`](results/lab.md), from `experiments/export_models.py`. The networks learn the missing
force and torque of single samples first, then predictions of 0.1 and 0.2 s through the integrator. How this was chosen:
[`training_recipe.md`](results/training_recipe.md). An earlier study on the battery: [`battery.md`](results/battery.md).

## Limits

- Everything is validated in simulation, not on a real drone. A realistic picture is not validation: the
  scene only draws what the simulators compute. The quadrotor parameters are plausible, not identified.
- The hexarotor takes the rotor thrusts as input, as in the paper; on a real one they must be estimated.
- A network without memory cannot recover hidden states: the motor lag works because its form, a first-order
  filter, is given and only its time constant is learned.
- The residual is learned in flights without pushes. With the wrong parameters, a prediction during a push ends 1 m away
  after 2 s, even when the push is known.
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
