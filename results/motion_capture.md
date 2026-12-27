# Training flights recorded with motion capture

Written by `experiments/motion_capture.py`. Everything is simulated, cameras included.

Cameras: 0.2 mm and 0.1 degrees, independent from sample to sample, 250 Hz. They do not see the velocity:
it is the slope of a cubic through 25 samples (0.1 s), centred, computed after landing. The body rates come
from the gyroscope (0.02 rad/s), smoothed in the same way.

Error of the recorded state on one axis, training flights of the first experiment:

| | Velocity [mm/s] | Body rates [rad/s] |
|---|---|---|
| Motion capture | 3.5 | 0.006 |
| Noisy sensors | 30 | 0.02 |

Position error [cm] 2 s ahead on the test flights, from the true state, by what the model
was trained on. One training seed.

| Experiment | Physics | Model | True state | Motion capture | Noisy sensors |
|---|---|---|---|---|---|
| **Wrong parameters** | 369 | Linear | 0.0012 | 1.7 | 2.6 |
|  |  | Network | 1.1 | 11 | 23 |
| **Unknown load** | 406 | Linear | 0.0013 | 0.99 | 1.9 |
|  |  | Network | 0.44 | 7.6 | 13 |
| **Battery** | 1122 | Linear | 87 | 87 | 87 |
|  |  | Network | 19 | 22 | 23 |
| **As in the paper** | 136 | Linear | 0.0012 | 1.7 | 2.6 |
|  |  | Network | 0.13 | 8.2 | 26 |

Force error [N] of the observers on the test flights with a push. NeMO reads the network.
Noise in flight as a part of that of the noisy sensors, gain 10/s; without noise, gain 100/s.

| Experiment | Observer | Noise × 1 | Noise × 0.3 | Noise × 0.1 | None |
|---|---|---|---|---|---|
| **Wrong parameters** | MO | 4 | 3.9 | 3.9 | 3.9 |
|  | NeMO, trained on: true state | 1.3 | 0.44 | 0.26 | 0.15 |
|  | NeMO, trained on: motion capture | 1.3 | 0.44 | 0.26 | 0.16 |
|  | NeMO, trained on: noisy sensors | 1.3 | 0.49 | 0.34 | 0.31 |
| **Unknown load** | MO | 5.9 | 5.7 | 5.7 | 5.7 |
|  | NeMO, trained on: true state | 1.5 | 0.5 | 0.27 | 0.14 |
|  | NeMO, trained on: motion capture | 1.5 | 0.5 | 0.28 | 0.15 |
|  | NeMO, trained on: noisy sensors | 1.5 | 0.52 | 0.32 | 0.25 |
| **Battery** | MO | 2.2 | 2.2 | 2.2 | 2.2 |
|  | NeMO, trained on: true state | 0.54 | 0.21 | 0.15 | 0.051 |
|  | NeMO, trained on: motion capture | 0.54 | 0.21 | 0.15 | 0.056 |
|  | NeMO, trained on: noisy sensors | 0.54 | 0.22 | 0.16 | 0.089 |
| **As in the paper** | MO | 1.5 | 0.71 | 0.58 | 0.53 |
|  | NeMO, trained on: true state | 1.4 | 0.46 | 0.22 | 0.031 |
|  | NeMO, trained on: motion capture | 1.4 | 0.46 | 0.23 | 0.042 |
|  | NeMO, trained on: noisy sensors | 1.5 | 0.48 | 0.27 | 0.15 |
