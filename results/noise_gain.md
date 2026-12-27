# The gain of the observers with sensor noise

Written by `experiments/noise_gain.py`. Everything is simulated: drones, pushes and
sensor noise. The flights were generated after every other choice, from data seeds
fixed beforehand and used nowhere else: validation 21, 22; test 31, 32, 33.
Each observer got one gain for all four experiments on the validation flights (random
maneuvers only), and was then scored on the test flights (random and named maneuvers).

## Gains chosen

- MO: 1/s
- MO, minus its mean before the push: 5/s
- NeMO: 3/s

## Test flights: force error of the observers with a push [N]

Rows marked "before", 10/s: the gain until this study.
"Wrong parameters" and "As in the paper" are the same drone with
another model: they share their flights.

| Experiment | Observer | Gain [1/s] | Force [N] | Lowest to highest set [N] | Torque [N m] | Flights below always zero |
|---|---|---|---|---|---|---|
| **Wrong parameters** | Always zero |  | 1.1 | 0.99 to 1.1 | 0.13 |  |
|  | MO | 1 | 3.7 | 3.7 to 3.7 | 0.099 | 0 of 24 |
|  | MO, minus its mean before the push | 5 | 0.92 | 0.89 to 0.95 | 0.12 | 19 of 24 |
|  | NeMO, paper network | 3 | 0.62 | 0.59 to 0.65 | 0.064 | 24 of 24 |
|  | NeMO, linear fit | 3 | 0.59 | 0.57 to 0.62 | 0.064 | 24 of 24 |
|  | MO | 10 (before) | 4 | 4 to 4.1 | 0.17 | 0 of 24 |
|  | NeMO, paper network | 10 (before) | 1.3 | 1.3 to 1.3 | 0.072 | 1 of 24 |
| **Unknown load** | Always zero |  | 1.1 | 1 to 1.1 | 0.14 |  |
|  | MO | 1 | 5.4 | 5.4 to 5.5 | 0.098 | 0 of 24 |
|  | MO, minus its mean before the push | 5 | 1.1 | 1.1 to 1.1 | 0.066 | 8 of 24 |
|  | NeMO, paper network | 3 | 0.65 | 0.64 to 0.65 | 0.058 | 24 of 24 |
|  | NeMO, linear fit | 3 | 0.63 | 0.62 to 0.64 | 0.058 | 24 of 24 |
|  | MO | 10 (before) | 5.9 | 5.9 to 5.9 | 0.07 | 0 of 24 |
|  | NeMO, paper network | 10 (before) | 1.5 | 1.5 to 1.5 | 0.056 | 0 of 24 |
| **Battery** | Always zero |  | 0.83 | 0.78 to 0.89 | 0.027 |  |
|  | MO | 1 | 2.1 | 2.1 to 2.2 | 0.033 | 3 of 24 |
|  | MO, minus its mean before the push | 5 | 0.62 | 0.6 to 0.65 | 0.076 | 21 of 24 |
|  | NeMO, paper network | 3 | 0.39 | 0.36 to 0.41 | 0.012 | 24 of 24 |
|  | NeMO, linear fit | 3 | 0.41 | 0.39 to 0.44 | 0.015 | 24 of 24 |
|  | MO | 10 (before) | 2.3 | 2.2 to 2.3 | 0.078 | 3 of 24 |
|  | NeMO, paper network | 10 (before) | 0.55 | 0.54 to 0.55 | 0.0074 | 24 of 24 |
| **As in the paper** | Always zero |  | 1.1 | 0.99 to 1.1 | 0.13 |  |
|  | MO | 1 | 0.88 | 0.84 to 0.93 | 0.098 | 24 of 24 |
|  | MO, minus its mean before the push | 5 | 0.79 | 0.78 to 0.8 | 0.097 | 24 of 24 |
|  | NeMO, paper network | 3 | 0.62 | 0.6 to 0.65 | 0.058 | 24 of 24 |
|  | NeMO, linear fit | 3 | 0.61 | 0.59 to 0.63 | 0.058 | 24 of 24 |
|  | MO | 10 (before) | 1.5 | 1.5 to 1.5 | 0.13 | 0 of 24 |
|  | NeMO, paper network | 10 (before) | 1.5 | 1.4 to 1.5 | 0.059 | 0 of 24 |

Flights that the drone could not do, left out: none.

## Does NeMO beat an observer that always says zero?

Paper network, at the chosen gain, on the test flights.

- Wrong parameters: NeMO at 3/s **beats** an observer that always says zero (0.62 N against 1.1 N; lower in 24 of 24 flights).
- Unknown load: NeMO at 3/s **beats** an observer that always says zero (0.65 N against 1.1 N; lower in 24 of 24 flights).
- Battery: NeMO at 3/s **beats** an observer that always says zero (0.39 N against 0.83 N; lower in 24 of 24 flights).
- As in the paper: NeMO at 3/s **beats** an observer that always says zero (0.62 N against 1.1 N; lower in 24 of 24 flights).

## Does it beat MO set to zero before the push?

At the chosen gains, on the test flights: in 4 of 4 experiments. But
one gain has to serve them all. With the gain that suits each experiment best, on the
validation flights:

- Wrong parameters: NeMO 0.62 N, MO set to zero 0.9 N.
- Unknown load: NeMO 0.65 N, MO set to zero 1.1 N.
- Battery: NeMO 0.37 N, MO set to zero 0.6 N.
- As in the paper: NeMO 0.63 N, MO set to zero 0.64 N, **a tie**: the errors
  of that model are small, and the noise hides them.

## What a lower gain costs

After a sudden push the reading needs time to settle. That of NeMO settles at the push
times believed over real mass.

| Gain [1/s] | Time constant [s] | 95% of the final reading after [s] |
|---|---|---|
| 1 | 1 | 3 |
| 3 | 0.33 | 1 |
| 5 | 0.2 | 0.6 |
| 10 | 0.1 | 0.3 |
| 100 | 0.01 | 0.03 |

## Validation flights: force error [N] by gain

The best gain of every row is in bold. "All four" is the root mean square over the
experiments, the value that chose the gain.

| Experiment | Observer | 1/s | 2/s | 3/s | 5/s | 10/s | 20/s |
|---|---|---|---|---|---|---|---|
| **Wrong parameters** | MO | **3.7** | 3.8 | 3.8 | 3.9 | 4 | 4.6 |
|  | MO, minus its mean before the push | 2.2 | 1.4 | 1.1 | **0.9** | 1.4 | 2.6 |
|  | NeMO | 0.77 | 0.64 | **0.62** | 0.74 | 1.3 | 2.6 |
| **Unknown load** | MO | **5.5** | 5.6 | 5.6 | 5.7 | 5.8 | 6.4 |
|  | MO, minus its mean before the push | 3.1 | 2 | 1.4 | **1.1** | 1.6 | 3 |
|  | NeMO | 0.76 | **0.65** | 0.65 | 0.82 | 1.5 | 3 |
| **Battery** | MO | **2** | 2.1 | 2.1 | 2.1 | 2.1 | 2.3 |
|  | MO, minus its mean before the push | 1.3 | 0.97 | 0.76 | **0.6** | 0.66 | 1.1 |
|  | NeMO | 0.59 | 0.46 | 0.39 | **0.37** | 0.55 | 1.1 |
| **As in the paper** | MO | 0.92 | 0.82 | **0.81** | 0.94 | 1.5 | 3 |
|  | MO, minus its mean before the push | 0.82 | 0.67 | **0.64** | 0.8 | 1.5 | 2.9 |
|  | NeMO | 0.77 | 0.64 | **0.63** | 0.79 | 1.5 | 2.9 |
| **All four** | MO | **3.5** | 3.6 | 3.6 | 3.6 | 3.8 | 4.3 |
|  | MO, minus its mean before the push | 2 | 1.4 | 1 | **0.86** | 1.3 | 2.5 |
|  | NeMO | 0.73 | 0.6 | **0.58** | 0.7 | 1.3 | 2.5 |

## Limits

- The pushes of these flights are smooth and last 2 s. A short contact would be read
  later and smaller.
- The noise is independent from one sample to the next. Real sensors are different, and
  need their own choice of gain.
- The gain of MO, 1/s, is the lowest candidate: the best one may lie beyond it.
- Low gains suit MO because what it reports is mostly its own false force, and a
  slow observer reads less of it in the first seconds of a flight. On longer flights
  its gain would hardly matter.
- The mean taken off MO is that of 0.2 to 1 s, before the first push. A slow observer
  has not settled by then: with more time low gains would do better on that row.
