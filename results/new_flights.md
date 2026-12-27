# The models of the page on new flights

Written by `experiments/new_flights.py`. No choice behind `lab.md` has seen these
flights: they were generated after all of them, from data seeds fixed beforehand (11, 12, 13).
Same maneuvers, rules and errors as in `lab.md`: eight free flights and eight with pushes
in every set, without sensor noise. Everything is simulated.

Flights that the drone could not do, left out: wrong parameters 0, 0, 0, unknown load 1, 1, 1, battery 0, 0, 0, as in the paper 0, 0, 0 (sets 1 to 3).

## Position error in free flight after 2 s [cm]

| Experiment | Model | `lab.md`, seed 0 | new set 1 | new set 2 | new set 3 |
|---|---|---|---|---|---|
| **Wrong parameters** | Physics model | 370 | 360 | 360 | 370 |
|  | Linear | 0.0011 | 0.0012 | 0.0011 | 0.0012 |
|  | Linear + network | 0.0015 | 0.0014 | 0.0013 | 0.0016 |
|  | Paper network | 1.1 | 0.12 | 0.081 | 0.13 |
| **Unknown load** | Physics model | 410 | 410 | 400 | 410 |
|  | Linear | 0.0013 | 0.0013 | 0.0012 | 0.0013 |
|  | Linear + network | 0.0013 | 0.0012 | 0.0011 | 0.0012 |
|  | Paper network | 0.44 | 0.22 | 0.19 | 0.53 |
| **Battery** | Physics model | 1100 | 1100 | 1000 | 1100 |
|  | Linear | 87 | 96 | 91 | 88 |
|  | Linear + network | 21 | 21 | 19 | 40 |
|  | Paper network | 19 | 20 | 18 | 40 |
| **As in the paper** | Physics model | 140 | 130 | 130 | 140 |
|  | Linear | 0.0011 | 0.0012 | 0.0011 | 0.0012 |
|  | Linear + network | 0.0016 | 0.0014 | 0.0013 | 0.0016 |
|  | Paper network | 0.13 | 0.07 | 0.054 | 0.029 |

Physics model over paper network, on the new sets: wrong parameters 3100, 4500, 2900; unknown load 1900, 2200, 770; battery 54, 57, 29; as in the paper 1900, 2400, 4700.

## Force error of the observers with a push [N]

| Experiment | Observer | `lab.md`, seed 0 | new set 1 | new set 2 | new set 3 |
|---|---|---|---|---|---|
| **Wrong parameters** | MO | 3.9 | 3.9 | 3.9 | 3.9 |
|  | MO, minus its mean before the push | 0.6 | 0.62 | 0.64 | 0.54 |
|  | NeMO, linear | 0.15 | 0.15 | 0.15 | 0.16 |
|  | NeMO, linear + network | 0.15 | 0.15 | 0.15 | 0.16 |
|  | NeMO, paper network | 0.15 | 0.16 | 0.16 | 0.16 |
| **Unknown load** | MO | 5.7 | 5.7 | 5.7 | 5.7 |
|  | MO, minus its mean before the push | 0.59 | 0.58 | 0.57 | 0.56 |
|  | NeMO, linear | 0.14 | 0.12 | 0.13 | 0.12 |
|  | NeMO, linear + network | 0.14 | 0.12 | 0.13 | 0.12 |
|  | NeMO, paper network | 0.14 | 0.14 | 0.14 | 0.12 |
| **Battery** | MO | 2.2 | 2.5 | 1.9 | 2 |
|  | MO, minus its mean before the push | 0.36 | 0.41 | 0.34 | 0.34 |
|  | NeMO, linear | 0.17 | 0.17 | 0.17 | 0.19 |
|  | NeMO, linear + network | 0.043 | 0.067 | 0.049 | 0.057 |
|  | NeMO, paper network | 0.051 | 0.071 | 0.057 | 0.065 |
| **As in the paper** | MO | 0.53 | 0.54 | 0.53 | 0.53 |
|  | MO, minus its mean before the push | 0.16 | 0.17 | 0.17 | 0.14 |
|  | NeMO, linear | 0.031 | 0.03 | 0.032 | 0.034 |
|  | NeMO, linear + network | 0.031 | 0.03 | 0.032 | 0.034 |
|  | NeMO, paper network | 0.031 | 0.031 | 0.032 | 0.034 |
