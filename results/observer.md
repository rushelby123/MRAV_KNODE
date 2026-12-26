# Wrench observers on the recorded flights

Written by `experiments/observer.py`. Errors MG-1, gain 100/s, no sensor noise, first
second discarded. RMSE of force [N] / torque [N m]. Tests 1-3 are free flight, tests 4-10
have a push. Test 0 equals training flight 0. The thrusts of these recordings go from
-113 to +116 N, far outside what a real rotor of this drone can do. Not comparable with
table II of the paper, which uses other flights.

## RK4, as in the page

| Observer | tests 0-3 | tests 1-3 | tests 4-10 |
|---|---|---|---|
| MO with the true parameters | 0.0110 / 0.0109 | 0.0117 / 0.0115 | 0.2188 / 0.2731 |
| MO with the wrong model | 0.6611 / 0.0072 | 0.7028 / 0.0076 | 0.7293 / 0.3379 |
| NeMO, thesis network | 0.0102 / 0.0065 | 0.0116 / 0.0074 | 0.2186 / 0.3375 |
| NeMO, linear residual | 0.0002 / 0.0000 | 0.0002 / 0.0000 | 0.2180 / 0.2767 |

## Euler, one step per sample

| Observer | tests 0-3 | tests 1-3 | tests 4-10 |
|---|---|---|---|
| MO with the true parameters | 0.0137 / 0.0109 | 0.0150 / 0.0115 | 0.2192 / 0.2731 |
| MO with the wrong model | 0.6614 / 0.0072 | 0.7032 / 0.0076 | 0.7298 / 0.3379 |
| NeMO, thesis network | 0.0130 / 0.0065 | 0.0149 / 0.0074 | 0.2190 / 0.3375 |
| NeMO, linear residual | 0.0079 / 0.0000 | 0.0091 / 0.0000 | 0.2183 / 0.2767 |
