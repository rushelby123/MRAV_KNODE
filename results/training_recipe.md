# The training, one change at a time

Written by `experiments/training_recipe.py`. Paper network, one hidden layer of 64 ReLU
per branch. Position error [cm] on the **validation** flights, range over 3 seeds.
No test flight is used.

## MG-1, no noise: the first stage alone

| Training | 0.5 s | 1 s | 2 s | steps made |
|---|---|---|---|---|
| Physics model | 2.4 | 11 | 64 | |
| Linear fit | < 0.001 | < 0.001 | < 0.001 | |
| old first stage | 0.64 to 0.71 | 6.2 to 6.5 | 64 to 76 | 450 to 1200 |
| old + 20,000 steps, no early stopping | 0.01 to 0.013 | 0.13 to 0.17 | 1.7 to 2.3 | 20000 |
| old + residual wrench as target | 0.64 to 0.8 | 6.1 to 6.5 | 57 to 76 | 275 to 1200 |
| old + rate 2e-3 with cosine | 0.64 | 6.4 to 6.5 | 73 to 77 | 975 to 1075 |
| old + batch 512 | 0.63 to 0.79 | 6.2 to 6.6 | 60 to 78 | 275 to 1200 |
| old + whitening | 0.03 to 0.033 | 0.25 to 0.27 | 2.8 to 2.9 | 1200 |
| new first stage | < 0.001 | < 0.001 to 0.0011 | 0.0012 to 0.0078 | 20000 |
| new, but 1200 steps | 0.035 to 0.04 | 0.24 to 0.27 | 2.4 to 2.7 | 1200 |
| new, but early stopping | < 0.001 | 0.0025 to 0.0029 | 0.027 to 0.039 | 5425 to 6450 |
| new, but the state after one step as target | < 0.001 | < 0.001 to 0.001 | 0.0011 to 0.0036 | 20000 |
| new, but constant rate 1e-3 | < 0.001 | 0.0028 to 0.0045 | 0.034 to 0.069 | 20000 |
| new, but batch 256 | < 0.001 | < 0.001 | < 0.001 to 0.0023 | 20000 |
| new, but no whitening | 0.0038 to 0.0058 | 0.043 to 0.068 | 0.49 to 0.86 | 20000 |

## MG-1, with sensor noise

| Training | 0.5 s | 1 s | 2 s | validation loss ×1e4 |
|---|---|---|---|---|
| Physics model | 2.4 | 11 | 64 | |
| Linear fit | 0.085 | 0.26 | 1.3 | |
| one sample at a time | 0.32 to 0.46 | 1.6 to 1.8 | 9.8 to 13 | 3.841 3.848 3.836 |
| one sample at a time, then 25 and 50 steps | 0.31 to 0.35 | 1.4 to 1.7 | 11 to 15 | 3.808 3.807 3.805 |
| 25 and 50 steps from the start | 0.36 to 0.47 | 1.4 to 2 | 13 to 16 | 3.817 3.819 3.807 |

## Wrong parameters, with sensor noise

| Training | 0.5 s | 1 s | 2 s | validation loss ×1e4 |
|---|---|---|---|---|
| Physics model | 20 | 80 | 320 | |
| Linear fit | 0.085 | 0.26 | 1.3 | |
| one sample at a time | 0.79 to 0.95 | 3 to 3.4 | 13 to 17 | 3.881 3.869 3.868 |
| one sample at a time, then 25 and 50 steps | 0.57 to 0.73 | 2 to 2.6 | 11 to 15 | 3.828 3.817 3.825 |
| 25 and 50 steps from the start | 0.42 to 0.5 | 1.6 to 2 | 13 to 17 | 3.824 3.827 3.819 |

## Battery, no noise: the whole training

| Training | 0.5 s | 1 s | 2 s | validation loss ×1e4 after each stage, one group per seed |
|---|---|---|---|---|
| Physics model | 27 | 120 | 800 | |
| Linear fit | 1.6 | 6.2 | 26 | |
| 20,000 single samples | 0.97 | 4 to 4.1 | 16 | 1.89 1.89, 1.90 1.90, 1.86 1.86 |
| 20,000 single samples, then 25 and 50 steps | 0.9 to 0.91 | 3.8 to 3.9 | 16 | 1.89 1.62 1.49, 1.90 1.61 1.44, 1.86 1.61 1.46 |
| 60,000 single samples, then 25 and 50 steps | 0.9 to 0.91 | 3.8 to 3.9 | 16 | 1.81 1.59 1.45, 1.85 1.59 1.43, 1.83 1.57 1.40 |
