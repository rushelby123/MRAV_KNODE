# Progress of the KNODE lab

Plan: `KNODE_LAB_PLAN.md`. Contracts: `docs/interfaces.md`. Branch: `feature/knode-lab`. Never push.

| Wave | State |
|---|---|
| 0 Agents, contracts, fixture | done |
| 1 Hexarotor and old weights | merged, first review done |
| 1 Renderer choice | merged: Three.js, 60 fps on the integrated GPU |
| 2 Training, page, server | merged |
| 3 Final scene, quadrotor, motor lag | quadrotor page merged; scene and models running |
| 4 README, GIF, final review | |

## Findings

- The table of old weights in the plan is reproduced to 5 digits by an independent script.
- `Test_data_0` and `Training_data_0` at `5e86b7e` are the same file. It is a hover, excluded from new tests.
- The true parameters reproduce the recordings (1e-5 m/s at 0.5 s) only with the thesis friction term
  `-d1 * gamma`, subtracted from all six wrench components. Without it: 0.015 m/s at 0.5 s.
- `c_t / c_f` gives a rotor torque of 17.3 N m per N of thrust in the thesis parameters. That is not
  physically plausible; `c_t` alone (0.020 m) would be. To be checked by Gabriele. The lab keeps the thesis
  value, because the recorded flights and the old weights depend on it. It also dominates roll and pitch:
  up to 5.9 N m per N, against 0.37 from the arm. Cause: `ComputeAllocation` divides `kd` by `kf`.
- Recorded thrusts are not physical (-113 to +116 N per rotor), so lab models use generated flights.
- With velocity noise of 0.005 the NeMO force advantage almost vanishes at gain 100/s (2.64 against 2.74 N).
- The linear fit reaches 3e-5 m/s with one-step differences as target, about 1.5e-3 with the recorded
  accelerations, which is the value in the plan.
- MG-2 weights: no convention found under which they beat the physics on the recordings. Not shown.
- Observer on recorded tests 1-10, RMSE in N / N m: MO 0.737 / 0.278, NeMO with the old weights
  0.200 / 0.278. The filter lag alone gives 0.198 / 0.225, the floor at this gain. The old network helps on force, not on torque.
- A least-squares linear residual reaches 3e-5 m/s at 0.5 s in free flight, better than in the plan.
- Request added: the video shows the external wrench, true and estimated (MO and NeMO). Contract sections 6-7.
- Renderer: Three.js 0.170 in one 564 kB script. 60 fps at 1280x720 on Intel UHD, about 4 fps on software
  rendering, where the scene falls back to the simple view by itself.

## For the final scene (wave 3)

- Trees look faceted; the shadow of the drone on the ground is hard to find.
- Rebuild the demo with `tests/data/trajectory_wrench.json`, a real run, and replace the synthetic screenshot.
- The scene box "Distance from the real drone" shows instantaneous gaps next to the averaged numbers of the
  page: add an option to hide it. The camera leaves the drone off centre in fast maneuvers and on phones.

## Page

- Thesis weights on the final generated test flights, MG-1, 0.5 s: 0.076 m/s against 0.13 for the physics,
  but rotation does not improve (0.18 rad/s for both). An earlier 0.221 against 0.253 came from other flights.
- Server: `uv run knode-lab`, tested with a fake trainer. A real training from the page worked: 80.6 s for a new setup, above the 1 minute target.

## Training

- The linear residual wins or ties on all six hexarotor presets. The network on top of it adds nothing, and
  with sensor noise early stopping keeps the linear start. Table in `results/lab.md`.
- The paper architecture hardly improves rotation when the geometry is wrong (G, MG-2).
- The cache ignores the code version: use `--fresh` after changing the training code.
