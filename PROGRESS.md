# Progress of the KNODE lab

Plans: the lab, then the page as a companion to a talk, then the two uses of the model, then the version of the talk for an
interview (last section). Contracts: `docs/interfaces.md`. The sections down to "Final review" tell the first version of the
lab: their numbers are those of the first training. The present ones are in `results/`.

| Wave | State |
|---|---|
| 0 Agents, contracts, fixture | done |
| 1 Hexarotor and old weights | merged, first review done |
| 1 Renderer choice | merged: Three.js, 60 fps on the integrated GPU |
| 2 Training, page, server | merged |
| 3 Final scene, quadrotor, motor lag | merged |
| 4 README, GIF, final review | done, final review closed |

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

## Scene and video

- `docs/images/lab.gif` (6.4 s, 6.8 MB) and `lab.mp4` (11.7 s, 5.2 MB) come from `node web/scene/record.mjs`: a
  2 s prediction, then a known push with the true and the two estimated wrenches.
- Error of the estimates in that run, force / torque: physics 0.54 N / 0.092 N m, linear + network 0.057 / 0.012,
  thesis weights 0.069 / 0.092. The linear residual alone equals linear + network.
- `trajectory.json` shows only two rotors turning in its first frame because the other recorded thrusts are
  negative there.

## Page

- Thesis weights on the final generated test flights, MG-1, 0.5 s: 0.076 m/s against 0.13 for the physics,
  but rotation does not improve (0.18 rad/s for both). An earlier 0.221 against 0.253 came from other flights.
- Server: `uv run knode-lab`, tested with a fake trainer. A real training from the page worked: 80.6 s for a new setup, above the 1 minute target.

## Training

- In free flight the linear residual wins or ties on all six hexarotor presets. With a push and only the mass wrong
  (M) the paper network is better at 2 s, 0.22 against 0.39 m/s. The network on top of the linear part adds nothing, and
  with sensor noise early stopping keeps the linear start. Table in `results/lab.md`.
- The paper architecture hardly improves rotation when the geometry is wrong (G, MG-2).
- The cache has a version per platform, `CACHE_VERSION`: bump it after changing the training code.

## Quadrotor and motor lag

- The network beats the linear fit on raw inputs, but not least squares with `(V u)^2`, 0.052 and 0.20 m/s: 0.049 against 0.12 m/s at 0.5 s, 0.27 against 1.1 at 2 s.
- With the planned setup (drag 0.1) no model diverges, because that drag also damps the body rates at 12 1/s. A second
  run with drag 0.002 was added to show the known failure: the paper model reaches 8.5 m/s at 2 s, motor speeds
  as states 0.62, command history 0.68. Learned lag 0.032 s, true 0.03.
- Correcting the translation only fails when the real rotation has unmodelled drag.
- The commands reach 1.03 at most, so the command limits are hardly exercised.
- Training a new setup: 56 s on the hexarotor, 61 s on the quadrotor.

## Final review

- Numbers, splits, JavaScript, video and server confirmed. The conclusion "nonlinear effects need a network" was
  wrong: corrected in the README after measuring it with `experiments/known_form.py`.
- `uv run knode-lab` failed on a fresh clone without `mujoco`: it is now in the default dependency group.
- Tests added for the errors that went unnoticed: noise in training and scoring, learned residual and command limits in the
  hover chart, attitude in the verdict, the push in the video.
- Not covered by a test: the ground check while generating flights, the size of the quadrotor push, the length of the
  closed-loop average, the flights on which the lag is scored, a shift of one sample in the voltage.

## Talk companion

| Step | State |
| --- | --- |
| 1. Screens 5, 6 and 9 | done |
| 2. Drawings in style B, screens 2 to 6 | done |
| 3. Review of the expanded model, frames, signs | done: no sign error, one wrong citation and some texts corrected |
| Stop: the author looks at screens 2 to 6 | asked to go on, no comment on the single screens |
| 4. Screens 1, 7, 8, 10 and less text | done |
| 5. Diagrams 11 to 13, in steps | done |
| 6. Talk mode | done |
| 7. Final check | done: no sign error in the diagrams, data recomputed independently, seven texts corrected |

## Two uses of the model

| Step | State |
| --- | --- |
| 1. New training stage, one change at a time | done, `NOTES.md` "Training: which changes matter" |
| 2. Check of the comparison, no test data in training | done: no test data in training, all numbers reproduced, claims corrected (below) |
| 3. Long training of the fixed experiments, observers | done, `results/lab.md` |
| 4. Three tabs, experiment cards, read-only parameters | done |
| 5. Screens 12 to 14: free run, observer, wrench | done |
| Stop: the author looks at screens 12 and 14 | done, approved |
| 6. GIF and MP4: free run, then the wrench | done: the two flights of screens 12 and 14 |
| 7. README and final check | README done, its table is tested against `results/lab.json`; final check with that of the interview version |

### The independent check of step 2

A reviewer with code of its own (integration, network, observer, errors) recomputed the 56 models of the fixed experiments:
the largest difference is 3e-6. The 24 of seed 0 were trained again with every test flight replaced by invalid numbers, and the
weights came out identical. What it found, measured again here before correcting it:

- The network loses to the linear fit in the aggressive maneuver, with the battery at half or less. The page now says that this
  maneuver goes beyond the training flights.
- "No choice has looked at the test flights" was false: the prototype of the plan was scored on them. Corrected, and checked on
  new flights (`experiments/new_flights.py`).
- "A limit of both observers: the mass" holds for NeMO only.
- With noise an observer that always says zero beats NeMO on the hexarotor. Now next to the switch.
- MO set to zero before the push is a stronger rival: 0.6 N and not 3.9. Now in `lab.md` and in the notes of screen 14.
- One flight in eight can make the whole error of the network. `lab.md` now lists them one by one.
- After ten redraws a flight could get the seed of another split. No published flight had: all 500 were flown again with the
  corrected seeds and are identical, bit by bit.
- "15 to 20%" for the gain of the fine-tuning had no source. It is 21 to 24%, in `training_recipe.md`.

Not covered: the simulator itself, and screens 12 to 14, which were written after the copy that was checked.

## Interview version of the talk

| Step | State |
| --- | --- |
| 1. Corrections of screens 6 to 9, 14 and 15 | done |
| 2. Short path, overview, closing screen | done, with the line on the author's contribution |
| 3. Gains with noisy sensors, chosen on validation flights | done: `results/noise_gain.md`, scores, simulator and notes |
| 4. Questions page | written; the author decides whether it goes into the public repository |
| 5. Final check: arrows only, then an independent reviewer | done, in Chrome and Firefox; left for the author: a rehearsal with a timer, a projector |
