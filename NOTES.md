# Working notes

## Status

**Works**
- The lab page on both drones, without a server or with `uv run knode-lab`. A real training from the page was run
  from the first click to the finished model.
- The original thesis weights, whose errors on the recorded flights are reproduced by two independent scripts.
- Linear residual, linear + network and paper network on the six hexarotor presets and on the quadrotor with battery.
- The wrench observer (MO and NeMO) in Python and JavaScript, the GIF and the MP4, all from simulated runs.
- From the first iteration: library, pendulum, battery experiment, ROS 2 chain in a container.

**Does not work well**
- On wrong parameters the network adds nothing to least squares. On the quadrotor it beats a linear fit on raw
  inputs, but least squares with the term `(V u)^2` matches it, 0.20 against 0.22 m/s at 2 s
  (`results/known_form.md`). Its merit is finding the form, not the accuracy.
- The thesis weights do not improve rotation on flights with realistic thrusts, nor the estimate of the torque.
- With noisy sensors NeMO is off by 0.39 to 0.65 N, 50 to 60% of the pushes, and needs 1 s to settle after a sudden one. Its
  gain, 3/s, was chosen on validation flights. At 10/s, used before, always saying zero did better on the hexarotor. With
  the small errors of the paper, MG-1, a classical observer set to zero before the push does as well
  (`results/noise_gain.md`).
- Trained on simulated motion-capture recordings, the network predicts worse than on the true state: 8 to 11 cm at 2 s on
  the hexarotor. The estimate of the wrench hardly changes (`results/motion_capture.md`).
- Beyond the training flights the network can be behind the linear fit: aggressive maneuver, battery at half or less.

**Not tried**
- A real drone, or real logs. ROS 2 outside the container. Browsers other than Chrome, and a physical phone.
- The noise of real sensors, with its own choice of gain, and sudden contacts under noise: here the noise is independent
  from sample to sample, and the pushes are smooth and last 2 s.

**The page as a companion to a talk.** Fourteen screens from the problem to the wrench, then the simulator (15) and a
closing screen (16). Each has a sentence, a figure and an equation; everything else is in the Notes of the screen. `Present`
offers two paths: seven screens in about 5 minutes, or all of them in about 15. In the short one the others are backup. Its
screens are those marked `data-short` in `web/explainer/sections.html`. Arrows, space or a remote move on. `O` opens the
overview, where a number and Enter jump to a screen, and `B` returns to the point left. `N` opens the notes, up and down
scroll them, `D` changes theme, `?` lists the keys, Escape closes what is open and then leaves. The GIF and the MP4 of the
README show the same two flights as screens 12 and 14. On a phone the two longest equations scroll sideways, and some
screens scroll down. Firefox 156 was driven once by a script, without a window: the short path, the overview, the notes
and full screen work. Not tried: Safari, a real remote, a projector, a real phone, either path against a clock.

**Open the page**: open `web/index.html`, or run `uv run knode-lab` to train. Rebuild it with
`uv run python web/build.py`. After a change to the screens run, in this order, `web/explainer/build.mjs`, `web/build.py`,
`web/explainer/thumbs.mjs` (the pictures of the overview) and `web/build.py` again. After a change to `results/talk.json`
run `node web/scene/still.mjs` too, because the ghosts of screens 7 and 9 are rendered from it. `web/explainer/check.mjs`
checks the talk in Chrome, `web/check.mjs` the simulator. `pytest` runs both if `PLAYWRIGHT` gives the folder of
`playwright-core`, and skips them otherwise, as in CI.

## Thesis code, to check with Gabriele

Read at commit `5e86b7e`; `paper/` is unchanged. None of these is claimed to change the published results: that
was not tested.

- `Simulation_Library.py:127,132,136,142,146,150`: the reference accelerations carry an extra factor 2. The second
  derivative of `A sin(2 pi f t)` is `-A (2 pi f)^2 sin(2 pi f t)`.
- `data_simulator.py:104`: the comment at line 17 says `G gamma d2`, the code subtracts `d1 * gamma` directly from the
  wrench, without the allocation matrix.
- Same line, and `KNODE_library.py:163`: the linear velocity is in the world frame, but its drag is rotated as if it
  were in the body frame. Here the frame is explicit and tested.
- `KNODE_model_test.py:110,127`: the prediction is called without the rotation matrix it now needs.
- Seen while reading, effect not tested: gravity compensation not rotated (`data_simulator.py:172`), order of the
  Euler rates (`Simulation_Library.py:216-226`), force steps drawn with the torque limit (lines 39, 44, 49).
- The true parameters reproduce the recordings only with that `-0.001 gamma`, on all six components.
- `c_t / c_f` is 17.3 N m per N, because `ComputeAllocation` divides `kd` by `kf`. It dominates yaw, roll and pitch.
  For a propeller of this size a few hundredths would be expected.
- **How `table.py:144-175` makes a table like Table II.** For every flight: the norm of the six error components, N and
  N m together, then the root mean square over time. The flights are then added up, not averaged. So a total has no unit
  and is not a typical error in newtons; the ratio of two observers keeps its meaning. A comment (line 130) lists ten
  flights, one hovering and three for each of the other scenarios; the ranges that run (lines 48-51) name five. Every
  flight is divided by the number of samples of the first: harmless when they are all as long, and those at `5e86b7e` are,
  2499 samples each.
- **Table II itself cannot be computed again here: its flights are not in the repository.** Those at `5e86b7e` are others: they
  last 10 s, and a feedback linearisation flies them, not the NMPC of the paper. On them the script gives the row saved in
  `paper/tables/RMSE_ERROR_TABLE.md`, 3.45 in all for MO with the errors of MG-1 and its five flights, and 7.8 with ten. A
  test repeats the first number with the observer of this project.
- Saturation is set to 1e10, so recorded thrusts go from -113 to +116 N per rotor, with 4.9 N in hover.
- `Test_data_0` is the same file as `Training_data_0`.
- `load_model` of the current `paper/` passes arguments the constructor does not accept
  (`KNODE_library.py:416,777`). At `5e86b7e` they match.
- Preset D follows eq. 28 of the paper (drag and rotor friction on the real drone); the thesis code puts the drag in
  the model instead.

## Page: clarifications of the paper's notation

For Gabriele. The page keeps the symbols of the paper. These points make them exact; none is an error in the results.

1. Eq. (10) leaves `w_e` out of the arguments of `f~`, but uses it on the right: the page writes it.
2. `M`, `h`, `G` are true in (2)-(8) and nominal from (10) on. The page says so at each symbol.
3. Eq. (16) and (17) add a vector to a state that contains `R`. The page writes `v` and `R` apart: the network has six
   outputs and never touches the attitude.
4. `R` stays a rotation here because the quaternion is normalised after each step. The published code does not
   project it back.
5. The loss (21) is written on the whole state. The published code at `5e86b7e` compares velocities only, without
   weights. The code now in `paper/` adds an inverse-dynamics error (`KNODE_library.py:649-655`), so it is no longer (21).
   This lab compares velocities, each divided by its typical change in one sample.
6. `phi` can depend on anything, `phi_theta` in (29) only on velocity and thrust. The text before (29) also lists
   `f_e` and `tau_e` as inputs, the equation does not. The published network does read them.
7. With wrong mass or inertia, `phi` has a part proportional to `w_e`. `phi_theta` cannot contain it: it is added to the
   model and never sees a push. With MG-1 a perfect network still reads force 2.5% too small and torque 3.5% too large.
8. The time constant is written `1/K_I`, because `tau` is a torque.
9. Eq. (26a) has `w_e` where the observer uses its estimate; (27) has `w_B` for `w_a`, and starts from zero momentum.
10. Eq. (28) has a plus sign. It fits the thesis code, where the drag is in the model. In this lab the drag is on the real
    drone, so its sign is opposite.
11. `c_d` is 0.0203 m in the paper; the code divides it by `c_f` and gets 17.3 m. Read as printed, `c_f` never enters
    `G`, and its error in table I would do nothing. The drawing of step 2 uses the paper, the simulator the code.
12. The learned models of the lab read body velocity and give a body wrench `r`; `phi_theta = M^-1 blkdiag(R, I) r`
    (`knode_drone.rigid.residual_acceleration`). So they also depend on `R`, unlike (29).

13. The paper assumes that state and input are measured or accurately estimated, and writes the true `x` and `u`
    everywhere. The page adds `y`, `x-bar`, `u-bar` (marked "not in the paper") for what the sensors give, and trains
    and observes on those. With `x-bar = x`, as in every simulation here and in the paper, nothing changes.
14. `QQ` (12x12: velocity and wrench) and `RR` (6x6) in `Observer_library.py` tune a filter that estimates the wrench.
    It is a wrench observer, not a state estimator.

15. Eq. (11) is printed as on screen 7, without the external wrench among the arguments. Eq. (25), `f^ ~ f`, holds in the
    paper without external wrench.
16. In the drawings the thrusts start at the propellers, 6.5 cm above the plane that the paper and the code use for the
    lever arms. The torque of screen 4 is computed with the allocation matrix, not from the drawn heights.

**Paths and residual of the talk** (`experiments/talk.py`). Over 64 stretches of 1 s of the free test flights with wrong
parameters, the physics model ends 82 cm from the real drone and the network 0.007 mm, in the median. Screens 7 and 9 show
the stretch closest to these medians. The first version used the recorded flights of the thesis.

**Noise in the lab**: no sensor model and no EKF. "With sensor noise" adds independent Gaussian errors to the recorded
state (0.005 m, 0.03 m/s, 0.002 on the quaternion, 0.02 rad/s) and voltage (0.05 V) for training and scoring. The flight
on screen, the default models and the observer table have no noise.

**Motion capture** (`results/motion_capture.md`, a remark by Gabriele: the recorded state can be very accurate). Between the
true state and the noisy sensors there is a third case, simulated here: position to 0.2 mm and attitude to 0.1 degrees, the
velocity as slope of a cubic through 0.1 s of samples after landing, the body rates from the gyroscope. Sizes and smoothing
were fixed before the first training. The velocity comes out almost nine times better than that of the noisy sensors, 3.5 mm/s. The
body rates have to come from the gyroscope: from the attitude of the cameras they would be off by 0.03 rad/s, more than those
of the noisy sensors.
- **For the wrench it is enough.** Without noise in flight NeMO is off by about 0.01 N more than after a training on the true
  state. With the full noise in flight the training data make no difference, 1.3 N with wrong parameters in every case
  (gain 10/s: this table is older than the choice of the gain).
- **For predictions it is not perfect.** At 2 s the network is off by 8 to 11 cm on the hexarotor, against 0.1 to 1.1 with
  the true state and 13 to 26 with noisy sensors. The linear fit by 1 to 1.7 cm.
- Not simulated: hidden markers, wrong calibration, vibration, delays, and the use of the cameras during the flight.

**Observer table** (`results/observer.md`). The first numbers are reproduced within 5% with an Euler step, except two tiny
cells in free flight: the torque of NeMO (0.0065 against 0.007 N m) and the force with the linear residual (0.0002 N with
RK4, 0.008 with Euler, against 0.002). Tests 0-3 include test 0, equal to a training flight: the page uses tests 1-3.

## Lab: choices

- **Renderer**: Three.js, bundled in the page. It reaches 60 fps on an integrated GPU, the page and the video share the
  same scene, and no other renderer was needed. Without WebGL a simple view takes over.
- **Data**: recordings only reproduce the thesis; every other model is trained on generated flights inside the
  thrust limits.
- **Battery**: one model covers every charge. It reads the voltage measured where the prediction starts.
- **Review**: a separate reviewer recomputed the thesis table from the raw files; its findings and the tests added for
  them are in `PROGRESS.md` and `tests/test_hexarotor_review.py`.

## Training: which changes matter

The training of version 1 left the paper network where the physics model was: on MG-1, 2 s ahead, 64 to 76 cm of
position error against 64. `results/training_recipe.md` goes from that training to the present one, one change at a
time, with the paper network, three seeds and the validation flights only.

- **Enough steps.** 20,000 without early stopping, alone: 1.7 to 2.3 cm. The old training stopped after 450 to 1200.
- **Whitening of the inputs.** Alone, with the old 1200 steps: 2.8 to 2.9 cm. In flight three combinations of the six
  thrusts vary about a hundred times less than the others, and without whitening the network learns them last.
- **Both together** with a rate that decreases to nearly zero: below 0.01 cm. Without whitening 0.5 to 0.9 cm, with the
  old constant rate 0.03 to 0.07 cm, with early stopping about the same as with the constant rate.
- **No effect on the accuracy**: the batch, and the target (missing wrench of a sample, or state after one step). The
  missing wrench needs no integration, so a step costs about a fifth: that is what makes 20,000 of them cheap.
- **Fine-tuning over 25 and 50 steps** is kept only if the validation loss improves. On the battery it lowers that loss by
  21 to 24% and the error at 1 s from 4.1 to 3.9 cm, and leaves 16 cm at 2 s. On MG-1 without noise it changes nothing.
  The published networks (seed 0, no noise) were trained again without it. Wrong parameters and unknown load: the same
  weights, within 5e-6. MG-1: the same errors. Battery: 19.8 instead of 18.9 cm at 2 s on the test flights, but 0.03 instead
  of 0.05 N for NeMO. So the loop that screen 11 draws, the training of the paper, is not what made the network of the
  talk: its notes say so.
- **Sensor noise.** The three recipes are close. Single samples alone have the highest validation loss in all six cases,
  but by less than 2%, and on MG-1 they have the lowest error at 2 s. Followed by 25 and 50 steps they have the lowest loss
  on MG-1 with every seed, and tie on the wrong parameters with a training that starts from 25 steps, in half the time. So
  there is one recipe for both cases. The linear fit is about ten times better than any network there, 1.3 cm at 2 s
  against 11 to 15, in predictions that start from the true state.
- **Longer?** On the battery 60,000 steps lower the validation loss by 1 to 4% and leave the error at 16 cm: 20,000 stay.

## Fixed experiments: the prototype and this training

`results/lab.md`: eight test flights, three seeds. The prototype is the NumPy one of the plan. Position error in free
flight, and force error of the observers with a gain of 100/s.

**What the test flights did decide.** They never entered a training. But the prototype was scored on them, and the choice of
the experiments and the first stage of the training come from it. The training itself was then chosen on validation
flights. So the shipped models were scored again on three sets of flights made after every choice
(`results/new_flights.md`): the conclusions below hold there too.

| | 0.5 s | 1 s | 2 s | no push | with push |
|---|---|---|---|---|---|
| **Wrong parameters**, physics / MO, prototype | 20 cm | 83 cm | 3.7 m | 3.87 N | 3.82 N |
| here | 20 cm | 83 cm | 3.7 m | 3.88 N | 3.86 N |
| network / NeMO, prototype | 0.1 cm or less | 0.2-0.3 cm | 0.5-1.1 cm | 0.01-0.03 N | 0.15 N |
| here | 0.09-0.11 cm | 0.32-0.38 cm | 1.1-1.3 cm | 0.013-0.018 N | 0.15 N |
| **Unknown load**, physics / MO, prototype | 25 cm | 1.0 m | 4.1 m | 5.69 N | 5.62 N |
| here | 25 cm | 1.0 m | 4.1 m | 5.72 N | 5.69 N |
| network / NeMO, prototype | below 0.1 cm | 0.1 cm or less | 0.1-0.4 cm | 0.01 N or less | 0.15 N |
| here | 0.02-0.04 cm | 0.05-0.14 cm | 0.15-0.44 cm | 0.006-0.017 N | 0.14 N |
| **MG-1**, physics / MO, prototype | 3 cm | 16 cm | 1.4 m | not run | not run |
| here | 2.7 cm | 16 cm | 1.4 m | 0.53 N | 0.53 N |
| network / NeMO, prototype | below 0.1 cm | below 0.1 cm | 0.1 cm | not run | not run |
| here | 0.01 cm | 0.04-0.05 cm | 0.13-0.15 cm | 0.002 N | 0.031 N |

The table is reproduced, with the network a little worse here at 1 and 2 s: with wrong parameters it is off by 1.1 to 1.3 cm
at 2 s, the prototype by 0.5 to 1.1. The small differences of the observers come from the flights: four of each kind in
the prototype, all eight here. The strongest push is 2.4 N as a vector; the 1.9 N of the plan is its largest component.

- **The network improves on the physics at 2 s in all four experiments.** On the new flights by 29 to 57 times on the battery,
  and by more than 700 on the hexarotor. With noise by 3 to 37 times, and on the hexarotor little more is possible: from a
  noisy start a model without errors misses by 29 to 41 cm, the network by 31 to 49.
- **One flight can make the whole error.** `lab.md` lists the eight flights one by one. On the hexarotor a single flight
  makes 99% or more of the mean square error of the page's network at 2 s. With wrong parameters the three new sets give
  0.1 cm instead of 1.1. The ranges over three training seeds do not show this: on the battery they go from 19 to 20 cm,
  while the sets of flights go from 18 to 40.
- **On the hexarotor the linear fit is better still**, below 0.01 cm everywhere: what is missing is linear in the state and
  in the thrusts. The network is there because the paper uses it.
- **The errors of the network come from a few places.** `experiments/talk.py` cuts the free test flights with wrong
  parameters into 64 stretches of 1 s. The median gap of the network is 0.007 mm. It stays under 0.4 mm in the 48 stretches
  whose speeds and thrusts remain in the range of the training flights, and reaches 2.3 cm in the 16 that leave it: these few
  make the root mean square of the table. The linear fit does not suffer from this here, because what is missing is linear
  outside the range too. Screen 14 shows the same limit: under a steady push of 4 N the network also reports 0.4 N upwards.
- **Battery**, NeMO measured here for the first time: MO is off by 2.4 N (2.2 with a push), NeMO by 0.05 N with the network
  and 0.17 with the linear fit. Predicting 2 s ahead the network is off by 19 to 20 cm, the linear fit by 87. On the new
  flights 18 to 40 against 88 to 96: the network is 2 to 5 times better, where the plan said four.
- **Beyond the training flights.** The page flies the aggressive maneuver at full size, the training at 70%. In every
  experiment at least 29% of its samples have inputs outside the training range, and none in the other maneuvers. On the
  battery, with half of the charge or less, the network is then behind the linear fit: 6.0 m against 3.0 after 2 s at 30%,
  with the physics at 17. The page says so under the maneuver and in the notes, and two tests check both.
- **Sensor noise.** The observers differentiate the velocity, so with noise they must filter. At first both had a gain of
  10/s that nobody had chosen, and **an observer that always says zero did better than NeMO on the hexarotor**, 1.0 to 1.1 N
  against 1.3 to 1.5. `experiments/noise_gain.py` chooses one gain per observer on new validation flights with pushes: 1/s
  for MO, 3/s for NeMO. On new test flights NeMO is then off by 0.62 N with wrong parameters, 0.65 with the unknown load,
  0.39 on the battery and 0.62 on MG-1. Always saying zero is off by 1.1, 1.1, 0.83 and 1.1, and NeMO does better in each of
  the 24 flights of every experiment. The linear fit does as well as the network: 0.59, 0.63, 0.41 and 0.61. **On MG-1 NeMO only
  ties with MO set to zero before the push**, 0.63 against 0.64 N on the validation flights, each at its best gain, 3/s. At
  the gain that suits all four experiments, 5/s, that rival is off by 0.79 N on the test flights.
- **With noise the gain of MO hardly matters**: 3.5 to 3.8 N between 1 and 10/s, all experiments together, because its error is
  a false force and not noise. The choice of 1/s comes from the first seconds of a flight, when a slow observer has not read
  all of that force yet. Set to zero before the push, at its own best gain of 5/s, MO is off by 0.92 N with wrong
  parameters; with the unknown load by 1.1, no better than always saying zero.
- **MO can be set to zero before the push.** Without the mean of what it reports from 0.2 to 1 s, when nobody has pushed
  yet, its error with a push falls from 3.9 to 0.60 N (wrong parameters), from 5.7 to 0.59 (unknown load), from 0.53 to 0.16
  (MG-1) and from 2.2 to 0.36 (battery). NeMO is still ahead, 4 to 7 times and not 17 to 42. What this cannot remove is the part
  of the model error that changes in flight.
- **The unknown load is a real force.** In hover MO reports 5.6 N there, and 3.9 of them are the weight of the load. It is
  not a mistake to call it external: NeMO has learned it as part of the drone, which is what one wants to find a push.
- **A limit of NeMO: the mass.** A push moves the real mass, and the observer reads that motion with the mass of the model, so
  it reports the push times believed mass over real mass: 85% of it with wrong parameters, 88% with the unknown load,
  97.5% with MG-1. The same holds for the torque and the inertia. It is why the error with a push stays at 0.15 N: divided by
  that ratio, the force of NeMO is off by 0.02 N with the linear fit and by 0.08 with the network. What is learned is added
  to the model and never sees a push, so it cannot correct this. The mass can, and one needs no push to know it: from a
  scale, or from the training flights themselves, because their thrusts are known in newtons (the linear fit gives 2.81 kg).
  If the thrust coefficient is uncertain too, flights without pushes give only thrust over mass. The page says it, and
  `tests/test_wrench_errors.py` measures it. MO does not read that share:
  its rotors are wrong too, so its estimate also moves when the autopilot answers the push, and it reads 99 to 110% of it.
- **The pushes of the unknown load are the ones the drone can bear.** A flight that leaves the limits of the rotors is drawn
  again, up to 20 times. With the load two of the eight pushed flights needed 14 draws, and in each new set one could not be
  flown at all. So the strongest pushes are missing from that experiment.

## Way of working

- Derived from the author's earlier Python libraries: `src/<package>`, `tests/`, `docs/`, `examples/`,
  `pyproject.toml` with setuptools and a `dev` extra, `CHANGELOG.md`, Apache-2.0.
- Descriptive commit messages, work on branches, merge into `main`. English only.
- Choices not derived from there: `uv` with a lockfile, `ruff`, GitHub Actions.

## What is reused from the paper code (`paper/`)

- Reused: the structure of the dynamics (`MRAV_known_dynamics`), the two separate branches for
  translation and rotation (`KNODE.forward`), RK4 with the input held over the step, the multi-step
  loss (`L_theta`).
- The code itself is not reused: module-level global parameters, one Python loop per sample, and
  Windows-only calls (`ctypes.windll`). The new version is batched and runs on CPU.
- `paper/` holds the original code, moved without changes.

## Where the paper and its published code differ

| Item | Paper | Code |
|---|---|---|
| Network, per branch | 1 layer, 64 ReLU | 3 layers, 32-128-16 |
| Learning rate | 0.001 | 0.01 |
| Horizons | 1, 25, 50 | 1, then 10 |
| Loss | multi-step prediction error (eq. 21) | the same plus an inverse-dynamics term |
| Residual | added to the acceleration | multiplied by `M^-1` and rotated |
| Data | 9 flights of 20 s | 11 datasets, 10 s according to their README |

This project starts from the choices of the paper.

## To review with Gabriele

- **Loss.** The integral in eq. 21 contains a Dirac delta at the sampling times, so it reduces to the
  mean squared error over the samples of the horizon. That is the form implemented here.
- **Separate branches** for translation and rotation: optional in the library. The results suggest
  leaving rotation to the physics as long as the motor lag is not modelled.
- **Name**: `knode` is provisional.
- **Table II of the paper**: was the published one made with `paper/KNODE/table.py`? The notes of screen 14 say "if", because its
  flights are not in the repository (see "Thesis code"). Screen 14 says "84% lower": 435.0 and 69.2 are the sums of the four
  scenarios of MG-1, for MO and NeMO with α = 50. In each scenario it is 80 to 94%.
- **Repository**: the library lives in `MRAV_KNODE` on a branch; the paper code is in `paper/`.

## Simulators

- With every effect switched off the real drone still has thrust quadratic in the command: the
  linearization error of the nominal model remains, and is zero only at hover.
- Parameters (1 kg, 4 cells, 1.5 Ah) are plausible but not identified on a real drone.
- The logged command is the one requested by the controller, before saturation.

## Web page

- Open `web/index.html` in a browser, no server needed. It is generated by `uv run python web/build.py`
  from `template.html`, `physics.js` and the Python parameters; a test fails if it is out of date.
- The JavaScript physics matches Python within 1e-6 over 6 s, on states, commands, voltage and charge.
- The battery drains 20 times faster than real time in the page only, and the page says so.

## Library

- RK4 is our own (a few lines, batched). `torchdiffeq` is only used in a test, as a reference.
- The loss divides each state error by its typical one-step change times the horizon. Without it,
  states with large units would dominate.
- The last layer starts at zero, so an untrained model is exactly the physics model.
- `Branch` covers both the separate translation/rotation networks of the paper and the choice of
  which states are read and corrected.
- Training uses one CPU thread by default: twelve threads were five times slower on these sizes.

## Battery experiment

- **Shortcut in the data.** In a steady closed-loop flight thrust equals weight, so the command alone
  reveals the charge and a network without voltage looks better than it is. The commands are
  therefore perturbed during every flight.
- **No information from the future.** The voltage is frozen when the prediction starts. The table with
  the voltage measured along the horizon is separate; the difference is small.
- **Why the network fails at 2 s.** On separate flights, the learned derivative of the angular
  acceleration with respect to the body rates is about +2.6 1/s, while the true one is -0.24 1/s. The
  motor lag is a hidden state and, in closed loop, it is correlated with the body rates: the network
  explains it as negative damping, which grows exponentially. Switching off the rotation branch took
  the error at 2 s from 5.1 to 1.3 m on those flights.
- The "translation only" model was added after that diagnosis, and it is the one in the page. The
  other four rows are the comparison planned from the start.
- Solved later in the lab: motor speeds as extra states, or a history of commands. See `results/motor_lag*.md`.
- Training stops by itself after 50-150 epochs, in 1 to 7 minutes per model with nine in parallel.

## ROS 2

- `ros2/try_in_docker.sh` runs the whole chain. The container has no network access, mounts the
  repository read-only, and uses the packages of the project environment, so nothing is installed.
- Messages are synchronized on their own stamps, not on arrival time.
