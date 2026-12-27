# Changelog

## 0.1.0 (unreleased)

- Moved the paper code to `paper/`, unchanged.
- Added the real and nominal quadrotor simulators.
- Added the web page, with the same physics and parameters as the Python simulators.
- Added the `knode` library: hybrid model, RK4, multi-step training, and a pendulum example.
- Added the battery experiment, its results, and the trained model in the web page.
- Added ROS 2 nodes to record flights, convert rosbags and predict in real time.
- Added the lab: a page with two drones, configurable model errors, three tests and a realistic scene, and a local
  server (`knode-lab`) that trains models from the page.
- Added the hexarotor of the paper, its original weights and the momentum-based wrench observer.
- Added the linear residual baseline, faster training with a cache, and `results/lab.md`.
- Added least squares with a known form as a baseline for the quadrotor (`results/known_form.md`).
- Added the first part of the explanation above the simulator: the problem, the notation, the first two modelling steps
  and the training diagram. Equations are rendered at build time. The simulator waits until it is on screen.
- Added the table of the wrench observers on the recorded flights (`experiments/observer.py`).
- Page revision: light theme by default with an optional dark one, new palette with measured contrast, larger type, shared
  margins, a shorter experiments table, state estimation in the notation, and a redrawn training diagram.
- Page as a companion to a talk: fourteen screens with one idea each, soft renders of the hexarotor, the first-principles
  model written out term by term, diagrams of training, flight and wrench observer built in steps, and a talk mode.
- Added `experiments/talk.py`: predicted paths, residual and push estimates shown on the page.
- New first stage of the training, on the missing wrench of single samples with decorrelated inputs: the paper network now
  improves on the physics in every fixed experiment (`results/training_recipe.md`).
- Four fixed experiments, already trained, in a simulator with three tabs: predict, estimate the wrench, train your own.
- The explanation ends on the two uses of the model: a free run, then the wrench told by MO and NeMO.
- Independent check of the results: MO set to zero before the push and an observer that always says zero as references, the
  error of every test flight, and the shipped models on new flights (`results/new_flights.md`).
- Added the training on flights recorded with a simulated motion capture (`results/motion_capture.md`).
- README: the two uses of the model, the results of the present training, and where the method stops.
- With noisy sensors each observer has a gain of its own, chosen on validation flights with pushes: 1/s for MO, 3/s for NeMO
  (`results/noise_gain.md`). Scores and simulator use them.
- The talk has a short path of seven screens and a full one, an overview of all screens, a key that returns to the point left,
  and a closing screen.
- Corrected screens: the gap between two drones is a distance in cm, no longer `phi`; missing and learned residual have a strip
  with their difference; the result of the paper is told as a percentage.
- New GIF and MP4: a free run, then the wrench.
- Closing screen with the author's contribution and profile. Notes of the talk: how the numbers of Table II are made, what the
  shown training did, and why the mass is the limit of NeMO.
- In talk mode Escape closes open notes first, up and down scroll them, and a held key no longer runs through the screens.
- More tests: the force errors quoted in the talk, the sensor noise of the page, the noise study, the talk in a real browser.
