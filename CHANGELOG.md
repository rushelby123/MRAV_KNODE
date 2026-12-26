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
