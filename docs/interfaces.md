# Interfaces

Contracts shared by the simulators, the training code, the lab server, the page and the scene.
Only the coordinator edits this file.

## 1. Conventions

SI units and radians everywhere, errors as fractions (`-0.025`, not `-2.5`). Sampling `dt = 0.004` s.

| Symbol | Layout | Frame |
|---|---|---|
| `state` | `[p(3), v(3), q(4), w(3)]`, 13 values | `p`, `v` world; `q` = wxyz, body to world; `w` body |
| `u`, hexarotor | 6 rotor thrusts [N], recorded as `gamma` | along each rotor axis |
| `u`, quadrotor | 4 motor commands, 0..1 | - |
| `w_ext` | `[force(3), torque(3)]` | body |
| `voltage` | 1 value [V], quadrotor only | - |

`knode_drone.learning` keeps its own state with body-frame velocity: convert explicitly, never pass
one for the other. Inputs are held from sample `k` to `k+1`. Python integrates with RK4 at `dt`.

**Residual.** One definition for every model and platform: a **body-frame wrench** `r = [f(3), tau(3)]`
in N and N m, added to the wrench of the physics model:

    dv = R (G_b u + w_ext + r)[0:3] / m_b - g e3
    dw = J_b^-1 ((G_b u + w_ext + r)[3:6] - w x J_b w)

`_b` are the parameters the model believes. This is the convention of the old weights.

## 2. Setup

What identifies a problem to learn. Missing keys are zero.

```json
{"platform": "hexarotor",
 "errors": {"mass": -0.025, "inertia": 0.035, "tilt": 0.05, "arm": -0.025, "c_t": -0.2, "c_f": 0.2},
 "effects": {"air_drag": 0.1}}
```

- `platform`: `hexarotor` or `quadrotor`.
- `errors`: change what the model believes. `believed = true * (1 + error)`. The quadrotor supports
  `mass`, `inertia`, `arm`, `c_t`, `c_f`.
- `effects`: change what the real drone does; the model ignores them. A strength of 0 means off.

| Effect | Unit of the strength | Hexarotor | Quadrotor |
|---|---|---|---|
| `air_drag` | N s/m on world velocity (`-d v`), and N m s on body rates | yes | yes |
| `rotor_friction` | fraction of the rotor wrench lost, `-d G u` | yes | yes |
| `quadratic_thrust` | 0..1 blend from linear to quadratic | no | yes |
| `saturation` | 1 = limits active | yes, 0..`2 m g / (6 cos tilt)` N | yes, 0..1 |
| `motor_lag` | time constant [s] | yes, on thrusts | yes, on speeds |
| `battery` | charge at takeoff, 0 = off | no | yes |
| `payload` | kg, at the center of mass | yes | yes |
| `wind` | N, steady force along world x | yes | yes |

**Setup key**: canonical JSON of `{platform, errors, effects}`: zeros dropped, numbers rounded to 6
decimals and written without trailing zeros, keys sorted, no spaces. Python (`knode_drone.setup.key`)
and JavaScript (`Lab.setupKey`) must agree; a test compares them.

**Run hash**: first 12 hex digits of the SHA-256 of the canonical JSON of
`{setup, data: {source, noise, seed}, model, seed}`.

- `data.source`: `recorded-5e86b7e` (friction 0.001, applied as `-0.001 u` on all six components of the
  body wrench: small, but needed to reproduce the data), `recorded-main` (friction 0, training flights
  only) or `generated`.
- `data.noise`: 0 or 1, multiplies the standard noise of `experiments/battery.py`.
- `model`: `linear`, `linear+network`, `paper`, or `thesis` (the old weights, not trainable).

**Battery and model identity.** The charge at takeoff changes from flight to flight, so it does not identify a
model: for matching, any charge > 0 counts as `battery: 1`, which is what shipped models store and Train
sends. Training flights start from different charges. A prediction holds the voltage measured at its start; the
observer, which has no future to predict, reads the current one.

**Which data for what** (decided after the first review):

- Recorded flights only reproduce the thesis. Their rotor thrusts go from -113 to +116 N, while hover
  needs 4.9 N, and `recorded-5e86b7e` hides a friction that the lab drone does not have.
- Every model shown in the lab, except `thesis`, is trained and tested on `generated` flights, with thrusts
  inside the real limits. Test flights use other seeds and other maneuver parameters than training, apart from
  hover, which has none.
- `Test_data_0` equals `Training_data_0`: leave it out of every new test set. New results on recordings use
  tests 1-3 (free flight) and 4-10 (external wrench), and state the thrust range.
- `effects` always apply to the real drone. For `D` this is the definition of the paper (eq. 28 and table I,
  `d1 = d2 = 0.1`); the thesis code puts the drag in the model instead. The page says which one it uses.

Presets: `perfect`, `M`, `G`, `MG-1`, `MG-2` set `errors` only, as in the plan. `D` is
`effects {air_drag: 0.1, rotor_friction: 0.1}`; `MGD` is `D` plus the errors of `MG-1`.

**Fixed experiments** (`knode_drone.setup.EXPERIMENTS`), the ones the page opens with, already trained:

| Preset | Title | What is wrong |
|---|---|---|
| `wrong-parameters` | Wrong parameters | mass -15%, inertia +20%, tilt +10%, arm -5%, c_t -20%, c_f +20%: larger than in the paper |
| `unknown-load` | Unknown load | payload 0.4 kg, air drag 0.1, rotor friction 0.05; exact parameters |
| `quadrotor-battery` | Battery | quadratic thrust, saturation, battery, air drag 0.1 |
| `MG-1` | As in the paper | the errors of the paper |

## 3. Exported model

One JSON file per model, read by the page and by Python. Output is always the residual `r`.

```json
{"format": 1, "setup": {}, "key": "...", "model": "linear+network", "hash": "...",
 "inputs": ["u0", "...", "vb0", "vb1", "vb2", "w0", "w1", "w2"],
 "linear": {"A": [[6 rows, one column per input]], "b": [6]},
 "nets": [{"inputs": [0, 1], "outputs": [0, 1, 2], "mean": [], "std": [], "scale": [],
           "layers": [{"W": [[]], "b": []}]}],
 "lag": null,
 "metrics": {"horizons": [0.1, 0.5, 1, 2],
             "free": {"physics": {"position": [], "linear": [], "angular": []}, "model": {}},
             "wrench": {},
             "observer": {"gain": 100,
                          "free": {"physics": {"force": 3.9, "torque": 0.28}, "model": {}},
                          "wrench": {}}},
 "data": {}, "seed": 0, "seconds": 12.3, "commit": "abc1234"}
```

- Input names: `u<i>`, `vb<i>` body velocity, `vw<i>` world velocity, `w<i>` body rates, `f<i>` and `t<i>`
  external force and torque, `voltage`.
- `r = A z + b + sum over nets of scale * net((z[inputs] - mean) / std)`. ReLU between layers, last layer
  linear. `linear` may be null, `nets` may be empty.
- `lag`: null, or `{"tau": s}`: the model filters `u` with a first-order lag before using it, in the
  physics and in the residual.
- `metrics` are RMSE on test flights, one block per use of the model. Predict: error at the end of the
  horizon, position [m], linear [m/s] and angular [rad/s]. Estimate the wrench (`observer`): error of the
  estimate, force [N] and torque [N m], first second left out; `physics` is the MO, `model` the NeMO. `gain` [1/s]
  is that of the NeMO. `gain_physics`, optional, is that of the MO, written when it is another; without it `gain`
  is that of both. The gains are in `src/knode/runs.py`: one without sensor noise (100/s), one per observer with
  it, chosen on validation flights (`results/noise_gain.md`).
- Networks are trained on uncorrelated inputs (PCA whitening). The change of coordinates is folded into the
  first `W`: a reader of the file does not need to know.

**Models shipped with the static page**: `web/models/<preset>.<model>.json`, and `<preset>.<model>.noisy.json`
for the fixed experiments trained with sensor noise. `web/build.py` inlines all of them; the page finds a model
by `key`, `model` and `data.noise`. They are written by `experiments/export_models.py`, first seed only. Round
weights to 7 significant digits.

Extra keys: `thrust_range`, `validation`, `stopped`, `version`. `on_progress` also reports the phases
`flights` and `lag`, with `step`, `steps`, `elapsed` and no losses. `train` also accepts `runs_dir`, `config`, `force`.

## 4. Python API

```python
knode_drone.setup:    Setup(platform, errors, effects), key(setup), run_hash(...), PRESETS
knode_drone.hexarotor: HexaParams, believed(params, errors), allocation(params) -> (6, 6)
knode_drone.platforms: make_real(setup), make_model_dynamics(setup) -> f(x, u, w_ext, residual)
                      fly_setup(setup, maneuver, seconds, seed, ...) -> Flight
knode_drone.recorded: load_recorded(source, "train" | "free" | "wrench") -> list of flights
knode_drone.thesis:   load_thesis_model() -> exported model dict (section 3)
knode.residual:       predict(exported, z), rollout_error(...), observer_error(...), fit_linear(...),
                      fit_network(..., stages=(Stage(horizon, iterations, batch, ...), ...))
knode.runs:           train(setup, model, seed, data, on_progress, should_stop) -> exported dict,
                      cached in runs/<hash>/model.json
```

`residual` is `None`, an array of wrenches, or a function `r(x, u, w_ext)`. `fly_setup` also takes
`wrench`, `excitation` and the maneuver `"random"`; `Flight.wrench` holds the applied push. The model
`thesis` has `seconds: null`. `knode.residual.predict` replaces `knode_drone.residuals.evaluate`: keep one
implementation. With motor lag the hexarotor thrust is updated once per sample and then held:
`T += (1 - exp(-dt / tau)) (u - T)`; JavaScript must do the same. The filter starts from the hover thrust (true for the drone, believed
for the model). In one preset, `metrics` of every shipped model use the same test flights.

`on_progress` receives `{"phase", "step", "steps", "loss", "physics_loss", "elapsed"}`. While the networks
train, `step` counts integration steps, so that `step / steps` is roughly the time spent. A `Stage` with horizon
0 is the regression on the residual wrench of single samples.

## 5. Lab server

`127.0.0.1` only. Rejects requests whose `Host` or `Origin` is not the server itself. JSON in and out;
errors are `{"error": "..."}` with a 4xx or 5xx status.

| Request | Answer |
|---|---|
| `GET /` | the page |
| `GET /api/status` | `{"lab": true, "commit": "...", "models": ["linear", "linear+network", "paper"]}` |
| `GET /api/model?hash=H` | exported model of a run, or 404 |
| `POST /api/train` `{"setup", "model", "seed", "noise"}` | `{"job": "id"}`; one job at a time, otherwise 409 |
| `GET /api/jobs/<id>` | `{"state": "running" / "done" / "stopped" / "failed", "progress": {}, "hash", "error"}` |
| `POST /api/jobs/<id>/stop` | same as above |
| `GET /api/runs` | list of `{"hash", "name", "setup", "model", "seed", "seconds", "metrics", "commit", "noise", "version"}` |
| `PATCH /api/runs/<hash>` `{"name"}` | the run |
| `GET /api/runs.csv`, `/api/runs.json` `?hash=a&hash=b` | export |

The page polls the job twice per second. It trains a linear fit before any other model of a setup, so that
every comparison has one. Runs of an older `version` stay in the list, marked, and are never picked by themselves.
A setup that the autopilot cannot fly fails with a sentence for the reader.

## 6. Scene

`web/scene/dist/scene.js` is one classic script, no network, that defines `window.LabScene`:

```js
const scene = LabScene.create(container, { platform: "hexarotor", view: "overlay", simple: false });
scene.setDrones([{ key: "real", label: "Real drone", color: "#...", ghost: false }, ...]);
scene.setState("physics", { pos: [x, y, z], quat: [w, x, y, z], rotors: [rad/s, ...] });
scene.setVisible("physics", true);
scene.setTrail("physics", [[x, y, z], ...]);   // may be empty
scene.setView("overlay" | "side");  scene.setPlatform(name);  scene.setSimple(true);
scene.render(timeSeconds);  scene.resize();  scene.dispose();
scene.mode;                                     // "webgl" or "simple"
```

Options of `create`, all optional: `look` (`"field"`, or `"studio"`: a light grey drone on the background of the
page, without the field), `overlay` (true; false leaves labels and arrows to the page, which places them with
`project`), `ghostsWithWrench` (false), `wrenchScale` (N per metre of arrow, default 5), `quality` (0..3,
automatic if missing), `gapPanel` and `wrenchPanel` (true: the two boxes with numbers, hidden by the page, which
shows its own). `cameraZoom`, `cameraSway`, `cameraLookBelow`, and `cameraAzimuth` and `cameraElevation` in radians
(from the drone to the camera), adjust the camera.

```js
scene.frame(points, margin, nearest); // stand still where all the points are in view, at least `nearest` metres away; null follows the drone again
scene.setGapLabels(true);         // write the distance on the line from each ghost to the real drone
scene.project([x, y, z]);         // CSS pixels {x, y, scale} of a world point, as last rendered
scene.setGhostsWithWrench(bool);  // in overlay view ghosts are hidden while a wrench is drawn, unless this is on
scene.info();                     // renderer, quality, frame rate, position of the drone in its panel
```

A ghost that leaves the picture keeps its name at the edge, with an arrow and its distance.

World axes: x forward, y left, z up, metres, ground at z = 0. Without WebGL it falls back to `simple`,
with the same interface. The scene never computes physics.

**Trajectory file**, for the scene, the GIF and the fixture `tests/data/trajectory.json`:

```json
{"platform": "hexarotor", "dt": 0.016, "horizon": 0.5,
 "drones": {"real": {"label": "Real drone", "ghost": false,
                     "frames": [[t, x, y, z, qw, qx, qy, qz, rotor speeds...]]}}}
```

**External wrench.** Force and torque, true and estimated, drawn on the solid drone:

```js
scene.setWrench("real",    { force: [x, y, z], torque: [x, y, z] });  // applied, body frame, N and N m
scene.setWrench("physics", { force, torque });   // estimated by the observer with the physics model
scene.setWrench("learned", { force, torque });   // estimated with the learned residual
scene.setWrench("real", null);                   // hide
```

A wrench may carry a `name` ("Push", "MO", "NeMO"), written at the tip of its force.

Force is a straight arrow from the center of mass, torque a curved arrow around its axis. Both use the
colour of their source; the true one is solid and thicker, the estimates are thinner and drawn beside
it. One fixed scale for all sources, printed on screen (for example "1 m = 5 N"), with the values in N.
Below 0.1 N or 0.05 N m nothing is drawn. The simple mode draws them too.

In a trajectory file, each drone may have `"wrench": [[t, fx, fy, fz, tx, ty, tz], ...]` on the same
times as `frames`: applied for `real`, estimated for the others.

## 7. External-wrench observer

Momentum-based observer of the paper (section II-C and IV), in `knode_drone.observer`:

    w_hat = K_I (rho - rho_hat),   d rho_hat/dt = M_b * dv_model(x, u, w_hat, residual),   rho = M_b v

`observe(dynamics, states, inputs, dt, gain, residual=None) -> (N, 6)`, body frame; several flights of one
length can go together, `(N, flights, 13)`. Without a residual it is
the MO of the paper, with it the NeMO. It never sees the true wrench. Models are trained without
external wrench. `fly_setup(..., wrench=profile)` applies a known push to the real drone, and
`Flight` stores it as ground truth. Results report the RMSE of the estimate, force [N] and torque [N m],
in hover and free flight, with and without a push: a good observer also reads zero when nobody pushes.

The page has its own JavaScript observer, checked against Python. A "Push the drone" control applies a
known wrench. Predictions are not told about the push, so with a push every ghost drifts: say so on
the page. Without noise the estimate lags by 1/K_I = 10 ms; this lag alone gives 0.198 N / 0.225 N m on the
recorded tests, so it is the floor of the gain, not the quality of a model.

## 8. Colours

Real `#1b1f24`, physics `#b4500f`, learned and linear `#1a5fc4` (linear dashed), residual `#b0246c`. Dark
values are in `web/template.html`. The 3D scene uses the light values in both themes. The colour follows the model, everywhere.
