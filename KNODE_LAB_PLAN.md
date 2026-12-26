# KNODE Lab: plan for the second iteration

For Claude Code. Repo: `MRAV_KNODE`. Start from branch `feature/hybrid-model-library` (commit `7181cd7`) and work on a new branch, `feature/knode-lab`. Code, UI and docs in English. The rules in `CLAUDE.md` still apply unless this file says otherwise.

## Goal

Turn the demo page into a lab. Gabriele must be able to:

1. understand at a glance what he is looking at
2. choose which uncertainties separate the real drone from the physics model, as in his thesis
3. add extra dynamics to the real drone
4. train a model on the simulated data, or load a pretrained one instantly
5. compare models fairly

The battery is one example of an uncertainty, not the subject of the page.

## What is wrong today

Keep the maneuver selector: Gabriele likes it. The rest of his feedback:

| Feedback | Cause |
| --- | --- |
| "Physics + network flies as badly as the real drone" | That is the correct result: the model should reproduce the real drone, including its fall. The page never says so |
| "I can't tell what each drone is" | Three equal cards, each with its own drone. Nothing says one is the truth and two are predictions |
| "Same commands / Own controller" is unclear | The labels do not say who computes the commands or what is being tested |
| The charts need study | Titles describe axes, not findings |

There is also a problem with the test itself. Under "Same commands" each model flies open loop from takeoff until something lands. Errors accumulate for seconds, so even a good model drifts away. `results/battery.md` shows the network is accurate at short horizons: 0.042 m against 0.297 m for the physics at 0.5 s. The page shows the regime where it looks worst.

## Facts already checked

These were verified on 26 December 2026 by reading the history and running the numbers. Reproduce them, do not assume them.

### Pretrained weights exist, but only in git history

They are absent from the current tree. They were deleted in `f4ca792` and are still in `5e86b7e`:

```bash
git show 5e86b7e:KNODE/data/models_32_128_16_M_G_D_RK4/ReLU/KNODE_training/model_alpha_1.pt > <destination>
```

| Path at `5e86b7e` | Trained with | Verdict |
| --- | --- | --- |
| `KNODE/data/models_32_128_16_M_G_D_RK4/...` | MG-1 | **Use this one** |
| `KNODE/data/models_32_128_128_16_M_G_D_RK4/...` | MG-1 | Works, worse than the one above at 0.5 s and 2 s |
| `KNODE/trained_models/models_32_M_G_2_RK4/...` | MG-2 | Rotation much worse than physics alone |
| `KNODE/trained_models/models_32_M_G_2_p50_RK4/...` (alpha 1, 25, 50) | MG-2 | Same problem |

For the MG-2 weights the convention used in training may differ from the published code. Do not show them unless you find a convention under which they beat the physics.

Twist prediction error of the first model, RMSE, linear [m/s] / angular [rad/s]:

| Horizon | Physics alone, MG-1 | Physics + old network |
| --- | --- | --- |
| **Free flight, tests 0-3** | | |
| 0.1 s | 0.0245 / 0.0072 | 0.0008 / 0.0058 |
| 0.5 s | 0.1182 / 0.0278 | 0.0090 / 0.0219 |
| 2 s | 0.7682 / 0.1094 | 0.4624 / 0.0783 |
| **With external wrench, tests 4-10** | | |
| 0.1 s | 0.0247 / 0.1595 | 0.0023 / 0.1585 |
| 0.5 s | 0.2287 / 0.5899 | 0.2045 / 0.5825 |

Read it honestly: translation improves a lot, rotation barely.

Protocol: test files from `5e86b7e` (`KNODE/data/Test_data_0` to `_10`), start every 20 samples from index 5, RK4 at 4 ms, recorded `gamma` and external wrench as inputs, error at the end of the horizon. As a check, the true parameters with `d1 = d2 = 0.001` reproduce the recorded data almost exactly.

Traps when loading them:

- Use the library code from the same commit. The network output is a **body-frame wrench**: `dv = dv_physics + M^-1 * T * network(v, gamma, w_ext)`.
- Each branch has 12 inputs: 3 velocities, 6 rotor thrusts, 3 external wrench components.
- `KNODE.load_model` in the published code passes `input_size` and `output_size`, which the constructor does not accept. Write a small loader.
- The physics must have exactly the MG-1 errors. With other parameters the weights are meaningless.
- `MG_D` in the folder name is misleading: the model README says `dumping: 0`.
- The `models_32_128_16_M_G_D_RK4` README now in `main` lists the true parameters. In that setup there is almost nothing to learn. Use the README at `5e86b7e`.

These weights belong to the thesis hexarotor (2.81 kg, six tilted rotors, thrust as input). They cannot be used on the 1 kg quadrotor with the battery.

### A linear residual beats the old network on the thesis uncertainties

With errors only in mass, inertia and allocation, the missing wrench is linear in the rotor thrusts. A least-squares fit on the recorded training flights, with thrusts, velocities and a constant as inputs, takes a fraction of a second:

| Free flight | Old network | Linear fit |
| --- | --- | --- |
| 0.5 s | 0.0090 / 0.0219 | 0.0014 / below 0.0001 |
| 2 s | 0.4624 / 0.0783 | 0.0048 / 0.0001 |

This is noise-free data, so it flatters the linear fit. Two consequences:

- **Always include the linear residual as a baseline.** Anyone technical will ask.
- **The network earns its place only on nonlinear effects**: quadratic thrust, battery, saturation, motor lag.

## 1. Two platforms

| Platform | Purpose |
| --- | --- |
| **Thesis hexarotor** | Uncertainty table, pretrained weights, instant comparison. Default |
| **Quadrotor with battery** | Nonlinear effects. Uses the existing simulators and `web/network.json` |

Both share one interface: parameters, effects, controller, maneuvers, training, export. Keep `paper/` untouched and write a clean batched version of the hexarotor, tested against the recorded flights.

## 2. The page

### First screen

One scene, not three cards:

- **Real drone**: solid.
- **Physics model** and **Physics + learned residual**: translucent predictions, drawn over it in their own colours, labelled directly on the drones.
- One sentence above, always visible: *"The solid drone is the truth. The ghosts are predictions. The closer a ghost stays to the solid drone, the better the model, even when the drone falls."*
- Two large numbers: how far each prediction ends from the truth.
- A plain verdict, for example: "Over the next 0.5 s the physics misses by 12 cm, the learned model by 1 cm." Compute it. If the learned model loses, say so.

Offer a "side by side" view as a secondary option.

### Tests instead of "who is in control"

| Label | What happens | Text on the page |
| --- | --- | --- |
| **Short prediction** (default) | Every horizon, the ghosts restart from the real state and receive the same commands | "Can the model predict the next moment?" |
| **Free run** | Ghosts start together with the real drone and are never corrected | "Small errors add up. Expect every model to drift." |
| **Closed loop** | Each has its own copy of the same autopilot | "How does each one behave when it can correct itself?" |

Selectable horizon: 0.1, 0.5, 1 and 2 s. Free run stops when a drift limit is reached, with a message explaining why.

Next to the selector, show who computes the commands. In Short prediction and Free run, the commands come from the autopilot flying the **real** drone.

### Uncertainty table

The centre of the lab, modelled on the thesis:

| Parameter | True value | Error | Model believes |
| --- | --- | --- | --- |
| Mass | 2.81 kg | -2.5% | 2.74 kg |
| Inertia | ... | +3.5% | ... |
| Rotor tilt | 0.349 rad | +5% | ... |
| Arm length | 0.390 m | -2.5% | ... |
| Torque coefficient | 0.0203 | -20% | ... |
| Thrust coefficient | 0.001175 | +20% | ... |

The error is editable, by slider and number. The other columns are computed. Presets, from `KNODE_library.py`:

| Preset | Mass | Inertia | Tilt | Arm | c_t | c_f | Drag |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Perfect | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| M | -2.5% | +3.5% | 0 | 0 | 0 | 0 | 0 |
| G | 0 | 0 | +10% | -5% | -40% | +40% | 0 |
| MG-1 (default) | -2.5% | +3.5% | +5% | -2.5% | -20% | +20% | 0 |
| MG-2 | -2.5% | +3.5% | +10% | -5% | -40% | +40% | 0 |
| D | 0 | 0 | 0 | 0 | 0 | 0 | 0.1 |
| MGD | as MG-1 | | | | | | 0.1 |

### Extra dynamics of the real drone

Separate switches, each with a strength: air drag, rotor friction, quadratic thrust, saturation, motor lag, battery, unknown payload, steady wind. Show only those the platform supports.

One line must make the split clear: **"The table changes what the model believes. The switches change what the real drone does."**

### Model status

Whenever the setup changes, the learned model must show one state, and never be used silently outside its own setup:

- **Ready**: pretrained or cached for exactly this configuration.
- **Not trained for this setup**: ghost hidden, "Train" button shown.
- **Training**: progress, loss against the physics baseline, stop button.

A "Use anyway" option may show how the model generalizes, with a visible warning.

### Charts

Two, with titles that state the finding, computed from the data:

1. **Error against prediction horizon** for physics, linear residual and network, on test flights. This is the main chart.
2. **What is missing**: true residual and learned residual over time, one axis at a time, linked to the current instant.

Keep "error by distance from hover" for the quadrotor, under a "More" section. Label curves directly and always show units.

### Experiments

A list of runs with setup, model, training time and error at 0.1, 0.5 and 2 s. Runs can be selected to compare, renamed, and exported to JSON and CSV with configuration, seed and commit.

## 3. Architecture

- `uv run knode-lab` starts a small Python server on `127.0.0.1` only and opens the page. Simulation, training and storage live in Python.
- Animation runs in the browser with the JavaScript physics. Every platform and effect must match Python in a test, as today.
- The static `web/index.html` keeps working without a server. It ships the presets with ready models, and training is replaced by a note on how to start the lab.
- Runs go to `runs/<hash>/`. The hash covers platform, errors, effects, dataset, architecture and seed, so repeating a setup loads the result.

## 4. Training

### Fast by default

Target on the author's CPU: under 1 minute for a hexarotor setup. Report the time measured.

1. **Linear residual first**, by least squares on the one-step residual.
2. **Residual = linear part + small network.** Start from the linear solution with the last network layer at zero, so training starts from a good model.
3. **Train on one step, then fine-tune** on horizons 25 and 50, in batches.
4. Stop early on validation, keep the best weights.

Offer three models: linear only, linear + network, and the paper architecture without the linear part.

### Data

- Reuse the recorded training flights for the presets. They came from the true parameters and a controller, so changing what the model believes does **not** require new flights.
- Changing the real drone's dynamics **does** require new flights. Generate them automatically.
- The recorded files in `main` have friction 0, those at `5e86b7e` have 0.001. Record which set each run uses.
- Split by whole flight. Never train on test flights.
- Offer sensor noise, and use it for at least one published comparison.

### Training to run now

1. Load the old MG-1 network and reproduce the table above.
2. Train linear, linear + network and paper architecture for M, G, MG-1, MG-2, D and MGD. Three seeds for the networks.
3. Train on the quadrotor with quadratic thrust, battery, saturation and drag. Then add motor lag as a separate case.
4. Ship the resulting models with the static page.

### Known failure: motor lag

`NOTES.md` explains that the rotation branch mistakes the motor lag for negative damping and diverges at 2 s. Do not hide this by only disabling the branch. Compare:

- translation only, as today
- estimated motor speeds added as model states, with a first-order lag whose time constant is learned
- a short history of past commands as input

## 5. Checks on the thesis code

Report these to Gabriele in `NOTES.md`. Do not change `paper/`, and do not claim they affect the published results without testing.

- In `Simulation_Library.py` the reference accelerations carry an extra factor 2: the second derivative of `A sin(2πft)` is `-A (2πf)² sin(2πft)`.
- In `data_simulator.py` the comment says `G γ d2`, but the code subtracts `d1 * gamma` directly from the wrench.
- Linear velocity is in the world frame, but its drag term is rotated as if it were in the body frame. In the new code, make the frame explicit and test it.
- `KNODE_model_test.py` calls the prediction function without the rotation matrix it now needs.

## 6. Realistic scene for the page and the GIF

The current wireframe drones look like a diagram. The first screen and the README GIF need a believable drone in a believable place.

**Choose the renderer first.** Build the same five-second shot with the first option, check it on the author's CPU-only PC, and move to the next only if it fails the checks below. Write the choice in `NOTES.md`.

| Option | Use | Trade-off |
| --- | --- | --- |
| **Three.js in the page** (first choice) | Page and GIF from the same scene | Realistic materials, light and shadows in the browser. Interactive |
| MuJoCo offline renderer | GIF only | Already close to the Python code, plainer look |
| Blender, Cycles on CPU | GIF or video only | Best image, slow without a GPU, not interactive |

Isaac Sim is excluded: the PC has no GPU. Gazebo is excluded: Gabriele dislikes how it looks.

**Rendering never changes the physics.** The renderer only draws trajectories from the project's own simulators. State this in the README: a realistic image is not a realistic validation.

What the scene needs:

- An outdoor test field or a flight hall with a few objects of known size, so height and drift are readable.
- Physically based materials, one sun or main light, soft shadows, sky lighting, spinning rotors with motion blur, slight camera movement.
- The hexarotor modelled with its real geometry: six arms of 0.39 m and rotors tilted by 20 degrees. Build it from simple shapes. Do not show a quadrotor in its place.
- For the quadrotor, a simple original model, or the Skydio X2 or Crazyflie 2 from MuJoCo Menagerie. Check and credit the license, and do not imply the parameters are those of that product.
- The ghosts must stay easy to read. If realism hides the comparison, reduce the realism.

Checks:

- at least 30 frames per second on the author's PC at normal window size, with a "simple view" switch and automatic fallback if WebGL is missing
- the static page still opens with a double click and no network. Bundle libraries and assets, and keep the total under about 15 MB
- every external model, texture and sky is listed with source and license in `ASSETS.md`

**External wrench (added on request of Gabriele, 26 December 2026).** The video also shows the external
force and torque: the true ones and the ones estimated by the momentum observer, with the physics model
(MO) and with the learned residual (NeMO). See `docs/interfaces.md`, sections 6 and 7.

**GIF:** 6 to 8 seconds, looping, under 8 MB, generated by a script from a real run. It must tell one story without text around it: same commands, the physics ghost leaves the real drone, the learned ghost stays close. Use the short prediction or a horizon where this is true in the data, and print the horizon on the image. Also export an MP4 for interviews.

## 7. Work split across subagents

The purpose is to spend less on the most expensive model and to run independent work in parallel. Subagents count toward the same usage limits, and each one has to read its own context. Splitting everything would cost more, not less.

### Setup

Run the main session on **Sonnet** as coordinator. Before writing any product code, create these files in `.claude/agents/`:

| Agent | Model | Does | Writes only in |
| --- | --- | --- | --- |
| `dynamics-engineer` | opus | Hexarotor, frames, old-weight loader, residual definition | `src/knode_drone/`, `tests/test_hexarotor*` |
| `training-engineer` | sonnet | Linear baseline, fast training, cache, motor-lag study | `src/knode/`, `experiments/`, `tests/test_training*` |
| `lab-server` | sonnet | Local server, jobs, progress, runs and export | `src/knode_lab/`, `tests/test_lab*` |
| `page-engineer` | sonnet | Layout, uncertainty table, charts, JavaScript physics | `web/` except `web/scene/`, `tests/test_web*` |
| `scene-artist` | sonnet | Realistic scene, drone models, GIF and MP4 | `web/scene/`, `docs/images/`, `ASSETS.md` |
| `runner` | haiku | Runs tests and training scripts, collects numbers, reports failures in under 20 lines | nothing outside `runs/` |
| `reviewer` | opus | Checks numbers, physics and claims at two moments only. Read-only | nothing |

Example file:

```markdown
---
name: training-engineer
description: Implements the linear baseline, fast hybrid training and the run cache. Use for work in src/knode and experiments.
tools: Read, Write, Edit, Glob, Grep, Bash
model: sonnet
isolation: worktree
maxTurns: 60
---
Read section 4 of KNODE_LAB_PLAN.md and docs/interfaces.md. Work only in your folders.
Never use test flights for training. Never push.
Finish with: what changed, test results, open problems. At most 20 lines.
```

- Leave `Agent` out of every `tools` list, so subagents cannot start others.
- Use `isolation: worktree` for the agents that write code. Give `reviewer` only `Read, Glob, Grep, Bash`.
- `runner` works in the main checkout, because ignored files such as `runs/` do not travel between worktrees.
- The turn limit is a starting value. Raise it only if a task stops while making real progress.

### Contracts before parallel work

The coordinator writes `docs/interfaces.md` first, and commits it:

- state, input and frame conventions, with units
- the configuration format and its hash
- the exported model format
- the server endpoints and progress messages
- the format of a trajectory passed to the scene: time, position, attitude, rotor speeds for each drone

An agent that needs a contract changed reports it. Only the coordinator edits that file. Provide a small recorded trajectory as a fixture, so page and scene can start before the server exists.

### Waves

| Wave | In parallel | Gate before the next |
| --- | --- | --- |
| 0 | Coordinator alone: agents, contracts, fixture | Files committed |
| 1 | `dynamics-engineer`, `scene-artist` (renderer choice) | Old-weight table reproduced. **First `reviewer` check** |
| 2 | `training-engineer`, `page-engineer`, then `lab-server` | Page works on the hexarotor with old weights and linear residual |
| 3 | `scene-artist` (final scene), `training-engineer` (quadrotor, motor lag) | Models and results generated |
| 4 | Coordinator: README, integration. `scene-artist`: GIF | **Final `reviewer` check** |

### Saving usage

- At most **three** subagents at once.
- Give each task a short brief: goal, files, contract, acceptance test. Point to a section of this plan instead of pasting it.
- Training runs as a script with output written to a file. No agent should watch it or read full logs.
- Do small edits directly. Start a subagent only for work worth more than a few minutes.
- After each wave: merge, run the full test suite once, commit, and update `PROGRESS.md` with what is done and the next step. If usage runs out, a new session must be able to resume from that file alone.
- If a Sonnet agent fails twice on the same problem, give that single problem to `dynamics-engineer`, with the evidence. Do not move the whole task to Opus.
- If usage is running low, cut in this order: motor-lag study, MP4, quadrotor in the lab, run comparison. Never cut the old-weight test, the linear baseline or the clear first screen.

## Order and definition of done

The waves in section 7 implement this order. Commit after each step, with tests passing.

1. **Old weights**: loader, hexarotor and a test that reproduces the table within 5%.
2. **Page on the hexarotor** with overlay, three tests, uncertainty table and presets, using the old weights and the linear residual. *Show this to Gabriele before going further, if he is available.*
3. **Training** with cache, progress and stop.
4. **Quadrotor** and extra dynamics in the same page.
5. **Motor lag comparison.**
6. **Realistic scene, README, GIF and results**, regenerated by scripts.

Finished when:

- someone who has never seen the project can say, after ten seconds on the first screen, which drone is real, what the ghosts are and which model is better. Only a person can confirm this, so list it as "to be checked by Gabriele"
- opening the page shows a working comparison with no training
- changing one value in the table marks the model as not trained, and training it updates the ghost
- the linear baseline appears in every result, including where it beats the network
- the page works at phone width, with no console errors, and JavaScript matches Python

## Rules

- Do not tune the demo so the network wins. If it loses, show it.
- Do not weaken a test to make it pass.
- No `sudo`. Never run `git push`, in the main session or in a subagent. Work only in this repository.
- After three different failed attempts at a problem, write it in `NOTES.md` and continue with what does not depend on it.
- End with a short summary at the top of `NOTES.md`: what works, what does not, what was not tried.
