# Working notes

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
- **Separate branches** for translation and rotation: optional in the library.
- **Name**: `knode` is provisional.
- **Repository**: the library lives in `MRAV_KNODE` on a branch; the paper code is in `paper/`.

## Simulators

- With every effect switched off the real drone still has thrust quadratic in the command: the
  linearization error of the nominal model remains, and is zero only at hover.
- Parameters (1 kg, 4 cells, 1.5 Ah) are plausible but not identified on a real drone.
- The logged command is the one requested by the controller, before saturation.
