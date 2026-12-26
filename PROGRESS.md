# Progress of the KNODE lab

Plan: `KNODE_LAB_PLAN.md`. Contracts: `docs/interfaces.md`. Branch: `feature/knode-lab`. Never push.

| Wave | State |
|---|---|
| 0 Agents, contracts, fixture | done |
| 1 Hexarotor and old weights; renderer choice; first review | next |
| 2 Training, page, server | |
| 3 Final scene, quadrotor, motor lag | |
| 4 README, GIF, final review | |

## Findings

- The table of old weights in the plan is reproduced to 5 digits by an independent script.
- `Test_data_0` and `Training_data_0` at `5e86b7e` are the same file. It is a hover, excluded from new tests.
- With an external wrench, the true parameters do not reproduce the recordings: 0.015 m/s and 0.040 rad/s
  at 0.5 s, 0.91 m/s at 2 s. In free flight they do. The cause is open.
- A least-squares linear residual reaches 3e-5 m/s at 0.5 s in free flight, better than in the plan.
- Request added: the video shows the external wrench, true and estimated (MO and NeMO). Contract sections 6-7.
