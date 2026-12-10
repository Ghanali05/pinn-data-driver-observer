# Checking the numbers

`sh verify_quick.sh` (about 10 minutes, no training) writes the evaluation outputs to `check_out/`. Compare them with the values below.
Evaluation of the saved networks is deterministic. Retraining may differ in the third or fourth digit.

## Test 1 (`lti/`)
| File | Expected |
|---|---|
| `heldout.py` | learned gains [5.20, 6.48], [5.26, 6.45], [5.20, 6.49]; margin -0.099 / -0.100 / -0.099; unseen RMSE x2: L0 0.1458, L* 0.1512, PINN 0.1475 |
| `gamma_check.py` | exact H-infinity: L0 1.552, L* 1.817, PINN 1.570-1.584; bound ratios 0.17 / 0.48 / 0.46-0.52; min gamma_L2: L-bar 3.87, L0 3.94, L* 3.61 |
| `classical_baseline.py` | classical RMSE x2 on the training trajectories: 0.098 / 0.102 (400 points), 0.113 / 0.115 (150 points) |
| `multi_table.py` | 400 points: mean 0.181, 0-2 s 0.26-0.47, after 8 s 0.041-0.053; 150 points: mean 0.221, 0.23-0.71, 0.037-0.068 |
| `baseline_eval.py` | APINN-Obs constant-gain RMSE x2 0.198; online variant 8.96; decay 0.28-0.32; SDP infeasible at sigma = 2 |

## Test 2 (`pendulum/`)
| File | Expected |
|---|---|
| `heldout5.py gf1.15,gf1.3 0,1` | RMSE x2: L0 0.2012, L* 0.1932, PINN 0.1868 / 0.1853, EKF 0.0328 |
| `ic_test.py` | start [y(0), 0]: RMSE x2 L0 0.0643, L* 0.0664, PINN 0.0697 / 0.0712 |
| `diag_nn1.py` | NN1 windows 0.515 / 0.128 / 0.122; deployed 0.122 / 0.014 / 0.013 |
| `verify_pendulum_math.py` | 6x6 and 2x2 matrices at the optimum about -1e-9; gain-bound ratio 0.415; decay check passes |
| `lipschitz_forms.py` | structured form 7.80 / 8.74 / 9.63 / 11.30 / 14.89 for l = 1, 2, 3, 5, 9.81 |

## Things that are fixed by design
gamma = (1 + s) gamma* with s = 0.10 (Test 1) and 0.15, 0.30 (Test 2); kappa_P = 1 (so lambda_min(P) = 1 at the trained optimum);
tau = tau* is not trained; w_cert = 100, w_res = 1, delta = 0.1; no data term.
