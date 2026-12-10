# pinn-data-driver-observer

PINN-based state observer for linear and Lipschitz-nonlinear plants, trained so that a single merged LMI certificate
holds: exponential decay rate `sigma` and a bounded L2 gain from measurement noise and PINN residual to the estimation error.

Code, saved networks and result files for the Project Thesis (Chapters 3 and 4, appendix "Reproducibility Data"),
M.Sc. Automation & Control, RPTU Kaiserslautern. Author: Ghanali Prasad Jadhav.

| Test | Plant | Folder | Certificate |
|---|---|---|---|
| 1 | spring-mass-damper (LTI) | `lti/` | merged LMI, gamma* = 7.226, certified gain gamma_L2 = 3.97 at 1.10 gamma* |
| 2 | inverted pendulum (Lipschitz) | `pendulum/` | merged LMI + S-procedure sector multiplier, gamma* = 14.89, runs at 1.15 and 1.30 gamma* |

## Method in one paragraph
Observer: `x_hat' = A x_hat + B u + L (y - C x_hat)`, error `e = x - x_hat`, Lyapunov function `V = e' P e`.
NN1 gives `x_hat(t)` from `t` and the label `x_hat_0`. NN2 gives `R(t, r)` with `r = y - C x_hat`, and the gain is
`L = P^-1 R` with `P = P_hat P_hat' + kappa_P I` (`kappa_P = 1`). One merged LMI `M(P, R, sigma, gamma) <= 0` gives
`V' <= -2 sigma V + gamma^2 (|w|^2 + |eps|^2)`, hence the scale-free certified gain
`gamma_L2 = gamma / sqrt(2 sigma lambda_min(P))`. The loss is `w_cert * L_cert + w_res * L_res` (hinge on the eigenvalues of `M`
plus the PINN residual); there is no data term, and the true state is never an input or a label.
The deployed observer uses one constant gain `L_bar`, verified by the single test `lambda_max(M(P, P L_bar, sigma, gamma)) <= 0`.

## Quick start
    python -m venv .venv && source .venv/bin/activate
    pip install -r requirements.txt
    bash verify_quick.sh          # re-checks the thesis tables from the saved networks (CPU, a few minutes)

Retraining from scratch: see [`VERIFY.md`](VERIFY.md) and the commands below. Everything runs on CPU, one thread.

    cd lti
    bash run_ablation.sh      # single record (Fig. 4.1) and the two ablations, about 3 x 5 min
    bash run_rest.sh          # K=6 records (Fig. 4.2) and the 80/20 split
    python heldout.py; python gamma_check.py; python classical_baseline.py; python multi_table.py
    cd ../pendulum
    bash run_pend.sh          # four pendulum networks
    bash run_pend_eval.sh     # Fig. 4.4, tables and checks of Section 4.3

## Repository layout
    lti/          Test 1: System4.py (plant, SDP, lmi_matrix, gamma_l2), Network4.py, Loss4.py, training, evaluation,
                  saved networks (*.pt), results/
    pendulum/     Test 2: System5.py, Network5.py, Loss5.py, train5.py, Train_5_N.py, evaluation, saved networks, results/
    paper/        make_fig_traj.py, figure_scripts/ (block diagram, flowchart), Plots/ (vector PDFs used in the thesis)
    docs/         notes; docs/legacy holds earlier versions
    RESULTS_MAP.md   every table, figure and number of Chapter 4 -> script -> output file
    VERIFY.md        expected values for the checks
    verify_quick.sh  quick re-check script

Folders named `legacy/` (and `pendulum/extra/`) hold the earlier two-LMI version and side experiments.
They are kept for the record and are not used for any number in the thesis.

## Reproducibility
- Software used: Python 3.13, torch 2.15, numpy 2.5, scipy 1.18, cvxpy 1.9 with clarabel 0.11, matplotlib 3.11.
- Retraining reproduces the numbers to the third or fourth digit. Evaluation scripts that load the saved networks reproduce the tables exactly.
- Training at `gamma = gamma*` exactly cannot reach the margin `delta = 0.1` (the feasible set has no interior). The scripts use
  `gamma = (1 + s) gamma*`, with `s = 0.10` in Test 1 and `s = 0.15`, `0.30` in Test 2 (`GAMMA_SLACK` environment variable in `lti/System4.py`).
- In Test 2 the sector multiplier `tau` is fixed at its SDP optimum; a trainable `tau` collapses.

## Known limitations
- The merged bound is conservative: exact H-infinity gain 1.57 against a certified 3.97 in Test 1.
- In Test 2 the PINN observer is slightly worse than the classical gain `L0`/`L*`, and an EKF is more accurate but carries no guarantee.

## Citation
See [`CITATION.cff`](CITATION.cff). The thesis text is not part of this repository.

## License
No license has been chosen yet; all rights reserved until one is added.
