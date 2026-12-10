# Where every number of Chapter 4 comes from

Status: **R** = re-run on 2026-12-05 with the code in this repo and the output file saved here (networks retrained from scratch unless noted).
Commands are run inside `lti/` or `pendulum/`. Output files are in the `results/` folder of that directory.

## Test 1: spring-mass-damper (`lti/`)
| Thesis item | Command | Output | Status |
|---|---|---|---|
| Plant and design: gamma* = 7.226, gamma_L2* = 3.613, L* = [7.24, 11.25], training gamma = 7.948 | `System4.py` (printed on import) | top lines of `heldout_out.txt` | R |
| Fig. 4.1, one record: margin -0.099, gamma_L2 = 3.974, L = [7.56, 9.79], RMSE 0.0362 / 0.226 | `python Train_4_N.py` | `Train_4_N_out.txt`, `training_Model4_Noisy_V2.pdf` | R |
| Training at gamma = gamma* (margin +0.010, not certified) | `GAMMA_SLACK=0 python Train_4_N.py` (see top of the output file) | `Train_4_N_gamma_star_out.txt` | R |
| Loss-term ablations (w_cert = 0: +1.5e4; w_res = 0: margin -0.0998, RMSE x1 6.62, eps_res 92) | `bash run_ablation.sh` | `abl_nocert_out.txt`, `abl_nores_out.txt` | R |
| Fig. 4.2, K = 6 records, seed 0 | `python Train_4_N_MultiNoisy.py` | `Train_4_N_MultiNoisy_out.txt`, `training_Model4_MultiNoisy_V2.pdf` | R (weight difference to `net_nc400_0.pt` = 0) |
| Table 4.1, NN1 rows (400 and 150 points, 3 seeds) | `TAG=nc400 NC=400 python multi_exp.py 1 <seed> 6000 500` and `TAG=nc150 NC=150 ...`, then `python multi_table.py` | `results_multi.jsonl`, `multi_table_out.txt` | R |
| Table 4.1, classical rows | `python classical_baseline.py` | `classical_baseline_out.txt` | R |
| 80/20 split sentence (test/train 1.05 and 1.07) | `python split_exp.py 0 random 6000 500` | `split_out.txt` | R |
| Table 4.2, 20 unseen trajectories; learned gains and margins | `python heldout.py` | `heldout_out.txt`, `heldout_results.json` | R |
| Table 4.3 and certificate paragraph (gamma_L2, exact H-infinity, bound ratios, decay rates) | `python gamma_check.py` | `gamma_check_out.txt`, `gamma_check.json` | R |
| Fig. 4.3, deployed observers on the first unseen trajectory | `python ../paper/make_fig_traj.py` | `paper/Plots/fig_lti_traj.pdf` | R |
| Abstract sentence on the APINN-Obs baseline (RMSE x2 0.198, online variant 8.96, decay 0.28-0.32, SDP infeasible) | `python baseline_eval.py` (networks `net_apinn_*.pt`; retrain with `python baseline_apinn.py <seed>`, about 12 min each) | `baseline_eval_out.txt`, `baseline_eval_results.json` | R (evaluation only; the baseline has no LMI, its networks are unchanged) |

## Test 2: inverted pendulum (`pendulum/`)
All pendulum networks: one noisy record, w_res = 1, 6000 Adam + 500 L-BFGS, tau fixed at tau*.
| Thesis item | Command | Output | Status |
|---|---|---|---|
| gamma* = 14.89, gamma_L2* = 7.445, tau* = 1.083, L* = [16.7, 40.0] | `System5.py` (printed on import) | top lines of any `results/*_out.txt` | R |
| Four networks, gamma = 1.15 and 1.3 gamma*, seeds 0, 1: margins -0.099/-0.100, gamma_L2 8.56 / 9.68, L-bar | `bash run_pend.sh` (= `GF=<f> python train5.py <seed> 6000 500 1 gf<f>`) | `results_pend.jsonl` | R |
| Training at gamma = gamma* (margin +0.005) | `GF=1.0 python train5.py 0 6000 500 1 gf1.0` | `gf1.0_out.txt` | R |
| Trainable tau fails (tau -> 0.147, margin +0.46) | `TAU_MODE=bounded GF=1.3 python train5.py 0 6000 500 1 bnd` | `tau_bounded_out.txt` | R |
| Fig. 4.4 (training run, seed 0, gamma = 1.3 gamma*), NN1 vs deployed RMSE 0.2547 / 0.0619 | `python Train_5_N.py` | `Train_5_N_out.txt`, `training_Model5_Pendulum_V2.pdf` | R (weight difference to `net5_gf1.3_0.pt` = 0) |
| 6x6 matrix, reduced 2x2 form, gain-bound ratio 0.415, decay check | `python verify_pendulum_math.py` | `verify_pendulum_math_out.txt` | R |
| Lipschitz forms (full Lipschitz infeasible; H with l^2 I 11.6-94.2; structured 7.80-14.89) | `python lipschitz_forms.py` | `lipschitz_forms_out.txt` | R |
| Table 4.4, 20 unseen trajectories from [0,0] (EKF row included) | `python heldout5.py gf1.15,gf1.3 0,1` | `heldout5_out.txt`, `heldout5_results.json` | R |
| Start from [y(0), 0], RMSE x2 0.064-0.071, early error 0.12-0.15 | `python ic_test.py` | `ic_test_out.txt` | R |
| NN1 on its training record (windows 0.515 / 0.128 / 0.122 against 0.122 / 0.014 / 0.013) | `python diag_nn1.py` | `diag_nn1_out.txt` | R |
| Fig. 4.5, deployed observers on the first unseen trajectory | `python ../paper/make_fig_traj.py` | `paper/Plots/fig_pend_traj.pdf` | R |

## Figures without data
`paper/figure_scripts/blk.py` draws the block diagram (Fig. 3.1), `alg.py` the flowchart (Fig. 3.2). Both write PDF.

## Not re-run, not in the thesis
The sigma scan and the time-varying sigma schedule of the earlier version were not repeated with the merged certificate and are not claimed.
Their scripts are in `pendulum/extra/` and `lti/legacy/`. Outputs of the earlier version are in `lti/results/legacy/`.
