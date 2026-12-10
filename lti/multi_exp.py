"""
multi_exp.py   (Test 1, K = 6 noisy trajectories, merged certificate)
Usage: python multi_exp.py W_RES SEED EPOCHS LBFGS_ITER      env: NOISE (0.05), NC (400), TAG (nc400)
Loss L = w_cert L_cert + w_res L_res (no data term; the true state never enters).  Writes net_<TAG>_<SEED>.pt
and appends one json line to results_multi.jsonl.
"""
import sys, os, json, time
import numpy as np, torch
from System4 import A, B, C, D_w, n, p, P0, R0, SIGMA, GAMMA, lmi_matrix, gamma_l2, simulate_true, u_input
from Network4 import PINNObserver
from Loss4 import compute_total_loss
torch.set_num_threads(1)

W_RES, SEED, EP, LB = float(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4])
NOISE = float(os.environ.get("NOISE", "0.05")); NC = int(os.environ.get("NC", "400")); TAG = os.environ.get("TAG", "nc400")
K, T_END, W_CERT, DELTA = 6, 20.0, 100.0, 0.1
torch.manual_seed(SEED); np.random.seed(SEED); rng = np.random.default_rng(SEED)
At = torch.tensor(A, dtype=torch.float32); Bt = torch.tensor(B, dtype=torch.float32)
Ct = torch.tensor(C, dtype=torch.float32); Dwt = torch.tensor(D_w, dtype=torch.float32)

tc, yc, idc, uc, full, xh0s = [], [], [], [], [], []
for k in range(K):
    x0 = np.array([2.0, -1.0]) + rng.normal(0, 1.2, 2)          # true initial state (only used to simulate the data)
    xh0 = x0 + rng.normal(0, 0.6, 2)                             # initial guess = trajectory label of NN1
    xh0s.append(xh0)
    t_np, x_np, y_np, u_np = simulate_true(x0=x0, t_end=T_END); full.append((t_np, x_np))
    t_c = np.sort(rng.uniform(0, T_END, NC)); tc.append(t_c.reshape(-1, 1))
    yc.append((np.interp(t_c, t_np, y_np[0]) + NOISE * rng.standard_normal(NC)).reshape(-1, 1))
    uc.append(np.stack([u_input(ti) for ti in t_c], 0)); idc.append(np.tile(xh0, (NC, 1)))
T = lambda a, **k: torch.tensor(np.vstack(a), dtype=torch.float32, **k)
t_col = T(tc, requires_grad=True); y_col = T(yc); x0c = T(idc); u_col = T(uc)

net = PINNObserver(n, p, P0, R0, t_end=T_END, hidden_x=32, layers_x=3)
def losses():
    return compute_total_loss(net, t_col, x0c, y_col, u_col, At, Bt, Ct, Dwt, SIGMA, GAMMA,
                              w_cert=W_CERT, w_res=W_RES, use_res=True, delta=DELTA)
o1 = torch.optim.Adam([q for q in net.parameters() if q is not net.chol_raw], lr=1e-3)
o2 = torch.optim.Adam([net.chol_raw], lr=5e-3)
t0 = time.time()
for e in range(EP):
    o1.zero_grad(); o2.zero_grad(); tot, _ = losses(); tot.backward(); o1.step(); o2.step()
o3 = torch.optim.LBFGS(list(net.parameters()), lr=1.0, max_iter=LB, history_size=50, line_search_fn="strong_wolfe")
def cl():
    o3.zero_grad(); tt, _ = losses(); tt.backward(); return tt
o3.step(cl)
tot, parts = losses()
torch.save(net.state_dict(), f"net_{TAG}_{SEED}.pt")

with torch.no_grad():
    P_f = net.P().numpy(); r_f = y_col - net.x_hat(t_col, x0c) @ Ct.T; R_f = net.R(t_col, r_f).numpy()
worst = max(np.linalg.eigvalsh(lmi_matrix(P_f, R_f[i], GAMMA, SIGMA))[-1] for i in range(len(R_f)))
rm = []
for k in range(K):
    t_np, x_np = full[k]
    with torch.no_grad():
        xh = net.x_hat(torch.tensor(t_np.reshape(-1, 1), dtype=torch.float32),
                       torch.tensor(np.tile(xh0s[k], (len(t_np), 1)), dtype=torch.float32)).numpy()
    rm.append(np.sqrt(((x_np.T - xh) ** 2).mean(0)))
rm = np.array(rm)
res = dict(tag=f"{TAG}_wres{W_RES:g}", seed=SEED, noise=NOISE, NC=NC, EP=EP, lbfgs=LB,
           eps_res=float(np.sqrt(parts["res"])), rmse1=float(rm[:, 0].mean()), rmse2=float(rm[:, 1].mean()),
           worst_rmse2=float(rm[:, 1].max()), worst_lmax_M=float(worst), lam_min_P=float(np.linalg.eigvalsh(P_f)[0]),
           gamma_l2=gamma_l2(P_f, GAMMA, SIGMA), sec=round(time.time() - t0))
print(json.dumps(res), flush=True)
open("results_multi.jsonl", "a").write(json.dumps(res) + "\n")
