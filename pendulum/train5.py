"""train5.py   (Test 2, pendulum; one run).  Usage: python train5.py SEED EPOCHS LBFGS_ITER W_RES TAG   env: GF (gamma = GF*gamma*)"""
import sys, os, json, time, numpy as np, torch
from System5 import *
from Network5 import PendulumObserver
from Loss5 import compute_total_loss
torch.set_num_threads(1)
SEED = int(sys.argv[1]); EP = int(sys.argv[2]); LB = int(sys.argv[3]); W_RES = float(sys.argv[4]); TAG = sys.argv[5]
GF = float(os.environ.get("GF", str(1.0 + GAMMA_SLACK))); GAMMA = GAMMA_STAR * GF
torch.manual_seed(SEED); np.random.seed(SEED); rng = np.random.default_rng(SEED)
T = lambda a, **k: torch.tensor(a, dtype=torch.float32, **k)
A0t, Bt, Ct, Dwt, Ht, Et = T(A0), T(B), T(C), T(D_w), T(H), T(E)
X0_TRUE = np.array([0.8, -0.5]); X0_HAT = np.array([0.0, 0.0])
t_np, x_np, y_clean, u_np = simulate_true(X0_TRUE, 20.0)
y_meas = y_clean[0] + NOISE_STD * rng.standard_normal(len(t_np))           # the single measurement record
NC = 500; t_c = np.sort(rng.uniform(0, 20, NC))
y_c = np.interp(t_c, t_np, y_meas).reshape(-1, 1); u_c = np.interp(t_c, t_np, u_np).reshape(-1, 1)
t_col = T(t_c.reshape(-1, 1), requires_grad=True); y_col = T(y_c); u_col = T(u_c); x0c = T(np.tile(X0_HAT, (NC, 1)))
net = PendulumObserver(n, p, P0, R0, t_end=20.0, tau0=TAU_STAR)
def losses():
    return compute_total_loss(net, t_col, x0c, y_col, u_col, A0t, Bt, Ct, Dwt, Ht, Et, ELL, g, SIGMA, GAMMA, w_cert=100., w_res=W_RES, delta=0.1)
slow = [net.chol_raw] + ([] if net.fixed else [net.z_tau])
o1 = torch.optim.Adam([q for q in net.parameters() if all(q is not s for s in slow)], lr=float(os.environ.get("LRW", "1e-3"))); LRS = float(os.environ.get("LRS", "5e-3"))
o2 = torch.optim.Adam(slow, lr=LRS)
t0 = time.time()
for e in range(EP):
    o1.zero_grad(); o2.zero_grad(); tot, pa = losses(); tot.backward(); o1.step(); o2.step()
    if (e + 1) % 1000 == 0: print(f"  [{e+1}] tot={tot.item():.3f} res={pa['res']:.4f} margin={pa['margin']:+.3f}", flush=True)
o3 = torch.optim.LBFGS([q for q in net.parameters() if q.requires_grad], lr=1.0, max_iter=LB, history_size=50, line_search_fn="strong_wolfe")
def cl(): o3.zero_grad(); tt, _ = losses(); tt.backward(); return tt
o3.step(cl)
tot, pa = losses()
torch.save(net.state_dict(), f"net5_{TAG}_{SEED}.pt")
with torch.no_grad():
    P_f = net.P().numpy(); tau = float(net.tau())
    r_f = y_col - net.x_hat(t_col, x0c) @ Ct.T; R_f = net.R(t_col, r_f).numpy(); Lc = net.L(t_col, r_f).squeeze(-1).numpy()
    xh = net.x_hat(T(t_np.reshape(-1, 1)), T(np.tile(X0_HAT, (len(t_np), 1)))).numpy()
worst = max(np.linalg.eigvalsh(lmi_matrix(P_f, R_f[i], GAMMA, tau))[-1] for i in range(NC))
err = x_np.T - xh; rm = np.sqrt((err ** 2).mean(0))
res = dict(tag=TAG, GF=GF, gamma_used=GAMMA, seed=SEED, w_res=W_RES, EP=EP, eps_res=float(np.sqrt(pa["res"])), rmse=rm.round(4).tolist(),
           late_abs_e2=float(np.abs(err[t_np > 8, 1]).mean()), worst_lmax_M=float(worst), tau=tau, lam_min_P=float(np.linalg.eigvalsh(P_f)[0]),
           gamma_l2=gamma_l2(P_f, GAMMA), L_mean=Lc.mean(0).round(2).tolist(), L_std=Lc.std(0).round(3).tolist(), sec=round(time.time() - t0))
print(json.dumps(res), flush=True); open("results_pend.jsonl", "a").write(json.dumps(res) + "\n")
