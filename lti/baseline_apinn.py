"""
baseline_apinn.py   --  literature baseline: APINN-Obs (Farkane et al., Eng. Appl. Artif. Intell. 162 (2025) 112655)
=====================================================================================================
Re-implementation of the baseline on OUR plant (spring-mass-damper, noise 0.05) and OUR data, so that it is
compared with the proposed observer under identical conditions.

What is taken from the paper (Sec. 3.3, Sec. 5.1):
  * ONE multilayer perceptron maps [t, x_hat0] -> [x_hat(t), K(t, x_hat0)]   (eq. 17), tanh, LayerNorm after
    each hidden layer, residual connections, 5 hidden layers x 50 neurons, time scaled to [0, 1].
  * loss = MSE_0 + MSE_g + MSE_y with equal weights (eq. 7-10):
        MSE_0 : ||x_hat(0) - x_hat0||^2           (initial estimate)
        MSE_g : || d x_hat/dt - A x_hat - B u - K (y - C x_hat) ||^2   at collocation points (observer residual)
        MSE_y : || y - C x_hat ||^2               at measurement samples
  * the true state is never used. No Lyapunov matrix, no LMI, no certificate.

Deviations (stated in the paper text): our data (K=6 noisy trajectories, 400 collocation points each, same
generator and seeds as multi_exp.py), Adam 6000 steps + L-BFGS 500 (same budget as the proposed method; the
original uses Adam only), no state standardisation (states are O(1)).

Run:  python baseline_apinn.py <seed>      -> net_apinn_<seed>.pt, results/baseline_apinn_<seed>.txt
"""
import sys, time, json, numpy as np, torch, torch.nn as nn
from System4 import A, B, C, n, p, simulate_true, u_input
torch.set_num_threads(1)

SEED = int(sys.argv[1]) if len(sys.argv) > 1 else 0
K = 6; T_END = 20.0; NOISE = 0.05; NC = 400
ADAM = 6000; LBFGS = 500

torch.manual_seed(SEED); np.random.seed(SEED); rng = np.random.default_rng(SEED)
At = torch.tensor(A, dtype=torch.float32); Bt = torch.tensor(B, dtype=torch.float32); Ct = torch.tensor(C, dtype=torch.float32)

# ---- data: identical generator to multi_exp.py / Train_4_N_MultiNoisy.py -------------------------------------
tc, yc, idc, uc, td, yd, idd, full, xh0s = [], [], [], [], [], [], [], [], []
for k in range(K):
    x0 = np.array([2.0, -1.0]) + rng.normal(0, 1.2, 2); xh0 = x0 + rng.normal(0, 0.6, 2); xh0s.append(xh0)
    t_np, x_np, y_np, u_np = simulate_true(x0=x0, t_end=T_END); full.append((t_np, x_np))
    t_c = np.sort(np.concatenate([rng.uniform(0, 3.0, 0), rng.uniform(0, T_END, NC)]))
    tc.append(t_c.reshape(-1, 1))
    yc.append((np.interp(t_c, t_np, y_np[0]) + NOISE * rng.standard_normal(NC)).reshape(-1, 1))
    uc.append(np.stack([u_input(ti) for ti in t_c], 0)); idc.append(np.tile(xh0, (NC, 1)))
    ix = np.linspace(0, len(t_np) - 1, 200).astype(int)
    td.append(t_np[ix].reshape(-1, 1)); yd.append((y_np[0][ix] + NOISE * rng.standard_normal(len(ix))).reshape(-1, 1))
    idd.append(np.tile(xh0, (200, 1)))
T = lambda a, **kw: torch.tensor(np.vstack(a), dtype=torch.float32, **kw)
t_col = T(tc, requires_grad=True); y_col = T(yc); x0c = T(idc); u_col = T(uc)
t_dat = T(td); y_dat = T(yd); x0d = T(idd)
x0_init = torch.tensor(np.array(xh0s), dtype=torch.float32)


from apinn_model import APINN
net = APINN()
def parts():
    xh, Kg = net(t_col, x0c)
    dx = torch.stack([torch.autograd.grad(xh[:, i].sum(), t_col, create_graph=True)[0].squeeze(-1) for i in range(n)], 1)
    r = y_col - xh @ Ct.T
    g = dx - xh @ At.T - u_col @ Bt.T - (Kg @ r.unsqueeze(-1)).squeeze(-1)
    mse_g = (g ** 2).sum(1).mean()
    xi, _ = net(torch.zeros(K, 1), x0_init); mse0 = ((xi - x0_init) ** 2).sum(1).mean()
    xd, _ = net(t_dat, x0d); mse_y = ((y_dat - xd @ Ct.T) ** 2).mean()
    return mse0 + mse_g + mse_y, mse0, mse_g, mse_y

opt = torch.optim.Adam(net.parameters(), lr=1e-3); t0 = time.time()
for e in range(ADAM):
    opt.zero_grad(); tot, a, b, c = parts(); tot.backward(); opt.step()
    if (e + 1) % 1000 == 0: print(f"[{e+1:5d}/{ADAM}] tot={tot.item():.4f} mse0={a.item():.4f} mse_g={b.item():.4f} mse_y={c.item():.4f}", flush=True)
o3 = torch.optim.LBFGS(list(net.parameters()), lr=1.0, max_iter=LBFGS, history_size=50, line_search_fn="strong_wolfe")
def cl(): o3.zero_grad(); tt = parts()[0]; tt.backward(); return tt
o3.step(cl)
tot, a, b, c = parts(); print(f"final: tot={tot.item():.4f} mse0={a.item():.4f} mse_g={b.item():.4f} mse_y={c.item():.4f}  time {time.time()-t0:.0f}s")

# ---- evaluation on the training records and extraction of the deployed gain ------------------------------------
net.eval(); r1, r2 = [], []
with torch.no_grad():
    for k in range(K):
        t_np, x_np = full[k]
        tt = torch.tensor(t_np, dtype=torch.float32).view(-1, 1); x0 = torch.tensor(np.tile(xh0s[k], (len(t_np), 1)), dtype=torch.float32)
        xh, _ = net(tt, x0); e = xh.numpy() - x_np.T
        r1.append(np.sqrt((e[:, 0] ** 2).mean())); r2.append(np.sqrt((e[:, 1] ** 2).mean()))
    tg = torch.linspace(0, T_END, 201).view(-1, 1)
    Kall = np.stack([net(tg, torch.tensor(np.tile(xh0s[k], (201, 1)), dtype=torch.float32))[1].squeeze(-1).numpy() for k in range(K)])   # (K, 201, n)
Kbar = Kall.mean((0, 1)); print(f"training-record RMSE of the network trajectory: x1 {np.mean(r1):.4f}  x2 {np.mean(r2):.4f}")
print(f"K(t,x0) mean over t and records = {Kbar.round(3)}   std over t = {Kall.std(1).mean(0).round(3)}   std over records = {Kall.mean(1).std(0).round(3)}")
torch.save({"state": net.state_dict(), "xh0s": np.array(xh0s), "Kbar": Kbar}, f"net_apinn_{SEED}.pt")
