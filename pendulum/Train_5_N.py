"""
Train_5_N.py   (Test 2, inverted pendulum, noisy measurements)
Same training as train5.py (SEED=0, gamma = 1.3 gamma*, w_res=1, 6000 Adam + 500 L-BFGS, tau fixed at tau*), with the
training history and a six-panel figure. The script checks at the end that it reproduces net5_gf1.3_0.pt.
"""
import os, time, numpy as np, torch
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from System5 import *
from Network5 import PendulumObserver
from Loss5 import compute_total_loss
from simlib5 import sim_obs
torch.set_num_threads(1)
SEED = 0; EP = 6000; LB = 500; W_RES = 1.0; GF = 1.3; TAG = "Model5_Pendulum_V2"
GAMMA = GAMMA_STAR * GF
torch.manual_seed(SEED); np.random.seed(SEED); rng = np.random.default_rng(SEED)
T = lambda a, **k: torch.tensor(a, dtype=torch.float32, **k)
A0t, Bt, Ct, Dwt, Ht, Et = T(A0), T(B), T(C), T(D_w), T(H), T(E)
X0_TRUE = np.array([0.8, -0.5]); X0_HAT = np.array([0.0, 0.0])
t_np, x_np, y_clean, u_np = simulate_true(X0_TRUE, 20.0)
y_meas = y_clean[0] + NOISE_STD * rng.standard_normal(len(t_np))
NC = 500; t_c = np.sort(rng.uniform(0, 20, NC))
y_c = np.interp(t_c, t_np, y_meas).reshape(-1, 1); u_c = np.interp(t_c, t_np, u_np).reshape(-1, 1)
t_col = T(t_c.reshape(-1, 1), requires_grad=True); y_col = T(y_c); u_col = T(u_c); x0c = T(np.tile(X0_HAT, (NC, 1)))
net = PendulumObserver(n, p, P0, R0, t_end=20.0, tau0=TAU_STAR)
def losses():
    return compute_total_loss(net, t_col, x0c, y_col, u_col, A0t, Bt, Ct, Dwt, Ht, Et, ELL, g, SIGMA, GAMMA,
                              w_cert=100., w_res=W_RES, delta=0.1)
def gain_drift():
    with torch.no_grad():
        r = y_col - net.x_hat(t_col, x0c) @ Ct.T
        L = net.L(t_col, r).squeeze(-1).numpy()
    return float(np.linalg.norm(L - L0.ravel()[None], axis=1).mean())
slow = [net.chol_raw]
o1 = torch.optim.Adam([q for q in net.parameters() if all(q is not s for s in slow)], lr=1e-3)
o2 = torch.optim.Adam(slow, lr=5e-3)
hist = {k: [] for k in ("total", "res", "margin", "dL")}
t0 = time.time()
for e in range(EP):
    o1.zero_grad(); o2.zero_grad(); tot, pa = losses(); tot.backward(); o1.step(); o2.step()
    hist["total"].append(tot.item()); hist["res"].append(pa["res"]); hist["margin"].append(pa["margin"]); hist["dL"].append(gain_drift())
    if (e + 1) % 1000 == 0: print(f"[{e+1}] tot={tot.item():.3f} res={pa['res']:.4f} margin={pa['margin']:+.3f}", flush=True)
o3 = torch.optim.LBFGS([q for q in net.parameters() if q.requires_grad], lr=1.0, max_iter=LB, history_size=50, line_search_fn="strong_wolfe")
def cl(): o3.zero_grad(); tt, _ = losses(); tt.backward(); return tt
o3.step(cl)
tot, pa = losses()
with torch.no_grad():
    r_f = y_col - net.x_hat(t_col, x0c) @ Ct.T
    Lc = net.L(t_col, r_f).squeeze(-1).numpy()
    xh = net.x_hat(T(t_np.reshape(-1, 1)), T(np.tile(X0_HAT, (len(t_np), 1)))).numpy()
Lbar = Lc.mean(0)
print(f"time {time.time()-t0:.0f}s  margin {pa['margin']:+.4f}  L mean {Lbar.round(2)}  tau {float(net.tau()):.3f}  gamma_L2 {gamma_l2(net.P().detach().numpy(), GAMMA):.3f}")
torch.save(net.state_dict(), f"observer_{TAG}.pt")
if os.path.exists("net5_gf1.3_0.pt"):   # same configuration as train5.py: must reproduce the saved network
    ref = torch.load("net5_gf1.3_0.pt"); d = max(float((ref[k] - net.state_dict()[k]).abs().max()) for k in ref)
    print(f"max |weight difference| to net5_gf1.3_0.pt (the network used in the tables): {d:.2e}")
ut = list(u_np)
dep = sim_obs(Lbar, np.array([y_meas[0], 0.0]), t_np, y_meas, ut)      # deployed observer, x_hat0 = [y(0), 0]
print(f"RMSE x2: NN1 {np.sqrt(((x_np[1]-xh[:,1])**2).mean()):.4f}   deployed observer {np.sqrt(((x_np[1]-dep[:,1])**2).mean()):.4f}")

ep = np.arange(1, EP + 1)
fig, ax = plt.subplots(2, 3, figsize=(15, 7))
ax[0, 0].semilogy(ep, hist["total"], lw=1.2); ax[0, 0].set_title("total loss"); ax[0, 0].set_xlabel("epoch")
ax[0, 1].semilogy(ep, np.array(hist["res"]) + 1e-12, lw=1.2); ax[0, 1].set_title(r"residual term $\mathcal{L}_{\rm res}$"); ax[0, 1].set_xlabel("epoch")
ax[0, 2].plot(ep, hist["margin"], lw=1.2, label="Adam")
xe = EP + 300
ax[0, 2].plot([xe], [pa["margin"]], "o", color="tab:blue", ms=7, label=f"after L-BFGS ({pa['margin']:+.3f})")
ax[0, 2].axvline(EP, color="gray", ls=":", lw=0.8)
ax[0, 2].axhline(0, color="r", ls="--", lw=0.8); ax[0, 2].set_ylim(-0.5, 3); ax[0, 2].set_xlim(-300, EP + 700); ax[0, 2].set_title(r"certificate margin $\max_i\lambda_{\max}(M)$ ($<0$: certified)"); ax[0, 2].legend(fontsize=8); ax[0, 2].set_xlabel("epoch (dotted line: start of L-BFGS)")
ax[1, 0].plot(ep, hist["dL"], lw=1.2); ax[1, 0].set_title(r"$\|L_\theta(t,r)-L_0\|$  (reference only)"); ax[1, 0].set_xlabel("epoch")
ax[1, 1].plot(t_np[::5], y_meas[::5], ".", ms=2, alpha=0.3, color="gray", label="y noisy")
ax[1, 1].plot(t_np, x_np[0], lw=1.8, label="x1 true"); ax[1, 1].plot(t_np, xh[:, 0], "--", lw=1.4, label="x1 NN1")
ax[1, 1].set_title("angle (MEASURED, noisy)"); ax[1, 1].legend(); ax[1, 1].set_xlabel("t [s]")
ax[1, 2].plot(t_np, x_np[1], lw=1.8, label="x2 true"); ax[1, 2].plot(t_np, xh[:, 1], "--", lw=1.4, label="x2 NN1")
ax[1, 2].plot(t_np, dep[:, 1], lw=1.1, color="tab:green", label="deployed observer, x_hat0=[y0,0]")
ax[1, 2].set_title("angular velocity (HIDDEN)"); ax[1, 2].legend(fontsize=8); ax[1, 2].set_xlabel("t [s]")
for a in ax.ravel(): a.grid(alpha=0.3)
fig.tight_layout(); fig.savefig(f"training_{TAG}.pdf", bbox_inches="tight"); fig.savefig(f"training_{TAG}.png", dpi=150, bbox_inches="tight"); plt.close(fig)
print(f"saved training_{TAG}.png")
