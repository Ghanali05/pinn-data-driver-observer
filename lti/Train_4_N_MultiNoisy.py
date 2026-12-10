"""
Train_4_N_MultiNoisy.py   (Test 1, K = 6 noisy trajectories, merged certificate)
Same data and training as multi_exp.py (W_RES=1, SEED=0, NC=400): the script checks at the end that it reproduces
net_nc400_0.pt, the network of Table 4.x. Adds the training history and the six-panel figure (vector PDF).
"""
import os, time, numpy as np, torch
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from System4 import A, B, C, D_w, n, p, P0, L0, R0, SIGMA, GAMMA, lmi_matrix, gamma_l2, simulate_true, u_input
from Network4 import PINNObserver
from Loss4 import compute_total_loss
torch.set_num_threads(1)

SEED = 0; K = 6; T_END = 20.0; NOISE = 0.05; NC = 400
W_CERT, W_RES, DELTA = 100., 1., 0.1; ADAM_EPOCHS = 6000; LBFGS_ITER = 500
TAG = "Model4_MultiNoisy_V2"
torch.manual_seed(SEED); np.random.seed(SEED); rng = np.random.default_rng(SEED)
At = torch.tensor(A, dtype=torch.float32); Bt = torch.tensor(B, dtype=torch.float32)
Ct = torch.tensor(C, dtype=torch.float32); Dwt = torch.tensor(D_w, dtype=torch.float32)

tc, yc, idc, uc, full, xh0s = [], [], [], [], [], []
for k in range(K):
    x0 = np.array([2.0, -1.0]) + rng.normal(0, 1.2, 2); xh0 = x0 + rng.normal(0, 0.6, 2); xh0s.append(xh0)
    t_np, x_np, y_np, u_np = simulate_true(x0=x0, t_end=T_END); full.append((t_np, x_np))
    t_c = np.sort(rng.uniform(0, T_END, NC)); tc.append(t_c.reshape(-1, 1))
    yc.append((np.interp(t_c, t_np, y_np[0]) + NOISE * rng.standard_normal(NC)).reshape(-1, 1))
    uc.append(np.stack([u_input(ti) for ti in t_c], 0)); idc.append(np.tile(xh0, (NC, 1)))
T = lambda a, **kw: torch.tensor(np.vstack(a), dtype=torch.float32, **kw)
t_col = T(tc, requires_grad=True); y_col = T(yc); x0c = T(idc); u_col = T(uc)

net = PINNObserver(n, p, P0, R0, t_end=T_END, hidden_x=32, layers_x=3)
def losses():
    return compute_total_loss(net, t_col, x0c, y_col, u_col, At, Bt, Ct, Dwt, SIGMA, GAMMA, w_cert=W_CERT, w_res=W_RES, use_res=True, delta=DELTA)
def gain_drift():
    with torch.no_grad():
        r = y_col - net.x_hat(t_col, x0c) @ Ct.T; L = net.L(t_col, r).squeeze(-1).numpy()
    return float(np.linalg.norm(L - L0.ravel()[None], axis=1).mean())
o1 = torch.optim.Adam([q for q in net.parameters() if q is not net.chol_raw], lr=1e-3)
o2 = torch.optim.Adam([net.chol_raw], lr=5e-3)
hist = {k: [] for k in ("total", "res", "margin", "dL")}
t0 = time.time()
for e in range(ADAM_EPOCHS):
    o1.zero_grad(); o2.zero_grad(); tot, pa = losses(); tot.backward(); o1.step(); o2.step()
    hist["total"].append(tot.item()); hist["res"].append(pa["res"]); hist["margin"].append(pa["margin"]); hist["dL"].append(gain_drift())
    if (e + 1) % 500 == 0: print(f"[{e+1:5d}/{ADAM_EPOCHS}] tot={tot.item():9.4f} res={pa['res']:8.4f} margin={pa['margin']:+.4f}", flush=True)
o3 = torch.optim.LBFGS(list(net.parameters()), lr=1.0, max_iter=LBFGS_ITER, history_size=50, line_search_fn="strong_wolfe")
def cl(): o3.zero_grad(); tt, _ = losses(); tt.backward(); return tt
o3.step(cl)
tot, parts = losses()
print(f"time {time.time()-t0:.0f}s")
with torch.no_grad():
    P_f = net.P().numpy(); r_f = y_col - net.x_hat(t_col, x0c) @ Ct.T; R_f = net.R(t_col, r_f).numpy(); L_f = net.L(t_col, r_f).squeeze(-1).numpy()
worst = max(np.linalg.eigvalsh(lmi_matrix(P_f, R_f[i], GAMMA, SIGMA))[-1] for i in range(len(R_f)))
est = []; rm = []
for k in range(K):
    t_np, x_np = full[k]
    with torch.no_grad():
        xh = net.x_hat(torch.tensor(t_np.reshape(-1, 1), dtype=torch.float32), torch.tensor(np.tile(xh0s[k], (len(t_np), 1)), dtype=torch.float32)).numpy()
    est.append(xh); rm.append(np.sqrt(((x_np.T - xh) ** 2).mean(0)))
rm = np.array(rm)
print(f"worst lambda_max(M) over the collocation points {worst:+.4f}   gamma_L2 = {gamma_l2(P_f, GAMMA, SIGMA):.4f}")
print(f"mean RMSE x1 {rm[:,0].mean():.4f}  x2 {rm[:,1].mean():.4f}   L mean {L_f.mean(0).round(2)}  L std {L_f.std(0).round(4)}")
torch.save(net.state_dict(), f"observer_{TAG}.pt")
if os.path.exists("net_nc400_0.pt"):
    ref = torch.load("net_nc400_0.pt"); d = max(float((ref[k] - net.state_dict()[k]).abs().max()) for k in ref)
    print(f"max |weight difference| to net_nc400_0.pt (the network used in the tables): {d:.2e}")

cols = plt.get_cmap("tab10").colors; ep = np.arange(1, ADAM_EPOCHS + 1)
fig, ax = plt.subplots(2, 3, figsize=(15, 7))
ax[0, 0].semilogy(ep, hist["total"], lw=1.2); ax[0, 0].set_title("total loss"); ax[0, 0].set_xlabel("epoch")
ax[0, 1].semilogy(ep, np.array(hist["res"]) + 1e-12, lw=1.2); ax[0, 1].set_title(r"residual term $\mathcal{L}_{\rm res}$"); ax[0, 1].set_xlabel("epoch")
ax[0, 2].plot(ep, hist["margin"], lw=1.2); ax[0, 2].axhline(0, color="r", ls="--", lw=0.8)
ax[0, 2].set_title(r"certificate margin $\max_i\lambda_{\max}(M)$ ($<0$: certified)"); ax[0, 2].set_xlabel("epoch")
ax[1, 0].plot(ep, hist["dL"], lw=1.2); ax[1, 0].set_title(r"$\|L_\theta(t,r)-L_0\|$  (reference only)"); ax[1, 0].set_xlabel("epoch")
for k in range(K):
    t_np, x_np = full[k]; c = cols[k]
    ax[1, 1].plot(tc[k], yc[k], ".", ms=1.5, alpha=0.25, color=c)
    ax[1, 1].plot(t_np, x_np[0], lw=1.4, color=c); ax[1, 1].plot(t_np, est[k][:, 0], "--", lw=1.2, color=c)
    ax[1, 2].plot(t_np, x_np[1], lw=1.4, color=c); ax[1, 2].plot(t_np, est[k][:, 1], "--", lw=1.2, color=c)
ax[1, 1].set_title("position (measured, noisy); solid: true, dashed: NN1"); ax[1, 1].set_xlabel("t [s]")
ax[1, 2].set_title("velocity (hidden); solid: true, dashed: NN1"); ax[1, 2].set_xlabel("t [s]")
for a in ax.ravel(): a.grid(alpha=0.3)
fig.tight_layout(); fig.savefig(f"training_{TAG}.pdf", bbox_inches="tight"); fig.savefig(f"training_{TAG}.png", dpi=150, bbox_inches="tight"); plt.close(fig)
print(f"saved training_{TAG}.pdf")
