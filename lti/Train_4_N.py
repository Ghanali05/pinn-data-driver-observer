"""
Train_4_N.py   (Test 1, one noisy training trajectory, merged certificate)
-----------------------------------------------------------------
NN1: x_hat(t) = N_x(t, x_hat_0).  NN2: R(t, r).  P = P_hat P_hat' + kappa_P I.
Loss  L = w_cert * L_cert + w_res * L_res   (System4.py / Loss4.py). The true state never enters the loss.
Measurement noise: y = C x + D_w w, w ~ N(0, NOISE_STD^2), drawn independently for the collocation points.
Writes training_<TAG>.pdf/.png, observer_<TAG>.pt and gain_dump.npz (data for the gain figure).
-----------------------------------------------------------------
"""

import time
import numpy as np
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from System4 import (A, B, C, D_w, n, p, P0, L0, R0, SIGMA, GAMMA, lmi_matrix, gamma_l2,
                     simulate_true, u_input)
from Network4 import PINNObserver
from Loss4 import compute_total_loss

SEED = 0
T_END = 20.0
X0_TRUE = np.array([2.0, -1.0])
X0_HAT = np.array([0.0, 0.0])
N_COL = 500
HIDDEN_X, LAYERS_X = 32, 3
HIDDEN_R, LAYERS_R = 32, 3
import os
W_CERT, W_RES = float(os.environ.get("W_CERT", "100")), float(os.environ.get("W_RES", "1"))   # env overrides: loss-term ablation
DELTA = 0.1
NOISE_STD = 0.05
LR, LR_CHOL = 1e-3, 5e-3
ADAM_EPOCHS, LBFGS_ITER, LOG_EVERY = 6000, 500, 500
TAG = os.environ.get("TAG", "Model4_Noisy_V2")

torch.manual_seed(SEED)
np.random.seed(SEED)

At = torch.tensor(A, dtype=torch.float32)
Bt = torch.tensor(B, dtype=torch.float32)
Ct = torch.tensor(C, dtype=torch.float32)
Dwt = torch.tensor(D_w, dtype=torch.float32)

t_np, x_np, y_np, u_np = simulate_true(x0=X0_TRUE, t_end=T_END)
y_clean = y_np.copy()
w_dat = np.random.normal(0.0, NOISE_STD, size=y_np.shape)       # measurement record (monitor / plots only)
y_np_noisy = y_np + (D_w @ w_dat)

t_col_np = np.sort(np.random.uniform(0.0, T_END, N_COL))
y_col_clean = np.interp(t_col_np, t_np, y_clean[0]).reshape(-1, 1)
w_col = np.random.normal(0.0, NOISE_STD, size=y_col_clean.shape)
y_col_np = y_col_clean + w_col * D_w[0, 0]
u_col_np = np.stack([u_input(ti) for ti in t_col_np], axis=0)

t_col = torch.tensor(t_col_np.reshape(-1, 1), dtype=torch.float32, requires_grad=True)
y_col = torch.tensor(y_col_np, dtype=torch.float32)
u_col = torch.tensor(u_col_np, dtype=torch.float32)
x0id_col = torch.tensor(np.tile(X0_HAT, (N_COL, 1)), dtype=torch.float32)
t_dat = torch.tensor(t_np.reshape(-1, 1), dtype=torch.float32)
x0id_dat = torch.tensor(np.tile(X0_HAT, (len(t_np), 1)), dtype=torch.float32)

net = PINNObserver(n, p, P0, R0, t_end=T_END, hidden_x=HIDDEN_X, layers_x=LAYERS_X,
                   hidden_R=HIDDEN_R, layers_R=LAYERS_R)

line = "=" * 62
print(line); print("TRAINING -- TEST 1, one noisy trajectory, merged certificate"); print(line)
print(f"collocation points {N_COL}   parameters {net.n_params():,}   sigma {SIGMA}   gamma_train {GAMMA:.4f}")


def losses():
    return compute_total_loss(net, t_col, x0id_col, y_col, u_col, At, Bt, Ct, Dwt, SIGMA, GAMMA,
                              w_cert=W_CERT, w_res=W_RES, use_res=True, delta=DELTA)


_, parts0 = losses()
hist = {"total": [], "cert": [], "res": [], "margin": [], "gamma_l2": []}
other = [q for q in net.parameters() if q is not net.chol_raw]
opt = torch.optim.Adam(other, lr=LR)
opt_chol = torch.optim.Adam([net.chol_raw], lr=LR_CHOL)
t0 = time.time()
for epoch in range(ADAM_EPOCHS):
    opt.zero_grad(); opt_chol.zero_grad()
    total, parts = losses()
    total.backward()
    opt.step(); opt_chol.step()
    hist["total"].append(total.item())
    for k in ("cert", "res", "margin"):
        hist[k].append(parts[k])
    with torch.no_grad():
        hist["gamma_l2"].append(gamma_l2(net.P().numpy(), GAMMA, SIGMA))
    if (epoch + 1) % LOG_EVERY == 0:
        print(f"  [{epoch+1:5d}/{ADAM_EPOCHS}] tot={total.item():10.5f} res={parts['res']:9.5f} "
              f"margin={parts['margin']:+7.4f}  gamma_L2={hist['gamma_l2'][-1]:.4f}", flush=True)
print(f"Adam time: {time.time() - t0:.1f}s")

opt2 = torch.optim.LBFGS([q for q in net.parameters() if q.requires_grad], lr=1.0, max_iter=LBFGS_ITER,
                         history_size=50, line_search_fn="strong_wolfe")
def closure():
    opt2.zero_grad(); tot, _ = losses(); tot.backward(); return tot
t0 = time.time(); opt2.step(closure); print(f"L-BFGS time: {time.time() - t0:.1f}s")

total_f, parts_f = losses()
with torch.no_grad():
    P_f = net.P().numpy()
    r_f = y_col - net.x_hat(t_col, x0id_col) @ Ct.T
    R_f = net.R(t_col, r_f).numpy()
    L_f = net.L(t_col, r_f).squeeze(-1).numpy()
print("\n" + line); print("RESULTS"); print(line)
print(f"{'':10s}{'before':>14s}{'after':>14s}")
for k in ("res", "cert", "margin"):
    print(f"  {k:8s}{parts0[k]:14.6f}{parts_f[k]:14.6f}")
print(f"P =\n{P_f}\neig(P) = {np.linalg.eigvalsh(P_f)}")
print(f"L mean = {L_f.mean(axis=0)}   L std = {L_f.std(axis=0)}")
worst = max(np.linalg.eigvalsh(lmi_matrix(P_f, R_f[i], GAMMA, SIGMA))[-1] for i in range(len(R_f)))
print(f"worst lambda_max(M) over the collocation points = {worst:+.6f}  {'CERTIFIED' if worst < 0 else 'NOT CERTIFIED'}")
print(f"certified gain gamma/sqrt(2 sigma lambda_min(P)) = {gamma_l2(P_f, GAMMA, SIGMA):.4f}   (SDP optimum: {__import__('System4').GAMMA_L2_SDP:.4f})")

with torch.no_grad():
    x_hat_np = net.x_hat(t_dat, x0id_dat).numpy().T
err = x_np - x_hat_np
rmse = np.sqrt((err ** 2).mean(axis=1))
print(f"RMSE x1 (measured) = {rmse[0]:.6f}   RMSE x2 (hidden) = {rmse[1]:.6f}   eps_res = {np.sqrt(parts_f['res']):.4f}")
print(f"x_hat(0) = {x_hat_np[:, 0]}   (x_hat_0 = {X0_HAT})")

torch.save({"model": net.state_dict(), "sigma": SIGMA, "gamma": GAMMA, "P": P_f, "hist": hist}, f"observer_{TAG}.pt")

# ---- dump for the gain figure (running ratio of the error to the certified bound)
t_g = torch.tensor(t_np.reshape(-1, 1), dtype=torch.float32, requires_grad=True)
xh = net.x_hat(t_g, x0id_dat)
dxh = torch.stack([torch.autograd.grad(xh[:, i].sum(), t_g, retain_graph=True)[0].squeeze(-1) for i in range(n)], dim=1)
r_g = t_dat.new_tensor(y_np_noisy.T) - xh @ Ct.T
with torch.no_grad():
    L_g = net.L(t_g, r_g).squeeze(-1)
    u_g = torch.tensor(np.stack([u_input(ti) for ti in t_np], axis=0), dtype=torch.float32)
    eps_g = dxh - xh @ At.T - u_g @ Bt.T - (L_g * r_g)
np.savez("gain_dump.npz" if TAG == "Model4_Noisy_V2" else f"gain_dump_{TAG}.npz", t=t_np, x=x_np, xhat=xh.detach().numpy().T, eps=eps_g.numpy().T, w=w_dat, Dw=D_w,
         P=P_f, gamma=GAMMA, sigma=SIGMA, L=L_g.numpy(), y=y_np_noisy, r=r_g.detach().numpy())

# ---- figure (vector PDF + PNG)
ep = np.arange(1, ADAM_EPOCHS + 1)
fig, ax = plt.subplots(2, 3, figsize=(15, 7))
ax[0, 0].semilogy(ep, hist["total"], lw=1.2); ax[0, 0].set_title("total loss"); ax[0, 0].set_xlabel("epoch")
ax[0, 1].semilogy(ep, np.array(hist["res"]) + 1e-12, lw=1.2)
ax[0, 1].set_title(r"residual term $\mathcal{L}_{\rm res}$"); ax[0, 1].set_xlabel("epoch")
ax[0, 2].plot(ep, hist["margin"], lw=1.2); ax[0, 2].axhline(0, color="r", ls="--", lw=0.8)
ax[0, 2].set_title(r"certificate margin $\max_i\lambda_{\max}(M)$ ($<0$: certified)"); ax[0, 2].set_xlabel("epoch")
ax[1, 0].plot(ep, hist["gamma_l2"], lw=1.2)
ax[1, 0].set_title(r"certified gain $\gamma/\sqrt{2\sigma\lambda_{\min}(P)}$"); ax[1, 0].set_xlabel("epoch")
ax[1, 1].plot(t_np, y_np_noisy[0], ".", ms=1.5, alpha=0.3, color="gray", label="y (noisy)")
ax[1, 1].plot(t_np, x_np[0], lw=1.8, label=r"$x_1$ true"); ax[1, 1].plot(t_np, x_hat_np[0], "--", lw=1.5, label=r"$\hat{x}_1$")
ax[1, 1].set_title("position (measured)"); ax[1, 1].legend(); ax[1, 1].set_xlabel("t [s]")
ax[1, 2].plot(t_np, x_np[1], lw=1.8, label=r"$x_2$ true"); ax[1, 2].plot(t_np, x_hat_np[1], "--", lw=1.5, label=r"$\hat{x}_2$")
ax[1, 2].set_title("velocity (hidden)"); ax[1, 2].legend(); ax[1, 2].set_xlabel("t [s]")
for a in ax.ravel():
    a.grid(alpha=0.3)
fig.tight_layout(); fig.savefig(f"training_{TAG}.pdf", bbox_inches="tight"); fig.savefig(f"training_{TAG}.png", dpi=150, bbox_inches="tight")
print("saved", f"training_{TAG}.pdf")
