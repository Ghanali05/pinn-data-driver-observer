"""
Train.py   (Model 4 -- split certificate + no L_ic, MULTI-TRAJECTORY)
─────────────────────────────────────────────────────────────────
Model 4's split-certificate / no-L_ic fixes, applied to the
K-trajectory conditional case (Train_03_multi.py's structure,
updated for the new Loss4/System4 API).

References for the conditional-PINN mechanism (unchanged from
Train_03_multi.py):
  - Nakamura, Shiratori, Nagano, Shimano, "Physics-Informed Neural
    Network with Variable Initial Conditions," MCM'21, Paper HTFF 113,
    Sec. 2.1 / Fig. 1 (the identifier-as-input architecture used here,
    their "LIN" identity-mapping variant).
  - Yang, Malpica-Morales, Papadakis Wood, Kalliadasis, "MPINeuralODE,"
    ICML 2026 (the multiple-initial-condition training principle).

For K=1 with TRAJ_SPREAD=0 / XHAT0_SPREAD=0, this reduces to the
single-trajectory case.
─────────────────────────────────────────────────────────────────
"""

import time
import numpy as np
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from System4 import (A, B, C, D_w, n, p, P0, L0, R0, SIGMA, GAMMA,
                     lmi_matrix_robust, lmi_matrix_decay, simulate_true, u_input)
from Network4 import PINNObserver
from Loss4 import compute_total_loss


# ══════════════════════════════════════════════
# 1. CONFIGURATION
# ══════════════════════════════════════════════

SEED     = 0
T_END    = 20.0

K = 6
X0_NOMINAL   = np.array([2.0, -1.0])
X0_SPREAD    = 1.2
XHAT0_SPREAD = 0.6

N_COL_PER_TRAJ = 150

HIDDEN_X, LAYERS_X = 32, 3
HIDDEN_R, LAYERS_R = 32, 3

W_ROBUST, W_DECAY, W_RES, W_DATA = 100.0, 100.0, 1.0, 1.0
DELTA    = 0.1

LR       = 1e-3
LR_CHOL  = 5e-3
ADAM_EPOCHS = 6000
LBFGS_ITER  = 500
LOG_EVERY   = 500

TAG = "Model4_MultiTraj_V1"


# ══════════════════════════════════════════════
# 2. DATA -- K trajectories, pooled
# ══════════════════════════════════════════════

torch.manual_seed(SEED)
np.random.seed(SEED)
rng = np.random.default_rng(SEED)

At = torch.tensor(A, dtype=torch.float32)
Bt = torch.tensor(B, dtype=torch.float32)
Ct = torch.tensor(C, dtype=torch.float32)
Dwt = torch.tensor(D_w, dtype=torch.float32)

x0_trues, x0_hats = [], []
pool_t_col, pool_y_col, pool_id_col, pool_u_col = [], [], [], []
pool_t_dat, pool_y_dat, pool_id_dat = [], [], []
x_true_full = []

for k in range(K):
    x0_true = X0_NOMINAL + rng.normal(0, X0_SPREAD, 2)
    x0_hat  = x0_true + rng.normal(0, XHAT0_SPREAD, 2)
    x0_trues.append(x0_true); x0_hats.append(x0_hat)

    t_np, x_np, y_np, u_np = simulate_true(x0=x0_true, t_end=T_END)
    x_true_full.append((t_np, x_np, y_np))

    t_col_np = np.sort(rng.uniform(0.0, T_END, N_COL_PER_TRAJ))
    y_col_np = np.interp(t_col_np, t_np, y_np[0]).reshape(-1, 1)
    u_col_np = np.stack([u_input(ti) for ti in t_col_np], axis=0)
    id_col_np = np.tile(x0_hat, (N_COL_PER_TRAJ, 1))

    pool_t_col.append(t_col_np.reshape(-1, 1)); pool_y_col.append(y_col_np)
    pool_id_col.append(id_col_np); pool_u_col.append(u_col_np)

    idx = np.linspace(0, len(t_np) - 1, 200).astype(int)
    pool_t_dat.append(t_np[idx].reshape(-1, 1))
    pool_y_dat.append(y_np[0][idx].reshape(-1, 1))
    pool_id_dat.append(np.tile(x0_hat, (200, 1)))

t_col = torch.tensor(np.vstack(pool_t_col), dtype=torch.float32, requires_grad=True)
y_col = torch.tensor(np.vstack(pool_y_col), dtype=torch.float32)
x0id_col = torch.tensor(np.vstack(pool_id_col), dtype=torch.float32)
u_col = torch.tensor(np.vstack(pool_u_col), dtype=torch.float32)

t_dat = torch.tensor(np.vstack(pool_t_dat), dtype=torch.float32)
y_dat = torch.tensor(np.vstack(pool_y_dat), dtype=torch.float32)
x0id_dat = torch.tensor(np.vstack(pool_id_dat), dtype=torch.float32)

net = PINNObserver(n, p, P0, R0, t_end=T_END,
                   hidden_x=HIDDEN_X, layers_x=LAYERS_X,
                   hidden_R=HIDDEN_R, layers_R=LAYERS_R)

line = "=" * 62
print(line)
print(f"TRAINING -- MODEL 4, MULTI-TRAJECTORY (K={K})")
print(line)
print(f"collocation points : {len(t_col)} ({N_COL_PER_TRAJ} x {K})")
print(f"parameters         : {net.n_params():,}")
print(f"gamma (computed)   : {GAMMA:.4f}")
for k in range(K):
    print(f"  traj {k}: x0_true={x0_trues[k].round(2)}  x_hat0={x0_hats[k].round(2)}")


def losses():
    return compute_total_loss(
        net, t_col, x0id_col, y_col, u_col, t_dat, x0id_dat, y_dat,
        At, Bt, Ct, Dwt, SIGMA, GAMMA,
        w_robust=W_ROBUST, w_decay=W_DECAY, w_res=W_RES, w_data=W_DATA,
        use_res=True, delta=DELTA)


_, parts0 = losses()
print("\nbefore training:")
for kk, vv in parts0.items():
    print(f"  {kk:14s} = {vv: .6f}")


# ══════════════════════════════════════════════
# 3. STAGE 1 -- ADAM (two optimizers, no scheduler)
# ══════════════════════════════════════════════

other_params = [q for q in net.parameters() if q is not net.chol_raw]
opt = torch.optim.Adam(other_params, lr=LR)
opt_chol = torch.optim.Adam([net.chol_raw], lr=LR_CHOL)

hist = {"total": [], "robust": [], "decay": [], "res": [], "data": [],
        "margin_robust": [], "margin_decay": []}

t0 = time.time()
for epoch in range(ADAM_EPOCHS):
    opt.zero_grad(); opt_chol.zero_grad()
    total, parts = losses()
    total.backward()
    opt.step(); opt_chol.step()

    hist["total"].append(total.item())
    for kk in ("robust", "decay", "res", "data", "margin_robust", "margin_decay"):
        hist[kk].append(parts[kk])

    if (epoch + 1) % LOG_EVERY == 0:
        print(f"  [{epoch+1:5d}/{ADAM_EPOCHS}] tot={total.item():10.5f}  "
              f"res={parts['res']:9.5f}  data={parts['data']:8.5f}  "
              f"margin_r={parts['margin_robust']:+7.4f}  margin_d={parts['margin_decay']:+7.4f}")

print(f"\nAdam time: {time.time() - t0:.1f}s")


# ══════════════════════════════════════════════
# 4. STAGE 2 -- L-BFGS
# ══════════════════════════════════════════════

opt2 = torch.optim.LBFGS([q for q in net.parameters() if q.requires_grad],
                          lr=1.0, max_iter=LBFGS_ITER, history_size=50,
                          line_search_fn="strong_wolfe")
def closure():
    opt2.zero_grad(); tot, _ = losses(); tot.backward(); return tot
t0 = time.time()
opt2.step(closure)
print(f"L-BFGS time: {time.time() - t0:.1f}s")


# ══════════════════════════════════════════════
# 5. RESULTS + adaptivity diagnostic
# ══════════════════════════════════════════════

total_f, parts_f = losses()
with torch.no_grad():
    P_f = net.P().numpy()
    r_f = y_col - net.x_hat(t_col, x0id_col) @ Ct.T
    R_f = net.R(t_col, r_f).numpy()
    L_f = net.L(t_col, r_f).squeeze(-1).numpy()

print("\n" + line)
print("RESULTS")
print(line)
for kk in ("total", "res", "data", "robust", "decay", "margin_robust", "margin_decay"):
    b = parts0[kk] if kk in parts0 else hist["total"][0]
    a = parts_f[kk] if kk in parts_f else total_f.item()
    print(f"  {kk:14s}{b:14.6f}{a:14.6f}")

worst_r = max(np.linalg.eigvalsh(lmi_matrix_robust(P_f, R_f[i], GAMMA))[-1] for i in range(len(R_f)))
worst_d = max(np.linalg.eigvalsh(lmi_matrix_decay(P_f, R_f[i]))[-1] for i in range(len(R_f)))
print(f"\nworst lam_max robust = {worst_r:+.6f}  {'CERTIFIED' if worst_r<0 else 'NOT CERTIFIED'}")
print(f"worst lam_max decay  = {worst_d:+.6f}  {'CERTIFIED' if worst_d<0 else 'NOT CERTIFIED'}")

r_np = r_f.numpy().ravel()
corr1 = np.corrcoef(r_np, L_f[:, 0])[0, 1]
corr2 = np.corrcoef(r_np, L_f[:, 1])[0, 1]
print(f"\n[diagnostic] L_1 std={L_f[:,0].std():.5f}  corr(L1,r)={corr1:+.3f}")
print(f"[diagnostic] L_2 std={L_f[:,1].std():.5f}  corr(L2,r)={corr2:+.3f}")
print("\nper-trajectory:")
for k in range(K):
    sl = slice(k*N_COL_PER_TRAJ, (k+1)*N_COL_PER_TRAJ)
    print(f"  traj {k}  x_hat0={x0_hats[k].round(2)}  L1={L_f[sl,0].mean():.4f}  "
          f"L2={L_f[sl,1].mean():.4f}  r std={r_np[sl].std():.4f}")

torch.save({"model": net.state_dict(), "sigma": SIGMA, "gamma": GAMMA,
            "P": P_f, "hist": hist, "x0_trues": x0_trues, "x0_hats": x0_hats},
           f"observer_{TAG}.pt")
print(f"\nsaved observer_{TAG}.pt")


# ══════════════════════════════════════════════
# 6. PLOTS
# ══════════════════════════════════════════════

ep = np.arange(1, ADAM_EPOCHS + 1)

fig, ax = plt.subplots(2, 3, figsize=(15, 7))
fig.suptitle(f"PINN observer -- {TAG} (K={K} trajectories, split certificate)", fontsize=13)
ax[0,0].semilogy(ep, hist["total"], lw=1.2); ax[0,0].set_title("total loss")
ax[0,1].semilogy(ep, np.array(hist["res"])+1e-12, lw=1.2, label="res")
ax[0,1].semilogy(ep, np.array(hist["data"])+1e-12, lw=1.2, label="data")
ax[0,1].set_title("residual / data"); ax[0,1].legend()
ax[0,2].plot(ep, hist["margin_robust"], lw=1.2, label="robust")
ax[0,2].plot(ep, hist["margin_decay"], lw=1.2, label="decay")
ax[0,2].axhline(0, color="r", ls="--", lw=0.8)
ax[0,2].set_title("certificate margins (<0 = certified)"); ax[0,2].legend()
ax[1,0].axis("off")
ax[1,0].text(0.0,0.8,f"K = {K} trajectories", fontsize=10)
ax[1,0].text(0.0,0.6,f"gamma = {GAMMA:.4f}", fontsize=10)
ax[1,0].text(0.0,0.4,f"worst eig robust = {worst_r:+.4f}", fontsize=10)
ax[1,0].text(0.0,0.2,f"worst eig decay  = {worst_d:+.4f}", fontsize=10)
traj_idx = np.repeat(np.arange(K), N_COL_PER_TRAJ)
sc=ax[1,1].scatter(r_np, L_f[:,0], c=traj_idx, cmap="tab10", s=8, alpha=0.6)
ax[1,1].set_xlabel("r"); ax[1,1].set_ylabel("L_1"); ax[1,1].set_title(f"L_1 vs r (corr={corr1:+.3f})")
ax[1,2].scatter(r_np, L_f[:,1], c=traj_idx, cmap="tab10", s=8, alpha=0.6)
ax[1,2].set_xlabel("r"); ax[1,2].set_ylabel("L_2"); ax[1,2].set_title(f"L_2 vs r (corr={corr2:+.3f})")
for a in ax.ravel()[:-1]: a.grid(alpha=0.3); a.set_xlabel(a.get_xlabel() or "epoch")
fig.tight_layout()
fig.savefig(f"training_{TAG}.png", dpi=150, bbox_inches="tight")
plt.close(fig)
print(f"saved training_{TAG}.png")

fig3, ax3 = plt.subplots(2, K, figsize=(3.0*K, 6.0))
for k in range(K):
    t_np, x_np, y_np = x_true_full[k]
    t_dat_k = torch.tensor(t_np.reshape(-1,1), dtype=torch.float32)
    id_k = torch.tensor(np.tile(x0_hats[k], (len(t_np),1)), dtype=torch.float32)
    with torch.no_grad():
        xh_k = net.x_hat(t_dat_k, id_k).numpy()
    ax3[0,k].plot(t_np, x_np[0], lw=1.5, label="x1 true")
    ax3[0,k].plot(t_np, xh_k[:,0], "--", lw=1.3, label="x1 est")
    ax3[0,k].set_title(f"traj {k}: position")
    if k==0: ax3[0,k].legend(fontsize=8)
    ax3[1,k].plot(t_np, x_np[1], lw=1.5, label="x2 true")
    ax3[1,k].plot(t_np, xh_k[:,1], "--", lw=1.3, label="x2 est")
    ax3[1,k].set_title(f"traj {k}: velocity")
    if k==0: ax3[1,k].legend(fontsize=8)
for a in ax3.ravel(): a.grid(alpha=0.3); a.set_xlabel("t")
fig3.tight_layout()
fig3.savefig(f"trajectories_{TAG}.png", dpi=130, bbox_inches="tight")
plt.close(fig3)
print(f"saved trajectories_{TAG}.png")