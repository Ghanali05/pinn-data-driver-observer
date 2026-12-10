"""
baseline_eval.py  --  proposed observer vs. APINN-Obs baseline (and classical gains) on the SAME unseen trajectories
=================================================================================================================
Protocol = heldout.py (20 unseen trajectories, rng 999, noise 0.05, x_hat0 = x0 + N(0, 0.6^2 I), RK4 0.01 s).
Every method is deployed the same way: a constant gain in  d x_hat/dt = A x_hat + B u + L (y - C x_hat).
  classical L0, L*        : pole placement and SDP gain
  proposed, constant Lbar : net_nc400_<seed>.pt   (certified by construction)
  APINN-Obs, constant Kbar: net_apinn_<seed>.pt   (no certificate in training)
For every gain a post-hoc certificate check is run:
  * eigenvalues of A - L C, decay rate  -max Re eig  (target sigma = 2)
  * exact H-infinity norm of  G_{w->e}(s) = -(sI - (A - LC))^{-1} L D_w
  * smallest gamma for which a matrix P >= I exists with  M(P, P L, sigma, gamma) <= 0  (merged LMI; an SDP in P for a
    FIXED gain; infeasible = no such certificate at sigma = 2), together with the scale-free gain gamma/sqrt(2 sigma lambda_min(P))
"""
import json, numpy as np, torch, cvxpy as cp
from System4 import (A, B, C, D_w, n, p, P0, L0, SIGMA, GAMMA, GAMMA_STAR, simulate_true, u_input, _L_sdp_opt)
from Network4 import PINNObserver
from apinn_model import APINN
torch.set_num_threads(1)
NOISE = 0.05; T_END = 20.0; DT = 0.01; NTR = 20; SEEDS = (0, 1, 2)
from cert_tools import min_gamma, PFLOOR
L0c = np.array(L0).reshape(2); Lsdp = np.array(_L_sdp_opt).reshape(2)

def run_obs(L, x0hat, tt, yn, ut):
    x = x0hat.copy(); out = np.zeros((len(tt), 2)); out[0] = x
    def f(x, y, u): return A @ x + (B @ u).ravel() + L * (y - (C @ x)[0])
    for i in range(len(tt) - 1):
        y = yn[i]; u = ut[i]; h = DT
        k1 = f(x, y, u); k2 = f(x + h / 2 * k1, y, u); k3 = f(x + h / 2 * k2, y, u); k4 = f(x + h * k3, y, u)
        x = x + h / 6 * (k1 + 2 * k2 + 2 * k3 + k4); out[i + 1] = x
    return out

def hinf(L):
    Acl = A - np.outer(L, C.ravel()); G = lambda w: -(np.linalg.solve(1j * w * np.eye(2) - Acl, L.reshape(2, 1)) * D_w.item())
    ws = np.logspace(-3, 3, 4000); return max(np.linalg.norm(G(w), 2) for w in ws)

def cert_row(name, L):
    ev = np.linalg.eigvals(A - np.outer(L, C.ravel())); dec = -ev.real.max(); g = min_gamma(L)
    return dict(name=name, L=L.round(3).tolist(), decay=float(dec), hinf=float(hinf(L)),
                gamma_min=None if g is None else g[0], gamma_l2=None if g is None else g[1])

gains = {"classical L0": [L0c] * 3, "classical L*": [Lsdp] * 3, "proposed": [], "APINN-Obs": []}
from System4 import R0
for s in SEEDS:
    net = PINNObserver(n, p, P0, R0, t_end=T_END, hidden_x=32, layers_x=3); net.load_state_dict(torch.load(f"net_nc400_{s}.pt")); net.eval()
    with torch.no_grad():
        tg = torch.linspace(0, T_END, 201).view(-1, 1); gains["proposed"].append(net.L(tg, torch.zeros_like(tg)).squeeze(-1).numpy().mean(0).astype(float))
    gains["APINN-Obs"].append(np.asarray(torch.load(f"net_apinn_{s}.pt", weights_only=False)["Kbar"], float).reshape(2))

TV = "APINN-Obs, K(t,x0) online"
apinn_nets = []
for s in SEEDS:
    d = torch.load(f"net_apinn_{s}.pt", weights_only=False); m_ = APINN(); m_.load_state_dict(d["state"]); m_.eval(); apinn_nets.append(m_)
def run_obs_tv(net, x0hat, tt, yn, ut):
    """time-varying gain K(t, x_hat0) from the network; K is tabulated at the RK4 stage times (grid 0.005 s)"""
    tg = torch.arange(0, 2 * (len(tt) - 1) + 1, dtype=torch.float32).view(-1, 1) * (DT / 2)
    with torch.no_grad(): Kg = net(tg, torch.tensor(np.tile(x0hat, (len(tg), 1)), dtype=torch.float32))[1].reshape(-1, 2).numpy()
    x = x0hat.copy(); out = np.zeros((len(tt), 2)); out[0] = x
    def f(x, y, u, Lk): return A @ x + (B @ u).ravel() + Lk * (y - (C @ x)[0])
    for i in range(len(tt) - 1):
        y = yn[i]; u = ut[i]; h = DT; K0, Kh, K1 = Kg[2 * i], Kg[2 * i + 1], Kg[2 * i + 2]
        k1 = f(x, y, u, K0); k2 = f(x + h / 2 * k1, y, u, Kh); k3 = f(x + h / 2 * k2, y, u, Kh); k4 = f(x + h * k3, y, u, K1)
        x = x + h / 6 * (k1 + 2 * k2 + 2 * k3 + k4); out[i + 1] = x
    return out
res = {m: [] for m in list(gains) + [TV]}
for si, s in enumerate(SEEDS):
    rng = np.random.default_rng(999); store = {m: [] for m in list(gains) + [TV]}
    for k in range(NTR):
        x0 = np.array([2.0, -1.0]) + rng.normal(0, 1.2, 2); xh0 = x0 + rng.normal(0, 0.6, 2)
        t_np, x_np, y_np, u_np = simulate_true(x0=x0, t_end=T_END); tt = t_np
        yn = y_np[0] + NOISE * rng.standard_normal(len(tt)); ut = [u_input(t) for t in tt]
        for m in list(gains) + [TV]:
            xh = run_obs_tv(apinn_nets[si], xh0, tt, yn, ut) if m == TV else run_obs(np.asarray(gains[m][si]).reshape(2), xh0, tt, yn, ut); e = x_np.T - xh; e2 = np.abs(e[:, 1])
            rm = np.sqrt((e ** 2).mean(0)); store[m].append([rm[0], rm[1], e2[tt <= 2].mean(), e2[(tt > 2) & (tt <= 8)].mean(), e2[tt > 8].mean()])
    for m in list(gains) + [TV]: res[m].append(np.mean(store[m], axis=0))

print(f"UNSEEN trajectories, noise {NOISE}, {NTR} trajectories, mean over {len(SEEDS)} networks")
print(f"{'method':30s}{'RMSE x1':>9s}{'RMSE x2':>9s}{'|e2| 0-2s':>11s}{'2-8s':>8s}{'>8s':>8s}   net-to-net std of RMSE x2")
for m, v in res.items():
    a = np.mean(v, axis=0); print(f"{m:30s}{a[0]:9.4f}{a[1]:9.4f}{a[2]:11.3f}{a[3]:8.3f}{a[4]:8.3f}   {np.std([x[1] for x in v]):.4f}")
print("\nPOST-HOC CERTIFICATE CHECK of the constant gains   (target decay rate sigma = 2, P >= %.0f I, gamma* = %.3f)" % (PFLOOR, GAMMA_STAR))
print(f"{'gain':22s}{'L':>20s}{'decay rate':>12s}{'H_inf':>8s}{'min gamma':>12s}{'gamma_L2':>10s}")
rows = []
for m in gains:
    for si, s in enumerate(SEEDS):
        if m.startswith("classical") and si > 0: continue
        r = cert_row(f"{m}" + ("" if m.startswith("classical") else f" (seed {s})"), np.asarray(gains[m][si]).reshape(2)); rows.append(r)
        gm = "infeasible" if r["gamma_min"] is None else f"{r['gamma_min']:.3f}"
        gl = "-" if r["gamma_l2"] is None else f"{r['gamma_l2']:.3f}"
        print(f"{r['name']:22s}{str(r['L']):>20s}{r['decay']:12.3f}{r['hinf']:8.3f}{gm:>12s}{gl:>10s}")
json.dump({"heldout": {m: [list(map(float, x)) for x in v] for m, v in res.items()}, "cert": rows}, open("baseline_eval_results.json", "w"))
