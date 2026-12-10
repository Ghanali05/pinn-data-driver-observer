"""lgain_eval.py -- NN2 outputs R (paper) versus NN2 outputs L directly (R = P L), against the classical gains.
Needs net_Rparam_<seed>.pt and net_Lparam_<seed>.pt from lgain_exp.py. Held-out protocol of heldout.py (20 unseen trajectories,
rng 999, noise 0.05). For every constant gain: margins at (P, P L-bar) with gamma*, decay rate, exact H_inf, smallest gamma
certifying both LMIs for the fixed gain (SDP in P). The classical SDP gain L* is the one obtained with R = P L in the SDP."""
import json, numpy as np, torch
from System4 import (A, B, C, n, p, P0, R0, L0, GAMMA, SIGMA, lmi_matrix_robust, lmi_matrix_decay, simulate_true, u_input, _L_sdp_opt, _P_sdp_opt)
from Network4 import PINNObserver
from network_lgain import PINNObserverL
from cert_tools import run_obs, hinf, min_gamma
torch.set_num_threads(1)
NOISE = 0.05; T_END = 20.0; NTR = 20; SEEDS = (0, 1, 2)
L0c = np.array(L0).reshape(2); Lsdp = np.array(_L_sdp_opt).reshape(2)
gains = {"classical L0": [L0c] * 3, "classical L* (SDP, R=PL)": [Lsdp] * 3, "NN2 outputs R": [], "NN2 outputs L": []}
Ps = {"classical L0": [P0] * 3, "classical L* (SDP, R=PL)": [np.array(_P_sdp_opt)] * 3, "NN2 outputs R": [], "NN2 outputs L": []}
var = {}
for key, tag, cls in (("NN2 outputs R", "Rparam", PINNObserver), ("NN2 outputs L", "Lparam", PINNObserverL)):
    for s in SEEDS:
        net = cls(n, p, P0, R0, t_end=T_END, hidden_x=32, layers_x=3) if cls is PINNObserver else cls(n, p, P0, R0, L0, t_end=T_END, hidden_x=32, layers_x=3)
        net.load_state_dict(torch.load(f"net_{tag}_{s}.pt")); net.eval()
        with torch.no_grad():
            tg = torch.linspace(0, T_END, 201).view(-1, 1); Lg = net.L(tg, torch.zeros_like(tg)).squeeze(-1).numpy()
            rr = torch.linspace(-0.3, 0.3, 61).view(-1, 1); Lr = net.L(torch.full_like(rr, 10.0), rr).squeeze(-1).numpy()
        gains[key].append(Lg.mean(0).astype(float)); Ps[key].append(net.P().detach().numpy().astype(float))
        var.setdefault(key, []).append((float(Lg.std(0).max()), float(Lr.std(0).max())))
res = {m: [] for m in gains}
for si in range(len(SEEDS)):
    rng = np.random.default_rng(999); store = {m: [] for m in gains}
    for k in range(NTR):
        x0 = np.array([2.0, -1.0]) + rng.normal(0, 1.2, 2); xh0 = x0 + rng.normal(0, 0.6, 2)
        t_np, x_np, y_np, u_np = simulate_true(x0=x0, t_end=T_END); tt = t_np
        yn = y_np[0] + NOISE * rng.standard_normal(len(tt)); ut = [u_input(t) for t in tt]
        for m in gains:
            e = x_np.T - run_obs(gains[m][si], xh0, tt, yn, ut); e2 = np.abs(e[:, 1]); rm = np.sqrt((e ** 2).mean(0))
            store[m].append([rm[0], rm[1], e2[tt <= 2].mean(), e2[(tt > 2) & (tt <= 8)].mean(), e2[tt > 8].mean()])
    for m in gains: res[m].append(np.mean(store[m], axis=0))
print(f"UNSEEN trajectories, noise {NOISE}, {NTR} trajectories, three networks per variant (classical rows identical)")
print(f"{'method':28s}{'RMSE x1':>9s}{'RMSE x2':>9s}{'|e2| 0-2s':>11s}{'2-8s':>8s}{'>8s':>8s}   std of RMSE x2 over nets")
for m, v in res.items():
    a = np.mean(v, axis=0); print(f"{m:28s}{a[0]:9.4f}{a[1]:9.4f}{a[2]:11.3f}{a[3]:8.3f}{a[4]:8.3f}   {np.std([x[1] for x in v]):.4f}")
print(f"\nCERTIFICATES of the constant gains (gamma* = {GAMMA:.3f}, sigma = {SIGMA:g}); margins at (P, P L-bar) with the network's own P")
print(f"{'gain':28s}{'L-bar':>18s}{'eig P':>16s}{'rob':>8s}{'dec':>8s}{'decay':>7s}{'H_inf':>7s}{'min gamma':>10s}")
rows = []
for m in gains:
    for si in range(len(SEEDS)):
        if m.startswith("classical") and si > 0: continue
        L = gains[m][si]; P = Ps[m][si]; R = P @ L.reshape(2, 1)
        wr = np.linalg.eigvalsh(lmi_matrix_robust(P, R, GAMMA))[-1]; wd = np.linalg.eigvalsh(lmi_matrix_decay(P, R))[-1]
        dec = -np.linalg.eigvals(A - np.outer(L, C.ravel())).real.max(); g = min_gamma(L)
        print(f"{m + ('' if m.startswith('classical') else f' s{si}'):28s}{str(L.round(2)):>18s}{str(np.linalg.eigvalsh(P).round(3)):>16s}{wr:8.3f}{wd:8.3f}{dec:7.2f}{hinf(L):7.3f}{(float('nan') if g is None else g):10.3f}")
        rows.append(dict(name=m, seed=si, L=L.tolist(), rob=float(wr), dec_margin=float(wd), decay=float(dec), hinf=float(hinf(L)), gamma_min=g))
print("\nVariation of the learned gain: max std over t at r=0 / max std over r in [-0.3,0.3] at t=10")
for m, v in var.items(): print(f"  {m}: " + ", ".join(f"({a:.4f}, {b:.4f})" for a, b in v))
json.dump({"heldout": {m: [list(map(float, x)) for x in v] for m, v in res.items()}, "cert": rows, "gain_variation": var}, open("lgain_eval_results.json", "w"))
