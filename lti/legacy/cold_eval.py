"""cold_eval.py -- cold start (P = I, R = 0, i.e. L = 0 at the start; no pole-placement warm start) versus the warm start of the paper.
Needs net_Cold_<seed>.pt (lgain_exp.py with COLD=1) and net_Rparam_<seed>.pt. Same held-out protocol as heldout.py."""
import numpy as np, torch
from System4 import (A, C, n, p, P0, R0, GAMMA, SIGMA, lmi_matrix_robust, lmi_matrix_decay, simulate_true, u_input, L0, _L_sdp_opt)
from Network4 import PINNObserver
from cert_tools import run_obs, hinf, min_gamma
torch.set_num_threads(1)
NOISE = 0.05; T_END = 20.0; NTR = 20
def load(tag, s, cold):
    net = PINNObserver(n, p, np.eye(n) if cold else P0, np.zeros((n, p)) if cold else R0, t_end=T_END, hidden_x=32, layers_x=3)
    net.load_state_dict(torch.load(f"net_{tag}_{s}.pt")); net.eval()
    with torch.no_grad(): tg = torch.linspace(0, T_END, 201).view(-1, 1); L = net.L(tg, torch.zeros_like(tg)).squeeze(-1).numpy()
    return net.P().detach().numpy().astype(float), L.mean(0).astype(float), float(L.std(0).max())
sets = {"warm start (paper)": ("Rparam", False), "cold start (P=I, R=0)": ("Cold", True)}
print(f"{'variant':26s}{'L-bar':>18s}{'eig P':>16s}{'rob':>8s}{'dec':>8s}{'decay':>7s}{'H_inf':>7s}{'min gamma':>10s}{'RMSE x2':>9s}{'0-2s':>7s}{'>8s':>7s}{'std_t(L)':>9s}")
for name, (tag, cold) in sets.items():
    for s in (0, 1, 2):
        P, L, sd = load(tag, s, cold); R = P @ L.reshape(2, 1)
        wr = np.linalg.eigvalsh(lmi_matrix_robust(P, R, GAMMA))[-1]; wd = np.linalg.eigvalsh(lmi_matrix_decay(P, R))[-1]
        rng = np.random.default_rng(999); st = []
        for k in range(NTR):
            x0 = np.array([2.0, -1.0]) + rng.normal(0, 1.2, 2); xh0 = x0 + rng.normal(0, 0.6, 2)
            t_np, x_np, y_np, u_np = simulate_true(x0=x0, t_end=T_END); yn = y_np[0] + NOISE * rng.standard_normal(len(t_np)); ut = [u_input(t) for t in t_np]
            e = x_np.T - run_obs(L, xh0, t_np, yn, ut); e2 = np.abs(e[:, 1]); st.append([np.sqrt((e[:, 1] ** 2).mean()), e2[t_np <= 2].mean(), e2[t_np > 8].mean()])
        a = np.mean(st, axis=0); g = min_gamma(L); dec = -np.linalg.eigvals(A - np.outer(L, C.ravel())).real.max()
        print(f"{name + f' s{s}':26s}{str(L.round(2)):>18s}{str(np.linalg.eigvalsh(P).round(3)):>16s}{wr:8.3f}{wd:8.3f}{dec:7.2f}{hinf(L):7.3f}{(float('nan') if g is None else g):10.3f}{a[0]:9.4f}{a[1]:7.3f}{a[2]:7.3f}{sd:9.4f}")
