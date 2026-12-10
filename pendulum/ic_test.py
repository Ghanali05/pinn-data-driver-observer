"""ic_test.py -- effect of the initial guess on the deployed fixed-gain observers (no retraining; the certificate holds for any x_hat0).
Gains: classical L0, L*, and the PINN gains Lbar of the saved networks net5_gf1.15_0.pt and net5_gf1.3_0.pt."""
import numpy as np, torch
from simlib5 import *
import System5 as S
from Network5 import PendulumObserver
def lbar(tag, seed=0):
    net = PendulumObserver(n, p, S.P0, S.R0, t_end=20.0, tau0=S.TAU_STAR); net.load_state_dict(torch.load(f"net5_{tag}_{seed}.pt")); net.eval()
    with torch.no_grad(): tg = torch.linspace(0, 20, 201).view(-1, 1); return net.L(tg, torch.zeros_like(tg)).squeeze(-1).numpy().mean(0).astype(float)
trajs = make_trajs()
gains = {"pole placement L0": S.L0.ravel(), "SDP L*": S.L_SDP.ravel()}
for tag in ("gf1.15", "gf1.3"):
    L = lbar(tag); gains[f"PINN {tag} s0 (L={L.round(1).tolist()})"] = L
print(f"{'observer':44s}{'x_hat0':>10s}{'RMSE x1':>9s}{'RMSE x2':>9s}{'0-2s':>7s}{'2-8s':>7s}{'>8s':>7s}")
for name, Lg in gains.items():
    for lab, mk in (("[0,0]", lambda yn: np.zeros(2)), ("[y0,0]", lambda yn: np.array([yn[0], 0.0]))):
        st = np.mean([stats(t, xt, sim_obs(Lg, mk(yn), t, yn, u)) for t, xt, yn, u in trajs], 0)
        print(f"{name:44s}{lab:>10s}{st[0]:9.4f}{st[1]:9.4f}{st[2]:7.3f}{st[3]:7.3f}{st[4]:7.3f}")
st = np.mean([stats(t, xt, sim_ekf(1e-3, np.zeros(2), t, yn, u)) for t, xt, yn, u in trajs], 0)
print(f"{'EKF (q2=1e-3)':44s}{'[0,0]':>10s}{st[0]:9.4f}{st[1]:9.4f}{st[2]:7.3f}{st[3]:7.3f}{st[4]:7.3f}")
