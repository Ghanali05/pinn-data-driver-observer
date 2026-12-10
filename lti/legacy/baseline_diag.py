"""baseline_diag.py -- how much does the gain term K*r contribute to the APINN-Obs residual on the training data?
Uses the saved networks net_apinn_<seed>.pt and the same data generator as baseline_apinn.py / multi_exp.py."""
import numpy as np, torch
from System4 import A, B, C, n, p, simulate_true, u_input
from apinn_model import APINN
torch.set_num_threads(1)
K = 6; T_END = 20.0; NOISE = 0.05; NC = 400
At = torch.tensor(A, dtype=torch.float32); Bt = torch.tensor(B, dtype=torch.float32); Ct = torch.tensor(C, dtype=torch.float32)
for SEED in (0, 1, 2):
    rng = np.random.default_rng(SEED); tc, yc, idc, uc = [], [], [], []
    for k in range(K):
        x0 = np.array([2.0, -1.0]) + rng.normal(0, 1.2, 2); xh0 = x0 + rng.normal(0, 0.6, 2)
        t_np, x_np, y_np, u_np = simulate_true(x0=x0, t_end=T_END)
        t_c = np.sort(np.concatenate([rng.uniform(0, 3.0, 0), rng.uniform(0, T_END, NC)])); tc.append(t_c.reshape(-1, 1))
        yc.append((np.interp(t_c, t_np, y_np[0]) + NOISE * rng.standard_normal(NC)).reshape(-1, 1))
        uc.append(np.stack([u_input(ti) for ti in t_c], 0)); idc.append(np.tile(xh0, (NC, 1)))
        ix = np.linspace(0, len(t_np) - 1, 200).astype(int); rng.standard_normal(len(ix))      # keep the rng stream identical
    T = lambda a, **kw: torch.tensor(np.vstack(a), dtype=torch.float32, **kw)
    t_col = T(tc, requires_grad=True); y_col = T(yc); x0c = T(idc); u_col = T(uc)
    d = torch.load(f"net_apinn_{SEED}.pt", weights_only=False); net = APINN(); net.load_state_dict(d["state"]); net.eval()
    xh, Kg = net(t_col, x0c)
    dx = torch.stack([torch.autograd.grad(xh[:, i].sum(), t_col, create_graph=False, retain_graph=True)[0].squeeze(-1) for i in range(n)], 1)
    r = y_col - xh @ Ct.T; Kr = (Kg @ r.unsqueeze(-1)).squeeze(-1); phys = dx - xh @ At.T - u_col @ Bt.T
    f = lambda z: float(z.detach().pow(2).sum(1).mean().sqrt())
    print(f"seed {SEED}: rms innovation |r| = {float(r.detach().pow(2).mean().sqrt()):.4f} (noise std {NOISE})   rms(K r) = {f(Kr):.4f}   rms(dxh/dt - A xh - B u) = {f(phys):.4f}   ratio = {f(Kr)/f(phys):.3f}   |K| rms = {float(Kg.detach().pow(2).sum((1,2)).mean().sqrt()):.3f}")
