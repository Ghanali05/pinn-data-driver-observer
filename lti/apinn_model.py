"""APINN-Obs network of Farkane et al. (2025): [t, x_hat0] -> [x_hat(t), K(t, x_hat0)]"""
import torch, torch.nn as nn
from System4 import n, p
T_END = 20.0


class APINN(nn.Module):
    """[t, x_hat0] -> [x_hat(t) (n), K(t, x_hat0) (n*p)]"""
    def __init__(s, width=50, depth=5):
        super().__init__()
        s.inp = nn.Linear(1 + n, width); s.ln0 = nn.LayerNorm(width)
        s.hid = nn.ModuleList([nn.Linear(width, width) for _ in range(depth - 1)])
        s.lns = nn.ModuleList([nn.LayerNorm(width) for _ in range(depth - 1)])
        s.out = nn.Linear(width, n + n * p)
    def forward(s, t, x0):
        h = torch.tanh(s.ln0(s.inp(torch.cat([t / T_END, x0], 1))))
        for lin, ln in zip(s.hid, s.lns): h = h + torch.tanh(ln(lin(h)))     # residual connection
        o = s.out(h); return o[:, :n], o[:, n:].reshape(-1, n, p)
