"""Network5.py -- Network4's PINNObserver plus one positive multiplier tau (S-procedure for the Lipschitz term).
Default: tau is the SDP value tau* and is held fixed during training (TAU_MODE=fixed). A trainable tau collapsed to its
lower limit in our tests (TAU_MODE=bounded, tau = tau0 exp(2 tanh z)) and the certificate was not reached.

"""
import os
import numpy as np, torch, torch.nn as nn
from Network4 import PINNObserver

class PendulumObserver(PINNObserver):
    def __init__(self, n, p, P0, R0, t_end, tau0, **kw):
        super().__init__(n, p, P0, R0, t_end, **kw)
        self.tau0 = float(tau0)
        self.z_tau = nn.Parameter(torch.zeros((), dtype=torch.float32))
        self.fixed = os.environ.get("TAU_MODE", "fixed") == "fixed"
        if self.fixed: self.z_tau.requires_grad_(False)
    def tau(self): return self.tau0 * torch.exp(2.0 * torch.tanh(self.z_tau))
