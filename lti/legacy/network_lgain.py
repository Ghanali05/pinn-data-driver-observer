"""network_lgain.py -- variant of Network4.PINNObserver in which NN2 outputs the gain L(t,r) directly.
    L(t,r) = L0 + N_L(t,r)   (last layer zero, so training starts at the pole-placement gain L0)
    R(t,r) = P L(t,r)        (computed inside the loss; the certificates are unchanged)
Everything else (NN1, P parametrisation, warm start P0, initial seed) is identical to PINNObserver."""
import torch
from Network4 import PINNObserver

class PINNObserverL(PINNObserver):
    def __init__(self, n, p, P0, R0, L0, **kw):
        super().__init__(n, p, P0, R0, **kw)
        self.register_buffer("L0", torch.tensor(L0, dtype=torch.float32).reshape(n, p))

    def L(self, t, r):
        inp = torch.cat([self._t_norm(t), r], dim=1)
        return self.L0.unsqueeze(0) + self.R_head(inp).view(-1, self.n, self.p)

    def R(self, t, r):
        return torch.einsum("nm,Nmp->Nnp", self.P(), self.L(t, r))
