"""
Network.py   (Model 3 -- joint P,L, conditional trajectory head)
─────────────────────────────────────────────────────────────────
ONE change from the previous Network3.py: the trajectory head is
now CONDITIONAL on an initial-condition identifier, not just time.

    x_hat(t)        -->   x_hat(t, x0id)

x0id is a (N, n) tensor: the assumed initial state x_hat0 for
whichever trajectory that collocation point belongs to. This is
the standard "parameter as additional input" strategy for
parametric PINNs (see references in the training script) -- it
lets a SINGLE network represent a whole family of trajectories
instead of memorising one, which is required for training on
multiple (x0_true, x_hat0) pairs at once.

For single-trajectory training (e.g. your existing NF_01 file),
nothing else changes: just build an x0id column that repeats the
same x_hat0 for every collocation point, exactly as before. The
network and loss functions don't know or care whether x0id varies
across the batch or not.

Everything else (R_head, the P Cholesky block, the certificate)
is IDENTICAL to the previous Network3.py.

NOTATION
    x0id  : (N, n) -- the identifier fed to x_hat. Numerically the
            SAME values as x_hat0 (the assumed initial condition),
            but conceptually a separate input: it's what lets x_hat
            tell trajectories apart.
─────────────────────────────────────────────────────────────────
"""

import numpy as np
import torch
import torch.nn as nn


def mlp(n_in, n_out, n_hidden, n_layers, zero_last=False):
    """Plain tanh MLP. n_layers counts HIDDEN layers."""
    layers, d = [], n_in
    for _ in range(n_layers):
        layers += [nn.Linear(d, n_hidden), nn.Tanh()]
        d = n_hidden
    last = nn.Linear(d, n_out)
    if zero_last:
        nn.init.zeros_(last.weight)
        nn.init.zeros_(last.bias)
    layers.append(last)
    return nn.Sequential(*layers)


class PINNObserver(nn.Module):
    """
    Parameters
    ----------
    n, p        : state and output dimension
    P0, R0      : (n,n) and (n,p) numpy arrays from System.py
                  (warm-start values only -- not a box/certificate)
    t_end       : end of the time window, for input normalisation
    hidden_x, layers_x : trajectory head size   (default 32, 3)
    hidden_R, layers_R : gain head size         (default 32, 3)
    kappa_P     : P = P_hat P_hat' + kappa_P I, so lambda_min(P) >= kappa_P; kappa_P = 1 is the scale of the SDP (System4.py)
    """

    def __init__(self, n, p, P0, R0, t_end,
                 hidden_x=32, layers_x=3,
                 hidden_R=32, layers_R=3,
                 kappa_P=1.0):
        super().__init__()
        self.n, self.p = n, p
        self.t_end = float(t_end)
        self.kappa_P = kappa_P

        # ── head 1: trajectory, (t, x0id) -> x_hat ──────────────────
        # input dim = 1 (time) + n (initial-condition identifier)
        self.x_head = mlp(1 + n, n, hidden_x, layers_x)

        # ── head 2: gain, (t, r) -> R (flat), UNCONSTRAINED ─────────
        self.R_head = mlp(1 + p, n * p, hidden_R, layers_R,
                          zero_last=True)
        self.register_buffer("R0", torch.tensor(R0, dtype=torch.float32))

        # ── head 3: P, Cholesky (NOT frozen -- trains throughout) ───
        Lc0 = np.linalg.cholesky(np.asarray(P0) - 0.99 * kappa_P * np.eye(n))
        self.tril_idx = torch.tril_indices(n, n)
        self.chol_raw = nn.Parameter(
            torch.tensor(Lc0[self.tril_idx[0], self.tril_idx[1]],
                         dtype=torch.float32)
        )

    # ─────────────────────────────────────────────────────────────
    def P(self):
        """Lyapunov matrix. Positive definite by construction."""
        Lc = torch.zeros(self.n, self.n, dtype=self.chol_raw.dtype,
                         device=self.chol_raw.device)
        Lc[self.tril_idx[0], self.tril_idx[1]] = self.chol_raw
        return Lc @ Lc.T + self.kappa_P * torch.eye(
            self.n, dtype=Lc.dtype, device=Lc.device)

    def _t_norm(self, t):
        """Normalise raw time [0, t_end] -> [-1, 1]."""
        return 2.0 * t / self.t_end - 1.0

    def x_hat(self, t, x0id):
        """
        t : (N,1) raw time.  x0id : (N,n) initial-condition identifier
        (the assumed x_hat0 for whichever trajectory this point
        belongs to -- repeat the same row for single-trajectory data).
        -> (N,n) state estimate.
        """
        return self.x_head(torch.cat([self._t_norm(t), x0id], dim=1))

    def R(self, t, r):
        """Adaptive gain head, a function of TIME and INNOVATION.
        UNCHANGED from before -- x0id does not feed the gain head;
        only x_hat needs to know which trajectory it's drawing."""
        inp = torch.cat([self._t_norm(t), r], dim=1)     # (N, 1+p)
        raw = self.R_head(inp).view(-1, self.n, self.p)
        return self.R0.unsqueeze(0) + raw

    def L(self, t, r):
        """Derived gain L = P^{-1} R(t, r). UNCHANGED."""
        Rb = self.R(t, r)
        P = self.P()
        Pinv = torch.linalg.inv(P)
        return torch.einsum("nm,Nmp->Nnp", Pinv, Rb)

    def forward(self, t, x0id, y, C):
        """
        Convenience pass used by the residual loss.
        t : (N,1)  x0id : (N,n)  y : (N,p)  C : (p,n)
        Returns x_hat (N,n), r (N,p), L (N,n,p)
        """
        xh = self.x_hat(t, x0id)
        r = y - xh @ C.T
        return xh, r, self.L(t, r)

    def n_params(self):
        return sum(q.numel() for q in self.parameters() if q.requires_grad)


# ══════════════════════════════════════════════
# self-test
# ══════════════════════════════════════════════

if __name__ == "__main__":
    from System4 import A, C, n, p, P0, L0, R0, SIGMA, GAMMA

    torch.manual_seed(0)
    net = PINNObserver(n, p, P0, R0, t_end=20.0)

    print("=" * 58)
    print("PINN OBSERVER NETWORK  (Model 3 -- conditional trajectory head)")
    print("=" * 58)
    print(f"x_hat head : {1+n} -> 32 -> 32 -> 32 -> {n}   (tanh; t + x0id)")
    print(f"R head     : {1+p} -> 32 -> 32 -> 32 -> {n*p}   (tanh, zeroed, UNCONSTRAINED)")
    print(f"P          : 3 free scalars (Cholesky, TRAINABLE throughout)")
    print(f"total trainable parameters : {net.n_params():,}")

    P_t = net.P().detach().numpy()
    print(f"\nmax |P - P0| = {np.abs(P_t - P0).max():.3e}")
    assert np.allclose(P_t, P0, atol=0.02)

    t = torch.linspace(0, 20, 7).view(-1, 1)
    id_a = torch.tensor([[2.0, -1.0]]).expand(7, -1)
    id_b = torch.tensor([[-1.0, 3.0]]).expand(7, -1)
    xa = net.x_hat(t, id_a).detach().numpy()
    xb = net.x_hat(t, id_b).detach().numpy()
    print(f"\nx_hat(t, id_a) at t=0: {xa[0]}")
    print(f"x_hat(t, id_b) at t=0: {xb[0]}  (should differ from id_a)")

    t.requires_grad_(True)
    xh = net.x_hat(t, id_a)
    dxh = torch.autograd.grad(xh.sum(), t, create_graph=True)[0]
    print(f"\nd(x_hat)/dt shape = {tuple(dxh.shape)}   (autodiff works)")

    print("\n" + "=" * 58)
    print("Network.py OK -- ready for loss.py")
    print("=" * 58)