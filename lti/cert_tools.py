"""cert_tools.py -- helpers shared by the evaluation scripts: RK4 observer with a constant gain, exact H-infinity norm,
and the smallest gamma certifying the merged LMI for a FIXED gain (SDP in P, CVXPY + Clarabel)."""
import numpy as np, cvxpy as cp
from System4 import A, B, C, D_w, P0, SIGMA
DT = 0.01; PFLOOR = 1.0     # scale normalisation P >= I (no effect on the gain or on gamma_L2)

def run_obs(L, x0hat, tt, yn, ut):
    x = x0hat.copy(); out = np.zeros((len(tt), 2)); out[0] = x
    f = lambda x, y, u: A @ x + (B @ u).ravel() + L * (y - (C @ x)[0])
    for i in range(len(tt) - 1):
        y = yn[i]; u = ut[i]; h = DT
        k1 = f(x, y, u); k2 = f(x + h / 2 * k1, y, u); k3 = f(x + h / 2 * k2, y, u); k4 = f(x + h * k3, y, u)
        x = x + h / 6 * (k1 + 2 * k2 + 2 * k3 + k4); out[i + 1] = x
    return out

def hinf(L):
    Acl = A - np.outer(L, C.ravel()); G = lambda w: -(np.linalg.solve(1j * w * np.eye(2) - Acl, L.reshape(2, 1)) * D_w.item())
    return max(np.linalg.norm(G(w), 2) for w in np.logspace(-3, 3, 4000))

def min_gamma(L):
    """smallest gamma (merged LMI, P >= I) that certifies the fixed gain L; returns (gamma, gamma_L2) or None"""
    Lc = L.reshape(2, 1); P = cp.Variable((2, 2), symmetric=True); g2 = cp.Variable(nonneg=True); R = P @ Lc; Dw = float(D_w.item())
    M11 = A.T @ P + P @ A - C.T @ R.T - R @ C + 2 * SIGMA * P
    M = cp.bmat([[M11, -R * Dw, -P], [-(R * Dw).T, -g2 * np.eye(1), np.zeros((1, 2))], [-P, np.zeros((2, 1)), -g2 * np.eye(2)]])
    pr = cp.Problem(cp.Minimize(g2), [P >> PFLOOR * np.eye(2), M << 0])
    try: pr.solve(solver=cp.CLARABEL)
    except Exception: return None
    if pr.status not in ("optimal", "optimal_inaccurate"): return None
    g = float(np.sqrt(g2.value)); return g, g / float(np.sqrt(2 * SIGMA * np.linalg.eigvalsh(P.value)[0]))
