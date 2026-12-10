"""lipschitz_forms.py -- three ways to bound the pendulum nonlinearity in the S-procedure, same SDP otherwise
(merged certificate, sigma = 2, P >= I, global sector l = 1 ... 9.81):
  full      : classical Lipschitz condition |df| <= l |e|, df in R^2, input matrix I, weight tau l^2 I     (no structure used)
  H, l^2 I  : the input direction H is kept (df = H dphi), weight tau l^2 I
  structured: df = H dphi with |dphi| <= l |e1|, weight tau l^2 E'E (used in the paper)"""
import numpy as np, cvxpy as cp
from System5 import A0, B, C, D_w, H, E
n, p = 2, 1; I2 = np.eye(2); PMIN = 1.0
def sdp(ell, sigma, mode):
    P = cp.Variable((n, n), symmetric=True); R = cp.Variable((n, p)); tau = cp.Variable(); g2 = cp.Variable()
    M11 = A0.T @ P + P @ A0 - C.T @ R.T - R @ C + 2 * sigma * P; Z = lambda a, b: np.zeros((a, b))
    G, W, q = {"full": (I2, I2, n), "H, l^2 I": (H, I2, 1), "structured": (H, E.T @ E, 1)}[mode]
    M = cp.bmat([[M11 + tau * ell**2 * W, -R @ D_w, -P, P @ G], [(-R @ D_w).T, -g2 * np.eye(1), Z(1, n), Z(1, q)],
                 [-P, Z(n, 1), -g2 * I2, Z(n, q)], [(P @ G).T, Z(q, 1), Z(q, n), -tau * np.eye(q)]])
    pr = cp.Problem(cp.Minimize(g2), [M << 0, P >> PMIN * I2, tau >= 1e-6, g2 >= 1e-6])
    try: pr.solve(solver=cp.CLARABEL)
    except Exception: return "solver error"
    return pr.status if pr.status not in ("optimal", "optimal_inaccurate") else f"gamma* = {np.sqrt(g2.value):.2f}"
print(f"{'ell':>6s}{'full Lipschitz (df in R^2)':>30s}{'H kept, weight l^2 I':>26s}{'structured (paper)':>22s}")
for ell in (1.0, 2.0, 3.0, 5.0, 9.81):
    print(f"{ell:6.2f}{sdp(ell, 2.0, 'full'):>30s}{sdp(ell, 2.0, 'H, l^2 I'):>26s}{sdp(ell, 2.0, 'structured'):>22s}")
