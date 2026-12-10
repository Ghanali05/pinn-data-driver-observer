"""kf_schedule_certificate.py -- can the time-varying Kalman gain schedule L(t) be certified with ONE common P?
SDP: minimise gamma^2 s.t. P >= p_floor I and, for every t on a grid, M_dec(P, P L(t), sigma) <= 0 and M_rob(P, P L(t), gamma) <= 0.
L(t) is the continuous-time equivalent gain K_d(t)/dt of the Kalman filter of kf_benchmark.py (q chosen there)."""
import sys, numpy as np, cvxpy as cp, scipy.linalg as sl
from System4 import A, B, C, D_w, n, P0
import kf_benchmark as kb
PFLOOR = float(np.linalg.eigvalsh(P0)[0]); DT = kb.DT; Rm = kb.NOISE ** 2
def kf_gains(q, T=20.0):
    Qc = np.array([[0, 0], [0, q]]); M = np.block([[-A, Qc], [np.zeros((n, n)), A.T]]) * DT; E = sl.expm(M); Qd = E[n:, n:].T @ E[:n, n:]
    P = kb.SIG0 ** 2 * np.eye(n); out = []
    for i in range(int(T / DT) + 1):
        K = P @ C.T / (C @ P @ C.T + Rm); out.append((K / DT).ravel()); P = (np.eye(n) - K @ C) @ P; P = kb.Phi @ P @ kb.Phi.T + Qd
    return np.array(out)
def certify(gains, sigma, tgrid_idx):
    P = cp.Variable((n, n), symmetric=True); g2 = cp.Variable(nonneg=True); cons = [P >> PFLOOR * np.eye(n)]; Dw = float(D_w.item())
    for i in tgrid_idx:
        R = P @ gains[i].reshape(n, 1)
        Mdec = A.T @ P + P @ A - C.T @ R.T - R @ C + 2 * sigma * P
        M11 = A.T @ P + P @ A - C.T @ R.T - R @ C + np.eye(n)
        Mrob = cp.bmat([[M11, -R * Dw, -P], [-(R * Dw).T, -g2 * np.eye(1), np.zeros((1, n))], [-P, np.zeros((n, 1)), -g2 * np.eye(n)]])
        cons += [Mdec << 0, Mrob << 0]
    pr = cp.Problem(cp.Minimize(g2), cons)
    try: pr.solve(solver=cp.CLARABEL)
    except Exception: return None
    return float(np.sqrt(g2.value)) if pr.status in ("optimal", "optimal_inaccurate") else None
if __name__ == "__main__":
    for q in (1e-4, 1e-2):
        G = kf_gains(q); idx = np.unique(np.r_[0:50:5, 50:400:25, 400:2001:100])
        print(f"q = {q:g}: L(0) = {G[0].round(1)}, L(1 s) = {G[100].round(2)}, L(5 s) = {G[500].round(2)}, L(20 s) = {G[-1].round(2)}")
        for sigma in (2.0, 1.0, 0.5, 0.0):
            g = certify(G, sigma, idx); print(f"   sigma = {sigma:3.1f}: smallest gamma with a common P = {'infeasible' if g is None else f'{g:.3f}'}")
