"""tv_certificate_sdp.py -- certified TIME-VARYING gain by a differential-LMI SDP (oscillator, System4).
P(t), R(t) are piecewise linear on a time grid (nodes t_0..t_N); L(t) = P(t)^-1 R(t).  Because P and R are affine on each interval, the
time-varying LMIs (with P' = (P_{k+1}-P_k)/h_k) hold on the whole interval if they hold at both of its end points.
    decay:   P' + Psi(P,R) + 2 sigma(t) P <= 0         ->  |e|: V(t) <= exp(-2 int sigma) V(0)
    robust:  [[P' + Psi + I, -R Dw, -P], [., -g^2, 0], [., 0, -g^2 I]] <= 0   ->  int |e|^2 <= e0' P(0) e0 + g^2 int |w|^2
Schedule: sigma(t) = SIG_EARLY for t < T1, SIG_LATE (= 2) afterwards.  After t = T_END the pair (P,R) is constant (P' = 0).
Objective: smallest gamma.  Then L(t) is run on the 20 unseen trajectories of kf_benchmark (rng 999, noise 0.05)."""
import sys, numpy as np, cvxpy as cp
from System4 import A, C, D_w, n, P0
PFLOOR = float(np.linalg.eigvalsh(P0)[0]); Dw = float(D_w.item())
NODES = np.r_[0, 0.05, 0.1, 0.2, 0.3, 0.5, 0.75, 1.0, 1.5, 2.0, 3.0, 4.0]
def solve(sig_early, T1=1.0, sig_late=2.0, nodes=NODES, gamma_fixed=None):
    N = len(nodes); Ps = [cp.Variable((n, n), symmetric=True) for _ in range(N)]; Rs = [cp.Variable((n, 1)) for _ in range(N)]
    g2 = cp.Variable(nonneg=True) if gamma_fixed is None else gamma_fixed ** 2; cons = [P >> PFLOOR * np.eye(n) for P in Ps]
    def Lmis(P, R, Pd, sg):
        Psi = A.T @ P + P @ A - C.T @ R.T - R @ C
        Md = Pd + Psi + 2 * sg * P
        Mr = cp.bmat([[Pd + Psi + np.eye(n), -R * Dw, -P], [-(R * Dw).T, -g2 * np.eye(1), np.zeros((1, n))], [-P, np.zeros((n, 1)), -g2 * np.eye(n)]])
        return [(Md + Md.T) / 2 << 0, (Mr + Mr.T) / 2 << 0]
    for k in range(N - 1):
        h = nodes[k + 1] - nodes[k]; Pd = (Ps[k + 1] - Ps[k]) / h; sg = sig_early if nodes[k + 1] <= T1 + 1e-9 else sig_late
        cons += Lmis(Ps[k], Rs[k], Pd, sg) + Lmis(Ps[k + 1], Rs[k + 1], Pd, sg)
    cons += Lmis(Ps[-1], Rs[-1], 0 * Ps[-1], sig_late)
    pr = cp.Problem(cp.Minimize(g2) if gamma_fixed is None else cp.Minimize(0), cons); pr.solve(solver=cp.CLARABEL)
    if pr.status not in ("optimal", "optimal_inaccurate"): return None
    P = [p.value for p in Ps]; R = [r.value for r in Rs]; L = np.array([np.linalg.solve(p, r).ravel() for p, r in zip(P, R)])
    return (np.sqrt(g2.value) if gamma_fixed is None else gamma_fixed), nodes, P, L
def gain_fn(nodes, L):
    def f(t):
        t = min(t, nodes[-1]); return np.array([np.interp(t, nodes, L[:, j]) for j in range(n)])
    return f
if __name__ == "__main__":
    print("constant (P,R) over the whole horizon, for reference: sigma = 2 -> gamma* = 2.349 (System3 print)")
    for se in (2.0, 3.0, 4.0, 6.0, 8.0, 12.0):
        r = solve(se)
        print(f"sigma_early = {se:4.1f} for t < 1 s, then 2:  " + ("infeasible" if r is None else f"gamma* = {r[0]:.3f},  L(0) = {r[3][0].round(2)}, L(0.5 s) = {r[3][5].round(2)}, L(1 s) = {r[3][7].round(2)}, L(4 s) = {r[3][-1].round(2)}"))
