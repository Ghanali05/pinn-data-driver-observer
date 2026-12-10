"""tv_energy_objective.py -- choose the certified time-varying gain by the error-energy bound itself.
Bound: int |e|^2 <= e0' P(0) e0 + gamma^2 int |w|^2.  With the known scales (initial error std SIG0 = 0.6, noise std 0.05, horizon 20 s) its expected value is
    J = SIG0^2 tr P(0) + NOISE^2 * T * gamma^2 .
Minimise J subject to the decay LMI (sigma = 2 throughout) and the robust LMI.  'const' = one (P,R) for all t (the paper's design); 'tv' = piecewise-linear P(t), R(t)
of tv_certificate_sdp.py.  Then run the resulting gain on the 20 unseen trajectories."""
import numpy as np, cvxpy as cp, io, contextlib
from System4 import A, C, D_w, n, P0
with contextlib.redirect_stdout(io.StringIO()):
    import kf_benchmark as kb
import tv_certificate_sdp as tv
from tv_eval import run_tv
Dw = float(D_w.item()); SIG0, NOISE, T = 0.6, 0.05, 20.0
def solve_J(nodes, floor, sigma=2.0, const=False, wnoise=NOISE ** 2 * T):
    N = len(nodes); K = 1 if const else N
    Ps = [cp.Variable((n, n), symmetric=True) for _ in range(K)]; Rs = [cp.Variable((n, 1)) for _ in range(K)]; g2 = cp.Variable(nonneg=True)
    P_ = (lambda k: Ps[0]) if const else (lambda k: Ps[k]); R_ = (lambda k: Rs[0]) if const else (lambda k: Rs[k])
    cons = [P >> floor * np.eye(n) for P in Ps]
    def Lmis(P, R, Pd):
        Psi = A.T @ P + P @ A - C.T @ R.T - R @ C; Md = Pd + Psi + 2 * sigma * P
        Mr = cp.bmat([[Pd + Psi + np.eye(n), -R * Dw, -P], [-(R * Dw).T, -g2 * np.eye(1), np.zeros((1, n))], [-P, np.zeros((n, 1)), -g2 * np.eye(n)]])
        return [(Md + Md.T) / 2 << 0, (Mr + Mr.T) / 2 << 0]
    if const: cons += Lmis(Ps[0], Rs[0], 0 * Ps[0])
    else:
        for k in range(N - 1):
            h = nodes[k + 1] - nodes[k]; Pd = (Ps[k + 1] - Ps[k]) / h
            cons += Lmis(Ps[k], Rs[k], Pd) + Lmis(Ps[k + 1], Rs[k + 1], Pd)
        cons += Lmis(Ps[-1], Rs[-1], 0 * Ps[-1])
    J = SIG0 ** 2 * cp.trace(P_(0)) + wnoise * g2
    pr = cp.Problem(cp.Minimize(J), cons); pr.solve(solver=cp.CLARABEL)
    if pr.status not in ("optimal", "optimal_inaccurate"): return None
    L = np.array([np.linalg.solve(P_(k).value, R_(k).value).ravel() for k in range(N)]); return np.sqrt(g2.value), J.value, L, P_(0).value
if __name__ == "__main__":
    fl_ref = float(np.linalg.eigvalsh(P0)[0]); nodes = tv.NODES
    print(f"{'design':46s}{'gamma':>7s}{'J':>8s}{'L(0)':>16s}{'RMSE x2':>9s}{'|e2| 0-2s':>11s}{'2-8s':>8s}")
    for name, const, floor in (("const (P,R), floor 0.17", True, fl_ref), ("const (P,R), floor 0.01", True, 0.01),
                               ("time-varying, floor 0.17", False, fl_ref), ("time-varying, floor 0.01", False, 0.01), ("time-varying, floor 0.001", False, 0.001)):
        r = solve_J(nodes, floor, const=const)
        if r is None: print(f"{name:46s} infeasible"); continue
        g, J, L, P_0 = r
        gf = (lambda t, L=L: L[0]) if const else tv.gain_fn(nodes, L)
        a = kb.evaluate(999, lambda x0, y, u: run_tv(gf, x0, np.arange(len(y)) * kb.DT, y, u))
        print(f"{name:46s}{g:7.2f}{J:8.3f}{str(L[0].round(1)):>16s}{a[1]:9.4f}{a[2]:11.3f}{a[3]:8.3f}")
