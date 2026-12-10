"""kf_timevarying_P_certificate.py -- the Kalman-Bucy gain is certified by a TIME-VARYING Lyapunov matrix P(t) = Sigma(t)^-1.
For L(t) = Sigma C' / Rm and Sigma' = A S + S A' - S C' C S / Rm + Q one has R = P L = C'/Rm and P' = -P Sigma' P.
Time-varying certificates: decay   P' + Psi + 2 sigma(t) P <= 0  (largest sigma(t) per instant),
                           robust  [[P' + Psi + I, -R Dw, -P], [., -g^2, 0], [., 0, -g^2 I]] <= 0  (smallest g(t) per instant, bisection).
Compare with the constant-P SDP of kf_schedule_certificate.py, which is infeasible for the same gains."""
import numpy as np, scipy.linalg as sl
from scipy.integrate import solve_ivp
from System4 import A, C, D_w, n
NOISE = 0.05; SIG0 = 0.6; Rm = NOISE ** 2; Dw = float(D_w.item()); T = 20.0
def run(q):
    Q = np.array([[0, 0], [0, q]])
    def f(t, s):
        S = s.reshape(n, n); return (A @ S + S @ A.T - S @ C.T @ C @ S / Rm + Q).ravel()
    ts = np.r_[0:2:0.01, 2:T + 0.5:0.5]
    sol = solve_ivp(f, (0, T), (SIG0 ** 2 * np.eye(n)).ravel(), t_eval=ts, rtol=1e-10, atol=1e-12, method="LSODA")
    sig_t, gam_t, Ls = [], [], []
    for t, s in zip(sol.t, sol.y.T):
        S = s.reshape(n, n); P = np.linalg.inv(S); Sd = A @ S + S @ A.T - S @ C.T @ C @ S / Rm + Q; Pd = -P @ Sd @ P
        R = C.T / Rm; Psi = A.T @ P + P @ A - C.T @ R.T - R @ C
        # largest sigma with Pd + Psi + 2 sigma P <= 0:  sigma = -lambda_max(P^-1/2 (Pd+Psi) P^-1/2) / 2
        Ph = sl.sqrtm(np.linalg.inv(P)).real; sig_t.append(-0.5 * np.linalg.eigvalsh(Ph @ (Pd + Psi) @ Ph)[-1])
        lo, hi = 1e-3, 1e6
        def ok(g):
            M = np.block([[Pd + Psi + np.eye(n), -R * Dw, -P], [-(R * Dw).T, -g * g * np.eye(1), np.zeros((1, n))], [-P, np.zeros((n, 1)), -g * g * np.eye(n)]])
            return np.linalg.eigvalsh(M)[-1] <= 1e-9
        if not ok(hi): gam_t.append(np.inf)
        else:
            for _ in range(80):
                mid = np.sqrt(lo * hi); lo, hi = (lo, mid) if ok(mid) else (mid, hi)
            gam_t.append(hi)
        Ls.append((S @ C.T / Rm).ravel())
    return sol.t, np.array(sig_t), np.array(gam_t), np.array(Ls)
if __name__ == "__main__":
    for q in (1e-4, 1e-2):
        t, sg, gm, L = run(q)
        print(f"q = {q:g}: L(0) = {L[0].round(1)}, L(1 s) = {L[100].round(2)}, L(20 s) = {L[-1].round(2)}")
        for tt in (0.0, 0.05, 0.2, 1.0, 5.0, 20.0):
            i = int(np.argmin(abs(t - tt))); print(f"   t = {t[i]:5.2f} s:  decay rate sigma(t) = {sg[i]:7.3f},  noise gain gamma(t) = {gm[i]:9.3f}")
        print(f"   over all t: min sigma(t) = {sg.min():.3f}, max gamma(t) = {gm.max():.3f}")
