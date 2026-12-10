"""kf_benchmark.py -- what is attainable on this plant? Time-varying Kalman filter and its steady-state gain on the held-out protocol
(20 unseen trajectories, rng 999, noise 0.05, x_hat0 = x0 + N(0, 0.6^2 I)), against the classical gains and the proposed L-bar.
The filter knows the measurement noise std (0.05) and the initial-error std (0.6); the process-noise intensity q (force noise on the velocity)
is chosen on a separate tuning set (rng 123), not on the test set."""
import numpy as np, scipy.linalg as sl
from System4 import A, B, C, n, L0, _L_sdp_opt, simulate_true, u_input
from cert_tools import run_obs
NOISE = 0.05; T_END = 20.0; DT = 0.01; NTR = 20; SIG0 = 0.6
Lc_prop = np.array([10.0, 12.3])
def discretise(A, B, dt):
    M = np.zeros((n + B.shape[1], n + B.shape[1])); M[:n, :n] = A; M[:n, n:] = B
    E = sl.expm(M * dt); return E[:n, :n], E[:n, n:]
Phi, Bd = discretise(A, B, DT)
def kf(q, x0hat, yn, ut, steady=False):
    Qc = np.array([[0, 0], [0, q]]); Qd = sl.solve_discrete_lyapunov(Phi, Qd0) if False else None
    # discrete process noise by Van Loan
    M = np.block([[-A, Qc], [np.zeros((n, n)), A.T]]) * DT; E = sl.expm(M); Qd = E[n:, n:].T @ E[:n, n:]
    Rm = NOISE ** 2; x = x0hat.copy(); P = SIG0 ** 2 * np.eye(n); out = np.zeros((len(yn), n))
    if steady:
        Pss = sl.solve_discrete_are(Phi.T, C.T, Qd, np.array([[Rm]]))
        Kss = Pss @ C.T / (C @ Pss @ C.T + Rm)
    for i in range(len(yn)):
        if steady: K = Kss
        else:
            S = C @ P @ C.T + Rm; K = P @ C.T / S
        x = x + (K * (yn[i] - C @ x)).ravel()
        if not steady: P = (np.eye(n) - K @ C) @ P
        out[i] = x
        x = Phi @ x + (Bd @ ut[i]).ravel()
        if not steady: P = Phi @ P @ Phi.T + Qd
    return out, (Kss.ravel() if steady else None)
def trajectories(seed):
    rng = np.random.default_rng(seed)
    for k in range(NTR):
        x0 = np.array([2.0, -1.0]) + rng.normal(0, 1.2, 2); xh0 = x0 + rng.normal(0, 0.6, 2)
        t_np, x_np, y_np, u_np = simulate_true(x0=x0, t_end=T_END)
        yield t_np, x_np, xh0, y_np[0] + NOISE * rng.standard_normal(len(t_np)), [u_input(t) for t in t_np]
def metrics(tt, x_np, xh):
    e = x_np.T - xh; e2 = np.abs(e[:, 1]); rm = np.sqrt((e ** 2).mean(0))
    return [rm[0], rm[1], e2[tt <= 2].mean(), e2[(tt > 2) & (tt <= 8)].mean(), e2[tt > 8].mean()]
def evaluate(seed, fn):
    return np.mean([metrics(tt, x_np, fn(xh0, yn, ut)) for tt, x_np, xh0, yn, ut in trajectories(seed)], axis=0)
qs = np.logspace(-4, 1, 11)
tune = {q: evaluate(123, lambda x0, y, u, q=q: kf(q, x0, y, u)[0])[1] for q in qs}
qbest = min(tune, key=tune.get)
print("tuning set (rng 123), RMSE x2 of the time-varying KF per q:", {f"{q:.0e}": round(v, 4) for q, v in tune.items()}, "-> q =", f"{qbest:.1e}")
rows = {"classical L0": lambda x0, y, u: run_obs(np.array(L0).reshape(2), x0, np.arange(len(y)) * DT, y, u),
        "classical L* (SDP)": lambda x0, y, u: run_obs(np.array(_L_sdp_opt).reshape(2), x0, np.arange(len(y)) * DT, y, u),
        "proposed L-bar [10.0, 12.3]": lambda x0, y, u: run_obs(Lc_prop, x0, np.arange(len(y)) * DT, y, u),
        "Kalman filter, time-varying": lambda x0, y, u: kf(qbest, x0, y, u)[0],
        "Kalman filter, steady-state gain": lambda x0, y, u: kf(qbest, x0, y, u, True)[0]}
print(f"\nUNSEEN trajectories (rng 999), noise {NOISE}\n{'method':34s}{'RMSE x1':>9s}{'RMSE x2':>9s}{'|e2| 0-2s':>11s}{'2-8s':>8s}{'>8s':>8s}")
for m, f in rows.items():
    a = evaluate(999, f); print(f"{m:34s}{a[0]:9.4f}{a[1]:9.4f}{a[2]:11.3f}{a[3]:8.3f}{a[4]:8.3f}")
print("steady-state Kalman gain (discrete, per sample):", kf(qbest, np.zeros(2), np.zeros(5), [np.zeros(1)] * 5, True)[1].round(4), " -> continuous-time equivalent K/dt =", (kf(qbest, np.zeros(2), np.zeros(5), [np.zeros(1)] * 5, True)[1] / DT).round(2))
