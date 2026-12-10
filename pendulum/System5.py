"""
System5.py -- inverted pendulum benchmark (angle measured, angular velocity hidden).
  x1' = x2
  x2' = g sin(x1) - b x2 + u            (unit mass and length; u = applied torque, known)
  y   = x1 + w                          (w: measurement noise)
Split as  x' = A0 x + H phi(x1) + B u,   phi(x1) = g sin(x1),   A0 = [[0,1],[0,-b]],  H = [0;1].
Global sector bound |phi(a)-phi(b)| <= ELL |a-b|, ELL = g   (from the mean value theorem, |cos| <= 1).
Error dynamics:  e' = (A0 - L C) e + H dphi - L Dw w + eps_res,   |dphi| <= ELL |e1|.
Lipschitz term handled by the S-procedure with ONE scalar multiplier tau in the merged certificate (+2 sigma P).
"""
import numpy as np, cvxpy as cp
from scipy.signal import place_poles
from scipy.linalg import solve_continuous_lyapunov

g, b = 9.81, 0.5
n, p = 2, 1
A0 = np.array([[0.0, 1.0], [0.0, -b]])
B = np.array([[0.0], [1.0]])
C = np.array([[1.0, 0.0]])
D_w = np.array([[1.0]])
H = np.array([[0.0], [1.0]])
E = np.array([[1.0, 0.0]])
ELL = g
SIGMA = 2.0
NOISE_STD = 0.02          # rad
K_FB = np.array([15.81, 4.5])   # stabilising state feedback (poles of linearisation at -2,-3)
EXC_AMP, EXC_W = 7.0, 1.0

# ---- warm start: pole placement on the LINEAR part A0 -----------------------------
L0 = place_poles(A0.T, C.T, [-6.0, -7.0]).gain_matrix.T          # (n,p)
P0 = solve_continuous_lyapunov((A0 - L0 @ C).T, -np.eye(n))
P0 = P0 / np.linalg.eigvalsh(P0)[0]                              # scale lambda_min(P0) = 1 (= kappa_P of the network)
R0 = P0 @ L0

def lmi_matrix(P, R, gamma, tau, sigma=SIGMA):
    """Merged certificate, 6x6:
       [[A0'P+PA0-C'R'-RC+2 sigma P+tau ell^2 E'E, -R Dw, -P, P H],[., -g^2 I, 0, 0],[., 0, -g^2 I, 0],[., 0, 0, -tau]] <= 0"""
    M11 = A0.T @ P + P @ A0 - C.T @ R.T - R @ C + 2*sigma*P + tau * ELL**2 * (E.T @ E)
    M12 = -R @ D_w; M13 = -P; M14 = P @ H
    z = np.zeros
    return np.block([[M11, M12, M13, M14],
                     [M12.T, -gamma**2*np.eye(1), z((1, n)), z((1, 1))],
                     [M13.T, z((n, 1)), -gamma**2*np.eye(n), z((n, 1))],
                     [M14.T, z((1, 1)), z((1, n)), -tau*np.eye(1)]])

def gamma_l2(P, gamma, sigma=SIGMA):
    """scale-free certified gain  gamma / sqrt(2 sigma lambda_min(P))"""
    return float(gamma / np.sqrt(2.0 * sigma * np.linalg.eigvalsh(P)[0]))

def compute_optimal_gamma(sigma, solver=cp.CLARABEL):
    """min gamma^2 s.t. merged LMI, P >= I (scale normalisation: M is homogeneous in (P,R,gamma^2))."""
    P = cp.Variable((n, n), symmetric=True); R = cp.Variable((n, p))
    tau = cp.Variable(); g2 = cp.Variable()
    z = np.zeros; I = np.eye(n)
    M11 = A0.T @ P + P @ A0 - C.T @ R.T - R @ C + 2*sigma*P + tau*ELL**2*(E.T@E)
    M = cp.bmat([[M11, -R@D_w, -P, P@H],
                 [(-R@D_w).T, -g2*np.eye(1), z((1, n)), z((1, 1))],
                 [-P, z((n, 1)), -g2*I, z((n, 1))],
                 [(P@H).T, z((1, 1)), z((1, n)), -tau*np.eye(1)]])
    prob = cp.Problem(cp.Minimize(g2), [M << 0, P >> I, tau >= 1e-6, g2 >= 1e-6])
    prob.solve(solver=solver)
    assert prob.status in ("optimal", "optimal_inaccurate"), prob.status
    Pv, Rv = P.value, R.value
    return float(np.sqrt(g2.value)), float(tau.value), Pv, Rv, np.linalg.solve(Pv, Rv)

GAMMA_STAR, TAU_STAR, P_SDP, R_SDP, L_SDP = compute_optimal_gamma(SIGMA)
GAMMA_SLACK = 0.30                                   # training uses gamma = (1 + slack) gamma*, as in System4.py
GAMMA = (1.0 + GAMMA_SLACK) * GAMMA_STAR
TAU_R = TAU_STAR
GAMMA_L2_SDP = gamma_l2(P_SDP, GAMMA_STAR)
print(f"[System5] pendulum: gamma*={GAMMA_STAR:.4f} tau*={TAU_STAR:.3f} lambda_min(P*)={np.linalg.eigvalsh(P_SDP)[0]:.3f} "
      f"gamma_L2={GAMMA_L2_SDP:.4f}  L*={L_SDP.ravel().round(2)}  (L0={L0.ravel().round(2)})")
print(f"[System5] warm start (P0,L0): lambda_max(M) = {np.linalg.eigvalsh(lmi_matrix(P0, R0, GAMMA, TAU_R))[-1]:+.3f}")

def f_nl(x):
    """x: (...,2) -> nonlinear part H*phi(x1)  (...,2)"""
    out = np.zeros_like(x); out[..., 1] = g*np.sin(x[..., 0]); return out

def simulate_true(x0, t_end=20.0, dt=0.01, phase=0.0):
    """Closed loop: u = -K x + EXC_AMP sin(EXC_W t + phase). Returns t, x (2,N), y_clean (1,N), u (N,)"""
    N = int(round(t_end/dt)) + 1; t = np.arange(N)*dt
    x = np.zeros((2, N)); u = np.zeros(N); x[:, 0] = x0
    def ctrl(tt, xx): return -K_FB @ xx + EXC_AMP*np.sin(EXC_W*tt + phase)
    def rhs(tt, xx, uu): return A0 @ xx + f_nl(xx) + (B*uu).ravel()
    for k in range(N):
        u[k] = ctrl(t[k], x[:, k])
        if k == N-1: break
        uk = u[k]; xk = x[:, k]
        k1 = rhs(t[k], xk, uk); k2 = rhs(t[k], xk+dt/2*k1, uk); k3 = rhs(t[k], xk+dt/2*k2, uk); k4 = rhs(t[k], xk+dt*k3, uk)
        x[:, k+1] = xk + dt/6*(k1+2*k2+2*k3+k4)
    return t, x, (C @ x), u
