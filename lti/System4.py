"""
System4.py   (LTI test plant, ONE merged certificate)
-----------------------------------------------------------------
Plant: spring-mass-damper, y = C x + D_w w.

One LMI M(P, R, sigma, gamma) <= 0 replaces the former pair (bounded-real LMI + decay LMI):

    [ A'P + PA - C'R' - RC + 2 sigma P    -R D_w    -P    ]
    [            -D_w' R'                 -gamma^2 I  0   ]  <= 0 ,   L = P^{-1} R .
    [                -P                      0    -gamma^2 I ]

It gives  Vdot <= -2 sigma V + gamma^2 (|w|^2 + |eps|^2)  for V = e'Pe, so the decay rate sigma, the
noise-to-error gain and the residual enter through one inequality (cf. Mohite, Thm. 3.4/3.5 of the 2023
thesis, same structure with sigma_his = 2 sigma and delta = gamma^2). M_dec = A'P+PA-C'R'-RC+2 sigma P is its
top-left block, so M <= 0 implies M_dec <= 0.

The certified L2 gain is scale free:  gamma_L2 = gamma / sqrt(2 sigma lambda_min(P)).
M is homogeneous in (P, R, gamma^2), so the SDP  min gamma^2  is only well posed once the scale of P is
fixed. The SDP therefore uses the normalisation P >= I, which does not change L* or gamma_L2.
-----------------------------------------------------------------
"""

import numpy as np
from scipy.signal import place_poles
from scipy.linalg import solve_continuous_lyapunov
from scipy.integrate import solve_ivp

MASS,DAMPING,STIFF=1.0,0.5,1.0
A=np.array([[0.,1.],[-STIFF/MASS,-DAMPING/MASS]])

B=np.array([[0.],[1./MASS]]); C=np.array([[1.,0.]]); D=np.array([[0.]]);
D_w=np.array([[1.0]])       # noise input matrix; y = Cx + D_w w

n=A.shape[0]; n_u=B.shape[1]; p=C.shape[0]; p_w=D_w.shape[1]

OBSV=np.vstack([C,C@A]); assert np.linalg.matrix_rank(OBSV)==n

SIGMA=2.0            # decay-rate target -- still a design choice, fixed by us

L0=place_poles(A.T,C.T,OBS_POLES:=(-3.,-4.)).gain_matrix.T
Ac=A-L0@C; AC_EIGS=np.linalg.eigvals(Ac)
SIGMA_MAX=float(np.min(np.abs(AC_EIGS.real))); assert SIGMA<SIGMA_MAX
As=Ac+SIGMA*np.eye(n); Q=np.eye(n)
P0=solve_continuous_lyapunov(As.T,-Q); P0=0.5*(P0+P0.T)
R0=P0@L0
assert np.linalg.eigvalsh(P0)[0]>0


def lmi_matrix(P, R, gamma, sigma=SIGMA, A_mat=A, C_mat=C, Dw_mat=D_w):
    """Merged certificate M(P, R, sigma, gamma), see module docstring."""
    n_ = A_mat.shape[0]
    M11 = A_mat.T@P + P@A_mat - C_mat.T@R.T - R@C_mat + 2.0*sigma*P
    M12 = -R@Dw_mat
    M13 = -P
    top = np.hstack([M11, M12, M13])
    mid = np.hstack([M12.T, -(gamma**2)*np.eye(Dw_mat.shape[1]), np.zeros((Dw_mat.shape[1], n_))])
    bot = np.hstack([M13.T, np.zeros((n_, Dw_mat.shape[1])), -(gamma**2)*np.eye(n_)])
    return np.vstack([top, mid, bot])


def gamma_l2(P, gamma, sigma=SIGMA):
    """Scale-free certified L2 gain from (w, eps) to e (up to the V(0) term): gamma / sqrt(2 sigma lambda_min(P))."""
    return float(gamma/np.sqrt(2.0*sigma*np.linalg.eigvalsh(P)[0]))


def compute_optimal_gamma(A_mat, C_mat, Dw_mat, sigma, solver=None, tol=1e-8):
    """
    min gamma^2  s.t.  M(P, R, sigma, gamma) <= -tol I,  P >= I   (convex SDP, CVXPY/Clarabel).
    P >= I only fixes the scale (M is homogeneous in (P, R, gamma^2)); it does not change L* or gamma_L2.
    Returns (gamma, P, R, L).
    """
    import cvxpy as cp
    n_ = A_mat.shape[0]
    p_w = Dw_mat.shape[1]
    P = cp.Variable((n_, n_), symmetric=True)
    R = cp.Variable((n_, C_mat.shape[0]))
    gamma_sq = cp.Variable(nonneg=True)
    M11 = A_mat.T@P + P@A_mat - C_mat.T@R.T - R@C_mat + 2*sigma*P
    M12 = -R@Dw_mat
    M13 = -P
    top = cp.hstack([M11, M12, M13])
    mid = cp.hstack([M12.T, -gamma_sq*np.eye(p_w), np.zeros((p_w, n_))])
    bot = cp.hstack([M13.T, np.zeros((n_, p_w)), -gamma_sq*np.eye(n_)])
    M = cp.vstack([top, mid, bot])
    prob = cp.Problem(cp.Minimize(gamma_sq), [P >> np.eye(n_), M << -tol*np.eye(M.shape[0])])
    prob.solve(solver=solver or cp.CLARABEL)
    if prob.status != "optimal":
        raise RuntimeError(f"compute_optimal_gamma: SDP status='{prob.status}' (sigma={sigma} not achievable?)")
    P_opt, R_opt = P.value, R.value
    return float(np.sqrt(gamma_sq.value)), P_opt, R_opt, np.linalg.inv(P_opt) @ R_opt


GAMMA_STAR, _P_sdp_opt, _R_sdp_opt, _L_sdp_opt = compute_optimal_gamma(A, C, D_w, SIGMA)
# At gamma = gamma* the feasible set is a single point (zero margin), so training uses a small slack
# gamma_train = (1 + GAMMA_SLACK) * gamma*, which leaves room for a strictly negative margin.
import os as _os
GAMMA_SLACK = float(_os.environ.get("GAMMA_SLACK", "0.10"))   # env override only for the gamma = gamma* check
GAMMA = (1.0 + GAMMA_SLACK) * GAMMA_STAR
GAMMA_L2_SDP = gamma_l2(_P_sdp_opt, GAMMA_STAR)

# warm start: pole-placement gain L0 with the Lyapunov solution P0, rescaled to lambda_min(P0) = 1 (the scale of the SDP)
P0 = P0/np.linalg.eigvalsh(P0)[0]
R0 = P0@L0

print(f"[System4] SDP: gamma* = {GAMMA_STAR:.4f}, gamma_train = {GAMMA:.4f}, lambda_min(P*) = {np.linalg.eigvalsh(_P_sdp_opt)[0]:.4f}, "
      f"gamma_L2 = gamma/sqrt(2 sigma lambda_min(P)) = {GAMMA_L2_SDP:.4f}")
print(f"[System4] SDP gain L* = {_L_sdp_opt.ravel().round(4)}  (classical pole-placement L0 = {L0.ravel().round(4)})")
_M0 = lmi_matrix(P0, R0, GAMMA)
print(f"[System4] warm start (P0, L0) worst eigenvalue of M: {np.linalg.eigvalsh(_M0)[-1]:+.4f}")


def u_input(t): return np.array([2.0])
def plant_ode(t,x): return A@x+B@u_input(t)
def simulate_true(x0=np.array([2.,-1.]),t_end=20.,dt=0.01):
    te=np.arange(0.,t_end+dt,dt)
    sol=solve_ivp(plant_ode,(te[0],te[-1]),x0,t_eval=te,method="RK45",rtol=1e-10,atol=1e-12)
    return sol.t,sol.y,C@sol.y,np.stack([u_input(ti) for ti in sol.t],axis=1)