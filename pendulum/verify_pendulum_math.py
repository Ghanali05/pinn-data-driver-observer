"""verify_pendulum_math.py -- numerical checks of the pendulum mathematics (merged certificate).
 (1) SDP optimum: largest eigenvalue of the 6x6 matrix and of its Schur-reduced 2x2 form.
 (2) gain bound of the theorem along simulated runs (eps = 0): int |e|^2 <= [e0' P e0 + gamma^2 int |w|^2] / (2 sigma lambda_min(P)).
 (3) decay: V(t) <= exp(-2 sigma t) V(0) for w = 0.
 (4) the deployed gains of the saved networks: margin lambda_max(M) at (P, P L-bar) and the certified gain gamma_L2."""
import numpy as np, torch
from System5 import (A0, B, C, D_w, H, E, ELL, SIGMA, g, GAMMA_STAR, TAU_STAR, P_SDP, R_SDP, L_SDP, L0, P0, R0,
                     lmi_matrix, gamma_l2, simulate_true, f_nl)
from Network5 import PendulumObserver
n = 2
def reduced(P, R, gamma, tau):
    return (A0.T @ P + P @ A0 - C.T @ R.T - R @ C + 2 * SIGMA * P + tau * ELL**2 * (E.T @ E)
            + (R @ D_w @ D_w.T @ R.T + P @ P) / gamma**2 + (P @ H @ H.T @ P) / tau)
ev = np.linalg.eigvalsh
print(f"(1) SDP optimum: gamma* = {GAMMA_STAR:.4f}, tau* = {TAU_STAR:.4f}, L* = {L_SDP.ravel().round(2)}, eig P = {ev(P_SDP).round(4)}, gamma_L2 = {gamma_l2(P_SDP, GAMMA_STAR):.4f}")
print(f"    6x6 largest eig {ev(lmi_matrix(P_SDP, R_SDP, GAMMA_STAR, TAU_STAR))[-1]:+.2e}; reduced 2x2 largest eig {ev(reduced(P_SDP, R_SDP, GAMMA_STAR, TAU_STAR))[-1]:+.2e}")
print(f"    open loop: eig of A0 + H g E = {np.linalg.eigvals(A0 + H * g @ E).round(3)};  warm start (P0, L0 = {L0.ravel().round(2)}): lambda_max(M) {ev(lmi_matrix(P0, R0, GAMMA_STAR, TAU_STAR))[-1]:+.3f}")
# (2), (3): plant and observer (gain L*) are integrated JOINTLY with RK4 so that y(t) = x1(t) + w is used continuously (no sample-and-hold
# error); the observer is the ODE itself, hence eps = 0. Half of the runs are noise-free (decay check), half have piecewise-constant noise.
rng = np.random.default_rng(1); L = L_SDP.reshape(2); dt = 0.01; ratios = []; worst_dec = -1e9
K_FB = np.array([15.81, 4.5])
for k in range(200):
    x = np.array([0.8, -0.5]) + rng.normal(0, 0.3, 2); xh = x + rng.normal(0, 0.8, 2); phase = rng.uniform(0, 6.28); noisy = k % 2
    N = 1000; e0 = x - xh; V0 = e0 @ P_SDP @ e0; ie2 = 0.0; iw2 = 0.0; t = 0.0
    for i in range(N):
        w = 0.02 * rng.standard_normal() * noisy; u = -K_FB @ x + 7.0 * np.sin(t + phase)
        def F(z):
            xx, hh = z[:2], z[2:]
            return np.r_[A0 @ xx + f_nl(xx) + (B * u).ravel(), A0 @ hh + f_nl(hh) + (B * u).ravel() + L * (xx[0] + w - hh[0])]
        z = np.r_[x, xh]; k1 = F(z); k2 = F(z + dt / 2 * k1); k3 = F(z + dt / 2 * k2); k4 = F(z + dt * k3); z = z + dt / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
        x, xh = z[:2], z[2:]; t += dt; e = x - xh; ie2 += e @ e * dt; iw2 += w * w * dt
        if not noisy: worst_dec = max(worst_dec, e @ P_SDP @ e - np.exp(-2 * SIGMA * t) * V0)
    if noisy: ratios.append(ie2 / ((V0 + GAMMA_STAR**2 * iw2) / (2 * SIGMA * ev(P_SDP)[0])))
dec_ok = worst_dec <= 1e-9
print(f"(2) gain bound, 100 noisy runs with L*, eps = 0: max of  int|e|^2 / ((V(0) + gamma*^2 int|w|^2)/(2 sigma lambda_min(P))) = {max(ratios):.3f}   (must be <= 1)")
print(f"(3) decay, 100 noise-free runs with L*: max over runs and time of V(t) - exp(-2 sigma t) V(0) = {worst_dec:+.2e} (must be <= 0): {dec_ok}")
print("(4) deployed gains of the saved networks")
for tag, gf in (("gf1.15", 1.15), ("gf1.3", 1.3)):
    for sd in (0, 1):
        net = PendulumObserver(n, 1, P0, R0, t_end=20.0, tau0=TAU_STAR); net.load_state_dict(torch.load(f"net5_{tag}_{sd}.pt")); net.eval()
        with torch.no_grad(): tg = torch.linspace(0, 20, 201).view(-1, 1); Lb = net.L(tg, torch.zeros_like(tg)).squeeze(-1).numpy().mean(0).astype(float)
        P = net.P().detach().numpy().astype(float); R = P @ Lb.reshape(2, 1); tau = float(net.tau().detach()); gam = gf * GAMMA_STAR
        print(f"    {tag} seed {sd}: L-bar = {Lb.round(2)}, eig P = {ev(P).round(3)}, tau = {tau:.3f}, gamma = {gf}*gamma* = {gam:.3f}; "
              f"margin lambda_max(M) = {ev(lmi_matrix(P, R, gam, tau))[-1]:+.4f}, gamma_L2 = {gamma_l2(P, gam):.3f}")
