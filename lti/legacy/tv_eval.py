"""tv_eval.py -- unseen-trajectory test (rng 999, noise 0.05) of the certified time-varying gains of tv_certificate_sdp.py, against the constant gains and the Kalman filter."""
import numpy as np, io, contextlib
from System4 import A, B, C, n, _L_sdp_opt
with contextlib.redirect_stdout(io.StringIO()):
    import kf_benchmark as kb
import tv_certificate_sdp as tv
DT = kb.DT
def run_tv(gfun, x0hat, tt, yn, ut):
    x = x0hat.copy(); out = np.zeros((len(tt), 2)); out[0] = x
    for i in range(len(tt) - 1):
        y = yn[i]; u = ut[i]; h = DT; t = tt[i]
        L1 = gfun(t); L2 = gfun(t + h / 2); L3 = gfun(t + h)
        f = lambda x, L: A @ x + (B @ u).ravel() + L * (y - (C @ x)[0])
        k1 = f(x, L1); k2 = f(x + h / 2 * k1, L2); k3 = f(x + h / 2 * k2, L2); k4 = f(x + h * k3, L3)
        x = x + h / 6 * (k1 + 2 * k2 + 2 * k3 + k4); out[i + 1] = x
    return out
rows = {"constant L* (SDP)": lambda x0, y, u: kb.rows["classical L* (SDP)"](x0, y, u),
        "Kalman filter, time-varying": lambda x0, y, u: kb.kf(kb.qbest, x0, y, u)[0]}
print(f"{'method':44s}{'gamma':>7s}{'RMSE x1':>9s}{'RMSE x2':>9s}{'|e2| 0-2s':>11s}{'2-8s':>8s}{'>8s':>8s}")
for m, f in rows.items():
    a = kb.evaluate(999, f); print(f"{m:44s}{'':>7s}{a[0]:9.4f}{a[1]:9.4f}{a[2]:11.3f}{a[3]:8.3f}{a[4]:8.3f}")
for se in (2.0, 3.0, 4.0, 6.0, 8.0):
    r = tv.solve(se)
    if r is None: print(f"sigma_early {se}: infeasible"); continue
    g, nodes, P, L = r; gf = tv.gain_fn(nodes, L)
    a = kb.evaluate(999, lambda x0, y, u: run_tv(gf, x0, np.arange(len(y)) * DT, y, u))
    print(f"{'certified TV gain, sigma_early = %.0f (t<1 s)' % se:44s}{g:7.2f}{a[0]:9.4f}{a[1]:9.4f}{a[2]:11.3f}{a[3]:8.3f}{a[4]:8.3f}")
