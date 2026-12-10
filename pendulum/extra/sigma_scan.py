import numpy as np
from simlib5 import *
import System5 as S
trajs=make_trajs()
print(f"{'sigma':>5s}{'gamma*':>8s}{'L*':>18s}{'slow pole':>10s}{'RMSE x2':>9s}{'0-2s':>7s}{'2-8s':>7s}{'>8s':>7s}")
for sg in (2.0,4.0,6.0,8.0,10.0,14.0):
    try: gam,tr,td,P,R,L=S.compute_optimal_gamma(sg,S.P0)
    except AssertionError as e: print(sg,"infeasible");continue
    Lg=L.ravel();ev=np.linalg.eigvals(S.A0-L@S.C)
    st=np.mean([stats(t,xt,sim_obs(Lg,np.zeros(2),t,yn,u)) for t,xt,yn,u in trajs],0)
    print(f"{sg:5.1f}{gam:8.3f}{str(Lg.round(1)):>18s}{np.max(ev.real):10.2f}{st[1]:9.4f}{st[2]:7.3f}{st[3]:7.3f}{st[4]:7.3f}")
