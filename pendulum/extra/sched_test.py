import numpy as np
from simlib5 import *
import System5 as S
trajs=make_trajs()
Ll=np.array([24.64,60.35])   # PINN gf1.15 seed0 gain, the 'late' gain
print(f"{'schedule (L_fast = k * L_late)':32s}{'RMSE x2':>9s}{'0-2s':>7s}{'2-8s':>7s}{'>8s':>7s}")
for k,T in [(1,1),(3,0.3),(10,0.2),(10,0.5),(30,0.1),(30,0.3),(100,0.1)]:
    G=lambda t,k=k,T=T:Ll+(k-1)*Ll*np.exp(-t/T)
    st=np.mean([stats(t,xt,sim_obs(G,np.array([yn[0],0.0]),t,yn,u)) for t,xt,yn,u in trajs],0)
    print(f"k={k:<4d} T={T:<4}{'':20s}{st[1]:9.4f}{st[2]:7.3f}{st[3]:7.3f}{st[4]:7.3f}")
