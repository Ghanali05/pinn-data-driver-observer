import numpy as np
from scipy.integrate import solve_ivp
from System4 import A,B,C,D_w,n,p,L0,SIGMA,GAMMA,simulate_true,u_input,_L_sdp_opt
NOISE=0.05;K=6;T_END=20.0
Lsdp=np.array(_L_sdp_opt).reshape(2,1);L0c=np.array(L0).reshape(2,1)
def obs_err(x0,xh0,t_np,y_noisy,L):
    def f(t,xh):
        y=np.interp(t,t_np,y_noisy)
        return A@xh+B@u_input(t)+L.ravel()*(y-(C@xh)[0])
    s=solve_ivp(f,(t_np[0],t_np[-1]),xh0,t_eval=t_np,rtol=1e-6,atol=1e-8)
    return s.y
for NC in (400,150):
  for name,L in [("L0 (pole placement)",L0c),("L* (SDP)",Lsdp)]:
      W=[];R2=[]
      for SEED in (0,1,2):
          rng=np.random.default_rng(SEED)
          for k in range(K):
              x0=np.array([2.0,-1.0])+rng.normal(0,1.2,2);xh0=x0+rng.normal(0,0.6,2)
              t_np,x_np,y_np,u_np=simulate_true(x0=x0,t_end=T_END)
              rng.uniform(0,T_END,NC);rng.standard_normal(NC)   # keep the rng stream identical to multi_exp.py
              yn=y_np[0]+NOISE*np.random.default_rng(100+SEED*10+k).standard_normal(len(t_np))
              xh=obs_err(x0,xh0,t_np,yn,L)
              e2=np.abs(x_np[1]-xh[1]);W.append([e2[t_np<=2].mean(),e2[(t_np>2)&(t_np<=8)].mean(),e2[t_np>8].mean()])
              R2.append(np.sqrt(((x_np[1]-xh[1])**2).mean()))
      W=np.array(W);print(f"NC={NC} {name:22s} rmse2(mean over 18 traj)={np.mean(R2):.3f}  |e2| windows [0-2,2-8,8-20] = {W.mean(0).round(3)}")
