import numpy as np, torch, matplotlib
matplotlib.use("Agg");import matplotlib.pyplot as plt
from simlib5 import *
import System5 as S
from Network5 import PendulumObserver
X0=np.array([0.8,-0.5]);t,x,yc,u=simulate_true(X0,20.0);rng=np.random.default_rng(0);y=yc[0]+NOISE_STD*rng.standard_normal(len(t))
T=lambda a:torch.tensor(a,dtype=torch.float32)
net=PendulumObserver(n,p,P0,R0,t_end=20.0,tau0=TAU_STAR);net.load_state_dict(torch.load("net5_gf1.3_0.pt"));net.eval()
with torch.no_grad(): xn=net.x_hat(T(t.reshape(-1,1)),T(np.tile([0.0,0.0],(len(t),1)))).numpy()
with torch.no_grad(): tg=torch.linspace(0,20,201).view(-1,1);Lg=net.L(tg,torch.zeros_like(tg)).squeeze(-1).numpy().mean(0).astype(float)
print("deployed gain Lbar =",Lg.round(2))
xo=sim_obs(Lg,np.array([y[0],0.0]),t,y,u);xe=sim_ekf(1e-3,np.zeros(2),t,y,u)
def win(xh):
    e=np.abs(x.T-xh)[:,1];return [round(e[t<=2].mean(),3),round(e[(t>2)&(t<=8)].mean(),3),round(e[t>8].mean(),3)]
print("training trajectory, |e2| windows [0-2, 2-8, >8]:  NN1 curve",win(xn)," deployed PINN gain (x_hat0=[y0,0])",win(xo)," EKF",win(xe))
print("NN1 x_hat(0) =",xn[0].round(3)," true x(0) =",x[:,0].round(3)," (x_hat0 identifier was [0,0])")
fig,ax=plt.subplots(2,1,figsize=(10,6),sharex=True)
for a,i,nm in ((ax[0],0,"x1 (angle, measured)"),(ax[1],1,"x2 (angular velocity, hidden)")):
    a.plot(t,x[i],"k",lw=1.6,label="true");a.plot(t,xn[:,i],"C0--",lw=1.1,label="NN1 trajectory");a.plot(t,xo[:,i],"C1",lw=1,label="deployed PINN gain, x_hat0=[y0,0]");a.plot(t,xe[:,i],"C2:",lw=1.2,label="EKF")
    a.set_ylabel(nm);a.grid(alpha=0.3)
ax[0].legend(ncol=4,fontsize=8);ax[1].set_xlabel("t [s]");fig.suptitle("Pendulum, training trajectory (seed 0, gamma=1.3 gamma*)");fig.tight_layout();fig.savefig("diag_nn1_vs_true.png",dpi=130)
