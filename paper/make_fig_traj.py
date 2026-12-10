import sys, numpy as np, torch, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
sys.path[:0]=["../lti","../pendulum"]
import System4 as S4
from Network4 import PINNObserver
import System5 as S5
from simlib5 import make_trajs, sim_obs, sim_ekf, stats
torch.set_num_threads(1)
TRUE_C,L0_C,LS_C,PINN_C,EKF_C="tab:blue","tab:green","tab:purple","tab:orange","tab:brown"  # same palette as the training dashboards

# ---------- LTI: first unseen trajectory of the held-out test (rng 999) ----------
rng=np.random.default_rng(999)
x0=np.array([2.0,-1.0])+rng.normal(0,1.2,2); xh0=x0+rng.normal(0,0.6,2)
t,x,yc,u=S4.simulate_true(x0=x0,t_end=20.0); xt=x.T; yn=yc[0]+0.05*rng.standard_normal(len(t))
net=PINNObserver(S4.n,S4.p,S4.P0,S4.R0,t_end=20.0,hidden_x=32,layers_x=3)
net.load_state_dict(torch.load("../lti/net_nc400_0.pt")); net.eval()
with torch.no_grad():
    tg=torch.linspace(0,20,201).view(-1,1); Lbar=net.L(tg,torch.zeros_like(tg)).squeeze(-1).numpy().mean(0).astype(float)
def run_lti(L):
    A,B,C=S4.A,S4.B,S4.C; L=np.asarray(L,float).reshape(2); h=0.01; xs=xh0.copy(); out=np.zeros((len(t),2)); out[0]=xs
    f=lambda xx,y: A@xx+(B@np.array([2.0])).ravel()+L*(y-xx[0])
    for i in range(len(t)-1):
        y=yn[i]; k1=f(xs,y);k2=f(xs+h/2*k1,y);k3=f(xs+h/2*k2,y);k4=f(xs+h*k3,y); xs=xs+h/6*(k1+2*k2+2*k3+k4); out[i+1]=xs
    return out
obs={r"classical $L_0$":(S4.L0.ravel(),L0_C,"--"),r"classical $L^\star$":(np.array(S4._L_sdp_opt).ravel(),LS_C,"-."),r"PINN $\bar{L}$":(Lbar,PINN_C,"-")}
est={k:run_lti(v[0]) for k,v in obs.items()}
def panel(fig_name,title,t,xt,yn,est,obs,name1,name2,ylim_e=None):
    # same look as the training dashboards: default matplotlib, grid alpha 0.3, suptitle, panel titles
    fig,ax=plt.subplots(1,3,figsize=(15,4.2))
    pass  # no figure title in the paper; the caption describes the figure
    ax[0].plot(t[::4],yn[::4],".",ms=2,color="lightgray",label="y noisy",zorder=1)
    ax[0].plot(t,xt[:,0],color=TRUE_C,lw=2,label="true",zorder=3)
    ax[1].plot(t,xt[:,1],color=TRUE_C,lw=2,label="true")
    for k,(L,c,l) in obs.items():
        ax[0].plot(t,est[k][:,0],color=c,ls=l,lw=1.4,label=k,zorder=2)
        ax[1].plot(t,est[k][:,1],color=c,ls=l,lw=1.4,label=k)
        ax[2].semilogy(t,np.abs(xt[:,1]-est[k][:,1])+1e-6,color=c,ls=l,lw=1.4,label=k)
    ax[0].set_title(name1+" (MEASURED, noisy)"); ax[1].set_title(name2+" (HIDDEN)"); ax[2].set_title(r"velocity error $|x_2-\hat{x}_2|$")
    if ylim_e: ax[2].set_ylim(*ylim_e)
    for a in ax: a.grid(alpha=0.3); a.set_xlabel("t [s]")
    h,l=ax[0].get_legend_handles_labels(); h2,l2=ax[1].get_legend_handles_labels()
    keep=dict(zip(l2,h2)); keep.update({k:v for k,v in zip(l,h) if k=="y noisy"})
    fig.legend(list(keep.values()),list(keep.keys()),loc="lower center",ncol=len(keep),fontsize=9,frameon=False)
    fig.tight_layout(rect=(0,0.07,1,1)); import os; os.makedirs("Plots",exist_ok=True); fig.savefig("Plots/"+fig_name+".pdf"); fig.savefig("Plots/"+fig_name+".png",dpi=150); plt.close(fig)
panel("fig_lti_traj","Deployed observers on an unseen trajectory -- damped harmonic oscillator (noise 0.05)",t,xt,yn,est,obs,"position","velocity",ylim_e=(1e-4,5))
print("LTI Lbar",Lbar, {k:float(np.sqrt(((xt-v)**2).mean(0))[1]) for k,v in est.items()})

# ---------- Pendulum: first unseen trajectory (make_trajs seed 777), xhat0=[y0,0] ----------
tr=make_trajs()[0]; tp,xp,ynp,up=tr
x0h=np.array([ynp[0],0.0])
from Network5 import PendulumObserver
pn=PendulumObserver(S5.n,S5.p,S5.P0,S5.R0,t_end=20.0,tau0=S5.TAU_STAR); pn.load_state_dict(torch.load("../pendulum/net5_gf1.3_0.pt")); pn.eval()
with torch.no_grad(): Lp=pn.L(tg,torch.zeros_like(tg)).squeeze(-1).numpy().mean(0).astype(float)
print("pendulum Lbar",Lp)
pobs={r"pole placement $L_0$":(S5.L0.ravel(),L0_C,"--"),r"SDP $L^\star$":(S5.L_SDP.ravel(),LS_C,"-."),r"PINN $\bar{L}$ ($1.3\gamma^\star$)":(Lp,PINN_C,"-")}
pest={k:sim_obs(v[0],x0h,tp,ynp,up) for k,v in pobs.items()}
ek=sim_ekf(1e-3,np.zeros(2),tp,ynp,up); pest["EKF"]=ek; pobs["EKF"]=(None,EKF_C,":")
panel("fig_pend_traj","Deployed observers on an unseen trajectory -- inverted pendulum (noise 0.02 rad, $\\hat{x}_0=[y_0,0]$)",tp,xp,ynp,pest,pobs,"angle","angular velocity",ylim_e=(1e-4,5))
print("PEND",{k:float(np.sqrt(((xp-v)**2).mean(0))[1]) for k,v in pest.items()})
