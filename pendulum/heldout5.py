import sys, json, numpy as np, torch
from System5 import *
from Network5 import PendulumObserver
torch.set_num_threads(1)
DT=0.01;NTR=20;T_END=20.0
def sim_obs(Lg,x0hat,tt,yn,ut):
    x=x0hat.copy();out=np.zeros((len(tt),2));out[0]=x
    f=lambda x,y,u:A0@x+f_nl(x)+(B*u).ravel()+Lg*(y-x[0])
    for i in range(len(tt)-1):
        y=yn[i];u=ut[i];h=DT
        k1=f(x,y,u);k2=f(x+h/2*k1,y,u);k3=f(x+h/2*k2,y,u);k4=f(x+h*k3,y,u);x=x+h/6*(k1+2*k2+2*k3+k4);out[i+1]=x
    return out
def sim_ekf(q2,x0hat,tt,yn,ut,r=NOISE_STD**2):
    x=x0hat.copy();Pc=np.eye(2)*1.0;out=np.zeros((len(tt),2));out[0]=x;Q=np.diag([1e-8,q2])
    for i in range(len(tt)-1):
        u=ut[i];h=DT
        # measurement update with y[i]
        S=Pc[0,0]+r;K=Pc[:,0]/S;x=x+K*(yn[i]-x[0]);Pc=Pc-np.outer(K,Pc[0,:]);Pc=0.5*(Pc+Pc.T)
        out[i]=x
        # predict (RK4 state, Euler covariance with Jacobian at x)
        f=lambda x:A0@x+f_nl(x)+(B*u).ravel()
        k1=f(x);k2=f(x+h/2*k1);k3=f(x+h/2*k2);k4=f(x+h*k3)
        Fj=A0+np.array([[0,0],[g*np.cos(x[0]),0]]);x=x+h/6*(k1+2*k2+2*k3+k4)
        Phi=np.eye(2)+Fj*h;Pc=Phi@Pc@Phi.T+Q*h
    out[-1]=x;return out
def stats(tt,xt,xh):
    e=xt-xh;e2=np.abs(e[:,1]);return [*np.sqrt((e**2).mean(0)),e2[tt<=2].mean(),e2[(tt>2)&(tt<=8)].mean(),e2[tt>8].mean()]
tags=sys.argv[1].split(",");seeds=[int(s) for s in sys.argv[2].split(",")]
rng=np.random.default_rng(777);trajs=[]
for k in range(NTR):
    x0=np.array([0.8,-0.5])+rng.normal(0,0.3,2);ph=rng.uniform(0,2*np.pi)
    t,x,yc,u=simulate_true(x0,T_END,phase=ph);trajs.append((t,x.T,yc[0]+NOISE_STD*rng.standard_normal(len(t)),u))
methods={"pole placement L0":L0.ravel(),"SDP L* (gamma-opt)":L_SDP.ravel()}
res={}
def run_gain(name,Lg):
    s=np.mean([stats(t,xt,sim_obs(Lg,np.zeros(2),t,yn,u)) for t,xt,yn,u in trajs],0);res.setdefault(name,[]).append(s)
for nm,Lg in methods.items(): run_gain(nm,Lg)
best=None
for q2 in (1e-3,1e-2,1e-1,1.0):
    s=np.mean([stats(t,xt,sim_ekf(q2,np.zeros(2),t,yn,u)) for t,xt,yn,u in trajs],0)
    if best is None or s[1]<best[1][1]: best=(q2,s)
res["EKF (best of 4 Q, tuned on test)"]=[best[1]];print("EKF best q2 =",best[0])
for tag in tags:
    for sd in seeds:
        net=PendulumObserver(n,p,P0,R0,t_end=20.0,tau0=TAU_STAR);net.load_state_dict(torch.load(f"net5_{tag}_{sd}.pt"));net.eval()
        with torch.no_grad():
            tg=torch.linspace(0,20,201).view(-1,1);Lc=net.L(tg,torch.zeros_like(tg)).squeeze(-1).numpy().mean(0);P=net.P().numpy()
            tau=float(net.tau())
        gam=GAMMA_STAR*float(__import__('re').search(r'gf([0-9.]+)',tag).group(1))
        R=P@Lc.reshape(2,1)
        wr=np.linalg.eigvalsh(lmi_matrix(P,R,gam,tau))[-1]
        print(f"{tag} seed {sd}: deployed L={Lc.round(2)} lambda_max(M) at (P,PL) = {wr:+.3f}, gamma_L2 = {gamma_l2(P,gam):.3f}")
        run_gain(f"PINN gain [{tag}]",Lc)
print(f"\nUNSEEN pendulum trajectories ({NTR}), sigma={NOISE_STD}, x0_hat=[0,0]")
print(f"{'method':36s}{'RMSE x1':>9s}{'RMSE x2':>9s}{'|e2| 0-2s':>11s}{'2-8s':>8s}{'>8s':>8s}")
for k,v in res.items():
    a=np.mean(v,axis=0);print(f"{k:36s}{a[0]:9.4f}{a[1]:9.4f}{a[2]:11.3f}{a[3]:8.3f}{a[4]:8.3f}")
json.dump({k:[list(map(float,x)) for x in v] for k,v in res.items()},open("heldout5_results.json","w"))
