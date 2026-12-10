import sys, json, numpy as np, torch
from System4 import (A,B,C,D_w,n,p,P0,R0,L0,SIGMA,GAMMA,GAMMA_STAR,lmi_matrix,gamma_l2,simulate_true,u_input,_L_sdp_opt)
from Network4 import PINNObserver
torch.set_num_threads(1)
NOISE=0.05;T_END=20.0;DT=0.01;NTR=20
Ct=torch.tensor(C,dtype=torch.float32)
L0c=np.array(L0).reshape(2);Lsdp=np.array(_L_sdp_opt).reshape(2)
Bv=B.reshape(2,-1)
def run_obs(gain_fn,x0hat,tt,yn,ut):
    x=x0hat.copy();out=np.zeros((len(tt),2));out[0]=x
    def f(t,x,y,u):
        return A@x+(B@u).ravel()+gain_fn(t,y-(C@x)[0])*(y-(C@x)[0])
    for i in range(len(tt)-1):
        y=yn[i];u=ut[i];h=DT
        # zero-order-hold input and measurement over the step, RK4
        k1=f(tt[i],x,y,u);k2=f(tt[i],x+h/2*k1,y,u);k3=f(tt[i],x+h/2*k2,y,u);k4=f(tt[i],x+h*k3,y,u)
        x=x+h/6*(k1+2*k2+2*k3+k4);out[i+1]=x
    return out
res={}
for SEED in (0,1,2):
    net=PINNObserver(n,p,P0,R0,t_end=T_END,hidden_x=32,layers_x=3);net.load_state_dict(torch.load(f"net_{__import__('os').environ.get('TAG','nc400')}_{SEED}.pt"));net.eval()
    P=net.P().detach().numpy()
    with torch.no_grad():
        tg=torch.linspace(0,T_END,201).view(-1,1);Lc=net.L(tg,torch.zeros_like(tg)).squeeze(-1).numpy().mean(0)
    def gain_nn(t,r):
        with torch.no_grad():
            tt=torch.tensor([[t]],dtype=torch.float32);rr=torch.tensor([[r]],dtype=torch.float32)
            return net.L(tt,rr).squeeze().numpy()
    worst=[-1e9,-1e9]
    rng=np.random.default_rng(999)
    methods={"classical L0":lambda t,r:L0c,"classical L*":lambda t,r:Lsdp,"PINN const L":lambda t,r:Lc,"PINN online L(t,r)":gain_nn}
    store={m:[] for m in methods}
    for k in range(NTR):
        x0=np.array([2.0,-1.0])+rng.normal(0,1.2,2);xh0=x0+rng.normal(0,0.6,2)
        t_np,x_np,y_np,u_np=simulate_true(x0=x0,t_end=T_END)
        tt=t_np;yn=y_np[0]+NOISE*rng.standard_normal(len(tt));ut=[u_input(t) for t in tt]
        for m,g in methods.items():
            xh=run_obs(g,xh0,tt,yn,ut);e=x_np.T-xh
            e2=np.abs(e[:,1]);store[m].append([np.sqrt((e**2).mean(0))[0],np.sqrt((e**2).mean(0))[1],e2[tt<=2].mean(),e2[(tt>2)&(tt<=8)].mean(),e2[tt>8].mean()])
    # certificate check at the deployed gain (const L): R = P L
    Rc=P@Lc.reshape(2,1)
    wr=np.linalg.eigvalsh(lmi_matrix(P,Rc,GAMMA,SIGMA))[-1]
    for m in methods: res.setdefault(m,[]).append(np.mean(store[m],axis=0))
    print(f"seed {SEED}: L_const={Lc.round(3)}  P eig={np.linalg.eigvalsh(P).round(3)}  lambda_max(M) at (P, P*Lc) = {wr:+.3f}",flush=True)
print(f"\nUNSEEN trajectories, sigma=0.05, 3 networks x {NTR} trajectories  (mean over networks)")
print(f"{'method':22s}{'RMSE x1':>9s}{'RMSE x2':>9s}{'|e2| 0-2s':>11s}{'2-8s':>8s}{'>8s':>8s}")
for m,v in res.items():
    a=np.mean(v,axis=0);sd=np.std([x[1] for x in v])
    print(f"{m:22s}{a[0]:9.4f}{a[1]:9.4f}{a[2]:11.3f}{a[3]:8.3f}{a[4]:8.3f}   (rmse2 net-to-net std {sd:.4f})")
json.dump({m:[list(map(float,x)) for x in v] for m,v in res.items()},open("heldout_results.json","w"))
