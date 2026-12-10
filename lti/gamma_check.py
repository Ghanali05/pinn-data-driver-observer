import numpy as np, torch, json
from scipy.linalg import expm
from System4 import (A,B,C,D_w,n,p,P0,R0,L0,SIGMA,GAMMA,GAMMA_STAR,lmi_matrix,gamma_l2,_L_sdp_opt,_P_sdp_opt)
from Network4 import PINNObserver
torch.set_num_threads(1)
Dw=D_w; I2=np.eye(2)
def gains():
    g={"classical L0":(L0.reshape(2,1),P0,GAMMA_STAR),"classical L*":(np.array(_L_sdp_opt).reshape(2,1),_P_sdp_opt,GAMMA_STAR)}
    for s in (0,1,2):
        net=PINNObserver(n,p,P0,R0,t_end=20.0,hidden_x=32,layers_x=3);net.load_state_dict(torch.load(f"net_nc400_{s}.pt"));net.eval()
        P=net.P().detach().numpy().astype(float)
        with torch.no_grad():
            tg=torch.linspace(0,20,201).view(-1,1);Lc=net.L(tg,torch.zeros_like(tg)).squeeze(-1).numpy().mean(0).astype(float).reshape(2,1)
        g[f"PINN const L (seed {s})"]=(Lc,P,GAMMA)
    return g
def hinf(L,w=np.logspace(-3,3,6000)):
    Acl=A-L@C;Bw=-L@Dw
    gw=[];gs=[]
    for x in w:
        M=np.linalg.inv(1j*x*I2-Acl)
        Gw=M@Bw;Ge=-M
        gw.append(np.linalg.norm(Gw,2));gs.append(np.linalg.norm(np.hstack([Gw,Ge]),2))
    gw=np.array(gw);gs=np.array(gs)
    return gw.max(),w[gw.argmax()],gs.max()
def simulate(L,e0,w,dt):
    Acl=A-L@C;Bw=-L@Dw
    # exact ZOH discretisation
    Mx=np.zeros((3,3));Mx[:2,:2]=Acl*dt;Mx[:2,2:3]=Bw*dt
    E=expm(Mx);Ad=E[:2,:2];Bd=E[:2,2:3]
    e=np.zeros((len(w)+1,2));e[0]=e0
    for k in range(len(w)): e[k+1]=Ad@e[k]+(Bd*w[k]).ravel()
    return np.trapezoid((e**2).sum(1),dx=dt)
rng=np.random.default_rng(7)
dt=0.0025;T=20.0;NSUB=4;N=int(T/dt)
out={}
print(f"gamma* (SDP) = {GAMMA_STAR:.4f}   gamma used in training = {GAMMA:.4f}\n")
for name,(L,P,gam) in gains().items():
    R=P@L
    lr=np.linalg.eigvalsh(lmi_matrix(P,R,gam,SIGMA))[-1];gl2=gamma_l2(P,gam,SIGMA)
    hw,wpk,hs=hinf(L)
    # time domain, e0=0, noise std 0.05 held over 0.01 (as in the held-out test)
    ratios=[];ineq=[]
    for _ in range(200):
        w=np.repeat(0.05*rng.standard_normal(N//NSUB),NSUB)
        Ew=np.trapezoid(w**2,dx=dt)
        ratios.append(np.sqrt(simulate(L,np.zeros(2),w,dt)/Ew))
        e0=rng.normal(0,1.2,2)*0.6
        lhs=simulate(L,e0,w,dt);rhs=(e0@P@e0+gam**2*Ew)/(2*SIGMA*np.linalg.eigvalsh(P)[0])
        ineq.append(lhs/rhs)
    # worst case: sinusoid at the peak frequency, long horizon
    Tl=400.0;tl=np.arange(int(Tl/dt))*dt;ws=np.sin(wpk*tl)
    r_sin=np.sqrt(simulate(L,np.zeros(2),ws,dt)/np.trapezoid(ws**2,dx=dt))
    out[name]=dict(L=L.ravel().round(3).tolist(),lmax_M=float(lr),gamma_l2=float(gl2),gamma_used=float(gam),Hinf_w=float(hw),w_peak=float(wpk),Hinf_stacked=float(hs),
        ratio_noise_mean=float(np.mean(ratios)),ratio_noise_max=float(np.max(ratios)),ratio_sine=float(r_sin),ineq_max=float(np.max(ineq)))
    o=out[name]
    print(f"{name:26s} L={o['L']}  lambda_max(M)={lr:+.3f}  certified gain gamma_L2={gl2:.3f}")
    print(f"   exact Hinf  w->e: {hw:.3f} (peak at {wpk:.2f} rad/s)   [w,eps]->e: {hs:.3f}")
    print(f"   time domain e0=0:  noise 0.05 mean ratio {o['ratio_noise_mean']:.3f}, max {o['ratio_noise_max']:.3f};  worst-case sine {r_sin:.3f}")
    print(f"   bound  int|e|^2 / ((V(0)+g^2 int|w|^2)/(2 sigma lambda_min(P))):  max over 200 runs = {o['ineq_max']:.3f}  (must be <=1)\n")
json.dump(out,open("gamma_check.json","w"),indent=1)
