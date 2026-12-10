import sys, time, json, numpy as np, torch
from System4 import (A,B,C,D_w,n,p,P0,L0,R0,SIGMA,GAMMA,lmi_matrix_robust,lmi_matrix_decay,simulate_true,u_input)
from Network4 import PINNObserver
from Loss4 import compute_total_loss
torch.set_num_threads(1)
At=torch.tensor(A,dtype=torch.float32);Bt=torch.tensor(B,dtype=torch.float32)
Ct=torch.tensor(C,dtype=torch.float32);Dwt=torch.tensor(D_w,dtype=torch.float32)
X0_TRUE=np.array([2.0,-1.0]);X0_HAT=np.array([0.0,0.0])

class LDirect(PINNObserver):
    """NN2 outputs L directly (L = L0 + MLP); R := P L is derived."""
    def __init__(s,*a,L0=None,**k):
        super().__init__(*a,**k); s.register_buffer("L0",torch.tensor(L0,dtype=torch.float32))
    def L(s,t,r):
        raw=s.R_head(torch.cat([s._t_norm(t),r],1)).view(-1,s.n,s.p); return s.L0.unsqueeze(0)+raw
    def R(s,t,r):
        return torch.einsum("nm,Nmp->Nnp",s.P(),s.L(t,r))

def run(tag,w,variant="R",epochs=1500,lbfgs=int(__import__("os").environ.get("LBFGS","100")),seed=0,noise=0.0):
    torch.manual_seed(seed);np.random.seed(seed);t0=time.time()
    t_np,x_np,y_np,u_np=simulate_true(x0=X0_TRUE,t_end=20.0)
    rng=np.random.default_rng(1000+seed)
    y_clean=y_np.copy(); y_np=y_np+noise*rng.standard_normal(y_np.shape)
    t_dat=torch.tensor(t_np.reshape(-1,1),dtype=torch.float32);y_dat=torch.tensor(y_np.T,dtype=torch.float32)
    x0d=torch.tensor(np.tile(X0_HAT,(len(t_np),1)),dtype=torch.float32)
    tc=np.sort(np.random.uniform(0,20,500));yc=(np.interp(tc,t_np,y_clean[0])+noise*rng.standard_normal(500)).reshape(-1,1)
    uc=np.stack([u_input(ti) for ti in tc],0)
    t_col=torch.tensor(tc.reshape(-1,1),dtype=torch.float32,requires_grad=True)
    y_col=torch.tensor(yc,dtype=torch.float32);u_col=torch.tensor(uc,dtype=torch.float32)
    x0c=torch.tensor(np.tile(X0_HAT,(500,1)),dtype=torch.float32)
    net=PINNObserver(n,p,P0,R0,t_end=20.0) if variant=="R" else LDirect(n,p,P0,R0,t_end=20.0,L0=L0)
    other=[q for q in net.parameters() if q is not net.chol_raw]
    o1=torch.optim.Adam(other,lr=1e-3);o2=torch.optim.Adam([net.chol_raw],lr=5e-3)
    def losses():
        return compute_total_loss(net,t_col,x0c,y_col,u_col,t_dat,x0d,y_dat,At,Bt,Ct,Dwt,SIGMA,GAMMA,
            w_robust=w[0],w_decay=w[1],w_res=w[2],w_data=w[3],use_res=True,delta=0.1)
    for ep in range(epochs):
        o1.zero_grad();o2.zero_grad();tot,_=losses();tot.backward();o1.step();o2.step()
    o3=torch.optim.LBFGS([q for q in net.parameters()],lr=1.0,max_iter=lbfgs,history_size=50,line_search_fn="strong_wolfe")
    def cl():
        o3.zero_grad();tt,_=losses();tt.backward();return tt
    o3.step(cl)
    tot,parts=losses()
    with torch.no_grad():
        P_f=net.P().numpy();r_f=y_col-net.x_hat(t_col,x0c)@Ct.T;R_f=net.R(t_col,r_f).numpy()
        xd=net.x_hat(t_dat,x0d).numpy()
    wr=max(np.linalg.eigvalsh(lmi_matrix_robust(P_f,R_f[i],GAMMA))[-1] for i in range(len(R_f)))
    wd=max(np.linalg.eigvalsh(lmi_matrix_decay(P_f,R_f[i]))[-1] for i in range(len(R_f)))
    xt=x_np.T;err=xt-xd;rm=np.sqrt((err**2).mean(0))
    m=t_np>2
    c2=np.corrcoef(xt[m,1],xd[m,1])[0,1];ar=xd[m,1].std()/xt[m,1].std()
    # Lipschitz-ish: gain variation
    with torch.no_grad(): Lg=net.L(t_col,r_f).numpy().reshape(500,-1)
    res=dict(tag=tag,seed=seed,noise=noise,eps_res=float(np.sqrt(parts['res'])),rmse1=float(rm[0]),rmse2=float(rm[1]),
        m_rob=float(wr),m_dec=float(wd),corr2=float(c2),amp2=float(ar),
        L_mean=Lg.mean(0).round(3).tolist(),L_std=Lg.std(0).round(4).tolist(),
        Pmin=float(np.linalg.eigvalsh(P_f)[0]),Pmax=float(np.linalg.eigvalsh(P_f)[-1]),sec=round(time.time()-t0))
    print(json.dumps(res),flush=True)
    open("results.jsonl","a").write(json.dumps(res)+"\n")
CFG={"base":((100,100,1,1),"R"),"Ldirect":((100,100,1,1),"L"),
     "no_data":((100,100,1,0),"R"),"no_robust":((0,100,1,1),"R"),"no_decay":((100,0,1,1),"R"),
     "rob50":((50,100,1,1),"R")}
if __name__=="__main__":
    k=sys.argv[1];e=int(sys.argv[2]);sd=int(sys.argv[3]);nz=float(sys.argv[4])
    if k=="grid":
        wc=float(sys.argv[5]);wr=float(sys.argv[6]);run(f"grid_c{wc:g}_r{wr:g}",(wc,wc,wr,1.0),"R",epochs=e,seed=sd,noise=nz)
    else:
        w,v=CFG[k];run(k,w,v,epochs=e,seed=sd,noise=nz)
