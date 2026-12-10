"""lgain_exp.py -- multi_exp.py with a switch PARAM=R (NN2 outputs R, as in the paper) or PARAM=L (NN2 outputs L, R = P L).
Same data, seeds, weights and budget. Margins are logged every 250 epochs. Usage: PARAM=L TAG=Lparam NC=400 python lgain_exp.py 1 <seed> 6000 500"""
import sys, json, time, numpy as np, torch
from System4 import (A,B,C,D_w,n,p,P0,R0,SIGMA,GAMMA,lmi_matrix_robust,lmi_matrix_decay,simulate_true,u_input)
from Network4 import PINNObserver
from network_lgain import PINNObserverL
from System4 import L0
from Loss4 import compute_total_loss
torch.set_num_threads(1)
import os
W_RES=float(sys.argv[1]);SEED=int(sys.argv[2]);EP=int(sys.argv[3]);LB=int(sys.argv[4])
NOISE=float(os.environ.get("NOISE","0.05"));NC=int(os.environ.get("NC","150"));HX=int(os.environ.get("HX","32"));LX=int(os.environ.get("LX","3"));TAG=os.environ.get("TAG","multi");PARAM=os.environ.get("PARAM","R");COLD=int(os.environ.get("COLD","0"));EARLY=float(os.environ.get("EARLY","0"))
K=6;T_END=20.0
torch.manual_seed(SEED);np.random.seed(SEED);rng=np.random.default_rng(SEED)
At=torch.tensor(A,dtype=torch.float32);Bt=torch.tensor(B,dtype=torch.float32)
Ct=torch.tensor(C,dtype=torch.float32);Dwt=torch.tensor(D_w,dtype=torch.float32)
tc,yc,idc,uc,td,yd,idd,full,xh0s=[],[],[],[],[],[],[],[],[]
for k in range(K):
    x0=np.array([2.0,-1.0])+rng.normal(0,1.2,2);xh0=x0+rng.normal(0,0.6,2);xh0s.append(xh0)
    t_np,x_np,y_np,u_np=simulate_true(x0=x0,t_end=T_END);full.append((t_np,x_np))
    ne=int(EARLY*NC);t_c=np.sort(np.concatenate([rng.uniform(0,3.0,ne),rng.uniform(0,T_END,NC-ne)]));tc.append(t_c.reshape(-1,1));yc.append((np.interp(t_c,t_np,y_np[0])+NOISE*rng.standard_normal(NC)).reshape(-1,1))
    uc.append(np.stack([u_input(ti) for ti in t_c],0));idc.append(np.tile(xh0,(NC,1)))
    ix=np.linspace(0,len(t_np)-1,200).astype(int);td.append(t_np[ix].reshape(-1,1));yd.append((y_np[0][ix]+NOISE*rng.standard_normal(len(ix))).reshape(-1,1));idd.append(np.tile(xh0,(200,1)))
T=lambda a,**k:torch.tensor(np.vstack(a),dtype=torch.float32,**k)
t_col=T(tc,requires_grad=True);y_col=T(yc);x0c=T(idc);u_col=T(uc);t_dat=T(td);y_dat=T(yd);x0d=T(idd)
P0i,R0i=(np.eye(n),np.zeros((n,p))) if COLD else (P0,R0)
net=PINNObserver(n,p,P0i,R0i,t_end=T_END,hidden_x=HX,layers_x=LX) if PARAM=='R' else PINNObserverL(n,p,P0,R0,L0,t_end=T_END,hidden_x=HX,layers_x=LX)
# --- optional: resample collocation times every RESAMPLE epochs from a FIXED noisy measurement record ---
RES_EVERY=int(os.environ.get("RESAMPLE","0"));NRES=int(os.environ.get("NRES","400"))
if RES_EVERY>0:
    rrng=np.random.default_rng(5000+SEED);records=[]
    for k in range(K):
        t_r,x_r=full[k];records.append((t_r,(C@x_r)[0]+NOISE*rrng.standard_normal(len(t_r))))
    def resample():
        ts,ys,us,ids=[],[],[],[]
        for k in range(K):
            t_r,y_r=records[k];t_c=np.sort(rrng.uniform(0,T_END,NRES))
            ts.append(t_c.reshape(-1,1));ys.append(np.interp(t_c,t_r,y_r).reshape(-1,1))
            us.append(np.stack([u_input(ti) for ti in t_c],0));ids.append(np.tile(xh0s[k],(NRES,1)))
        return T(ts,requires_grad=True),T(ys),T(ids),T(us)
def losses(): return compute_total_loss(net,t_col,x0c,y_col,u_col,t_dat,x0d,y_dat,At,Bt,Ct,Dwt,SIGMA,GAMMA,
    w_robust=100.,w_decay=100.,w_res=W_RES,w_data=1.,use_res=True,delta=0.1)
o1=torch.optim.Adam([q for q in net.parameters() if q is not net.chol_raw],lr=1e-3);o2=torch.optim.Adam([net.chol_raw],lr=5e-3)
t0=time.time();LOG=[]
for e in range(EP):
    if RES_EVERY>0 and e%RES_EVERY==0: t_col,y_col,x0c,u_col=resample()
    o1.zero_grad();o2.zero_grad();tot,pp=losses();tot.backward();o1.step();o2.step()
    if e%250==0 or e==EP-1: LOG.append([e,pp['margin_robust'],pp['margin_decay'],pp['res'],pp['data']])
o3=torch.optim.LBFGS(list(net.parameters()),lr=1.0,max_iter=LB,history_size=50,line_search_fn="strong_wolfe")
def cl(): o3.zero_grad();tt,_=losses();tt.backward();return tt
o3.step(cl)
tot,parts=losses()
torch.save(net.state_dict(),f'net_{TAG}_{SEED}.pt')
with torch.no_grad():
    P_f=net.P().numpy();r_f=y_col-net.x_hat(t_col,x0c)@Ct.T;R_f=net.R(t_col,r_f).numpy()
wr=max(np.linalg.eigvalsh(lmi_matrix_robust(P_f,R_f[i],GAMMA))[-1] for i in range(len(R_f)))
wd=max(np.linalg.eigvalsh(lmi_matrix_decay(P_f,R_f[i]))[-1] for i in range(len(R_f)))
rm=[];c2=[];win=[]
for k in range(K):
    t_np,x_np=full[k]
    with torch.no_grad(): xh=net.x_hat(torch.tensor(t_np.reshape(-1,1),dtype=torch.float32),torch.tensor(np.tile(xh0s[k],(len(t_np),1)),dtype=torch.float32)).numpy()
    rm.append(np.sqrt(((x_np.T-xh)**2).mean(0)));e2=np.abs(x_np[1]-xh[:,1]);win.append([e2[t_np<=2].mean(),e2[(t_np>2)&(t_np<=8)].mean(),e2[t_np>8].mean()]);m=t_np>2;c2.append(np.corrcoef(x_np[1][m],xh[m,1])[0,1])
rm=np.array(rm)
win=np.array(win);xs=[float(np.linalg.norm(a)) for a in xh0s]
res=dict(cold=COLD,param=PARAM,log=LOG,tag=f"{TAG}_wres{W_RES:g}",noise=NOISE,NC=NC,EARLY=EARLY,resample=RES_EVERY,nres=NRES,HX=HX,LX=LX,EP=EP,win_mean=win.mean(0).round(4).tolist(),per_traj_rmse2=rm[:,1].round(3).tolist(),per_traj_xhat0=[a.round(2).tolist() for a in xh0s],seed=SEED,eps_res=float(np.sqrt(parts['res'])),rmse1=float(rm[:,0].mean()),rmse2=float(rm[:,1].mean()),
  worst_rmse2=float(rm[:,1].max()),m_rob=float(wr),m_dec=float(wd),corr2_min=float(min(c2)),sec=round(time.time()-t0))
print(json.dumps(res),flush=True);open("results_lgain.jsonl","a").write(json.dumps(res)+"\n")
