"""Leak-free 80/20 split, noisy single trajectory (sigma=0.05).
Measurements exist ONLY at the training times: the y used inside L_res and the innovation
(collocation y) is built from TRAIN samples only. Test samples are never touched in training.
mode: random = random 80/20 split of the 2001 samples; block = hold out the window t in [10,14] s; all = no split (reference)."""
import sys, json, numpy as np, torch
from System4 import (A,B,C,D_w,n,p,P0,R0,SIGMA,GAMMA,lmi_matrix,gamma_l2,simulate_true,u_input)
from Network4 import PINNObserver
from Loss4 import compute_total_loss
torch.set_num_threads(1)
SEED=int(sys.argv[1]);MODE=sys.argv[2];EP=int(sys.argv[3]);LB=int(sys.argv[4]);NOISE=0.05
torch.manual_seed(SEED);np.random.seed(SEED);rng=np.random.default_rng(SEED)
At=torch.tensor(A,dtype=torch.float32);Bt=torch.tensor(B,dtype=torch.float32)
Ct=torch.tensor(C,dtype=torch.float32);Dwt=torch.tensor(D_w,dtype=torch.float32)
X0_TRUE=np.array([2.0,-1.0]);X0_HAT=np.array([0.0,0.0])
t_np,x_np,y_np,u_np=simulate_true(x0=X0_TRUE,t_end=20.0);N=len(t_np)
y_meas=y_np[0]+NOISE*rng.standard_normal(N)                       # the only measurement record
if MODE=="random":
    perm=rng.permutation(N);tr=np.sort(perm[:int(0.8*N)]);te=np.sort(perm[int(0.8*N):])
elif MODE=="block":
    te=np.where((t_np>=10.0)&(t_np<14.0))[0];tr=np.setdiff1d(np.arange(N),te)
else:
    tr=np.arange(N);te=np.array([],dtype=int)
T=lambda a,**k:torch.tensor(a,dtype=torch.float32,**k)
t_c=np.sort(rng.uniform(0,20,500))
y_c=np.interp(t_c,t_np[tr],y_meas[tr]).reshape(-1,1)               # <-- built from TRAIN samples only (no leak)
u_c=np.stack([u_input(ti) for ti in t_c],0)
t_col=T(t_c.reshape(-1,1),requires_grad=True);y_col=T(y_c);u_col=T(u_c);x0c=T(np.tile(X0_HAT,(500,1)))
net=PINNObserver(n,p,P0,R0,t_end=20.0)
def losses(): return compute_total_loss(net,t_col,x0c,y_col,u_col,At,Bt,Ct,Dwt,SIGMA,GAMMA,
    w_cert=100.,w_res=1.,use_res=True,delta=0.1)
o1=torch.optim.Adam([q for q in net.parameters() if q is not net.chol_raw],lr=1e-3);o2=torch.optim.Adam([net.chol_raw],lr=5e-3)
for e in range(EP):
    o1.zero_grad();o2.zero_grad();tot,_=losses();tot.backward();o1.step();o2.step()
o3=torch.optim.LBFGS(list(net.parameters()),lr=1.0,max_iter=LB,history_size=50,line_search_fn="strong_wolfe")
def cl(): o3.zero_grad();tt,_=losses();tt.backward();return tt
o3.step(cl)
tot,parts=losses()
with torch.no_grad():
    P_f=net.P().numpy();r_f=y_col-net.x_hat(t_col,x0c)@Ct.T;R_f=net.R(t_col,r_f).numpy()
    xh=net.x_hat(T(t_np.reshape(-1,1)),T(np.tile(X0_HAT,(N,1)))).numpy()
wm=max(np.linalg.eigvalsh(lmi_matrix(P_f,R_f[i],GAMMA,SIGMA))[-1] for i in range(len(R_f)))
err=x_np.T-xh;yres=y_meas-xh[:,0]
f=lambda a,idx:np.sqrt((a[idx]**2).mean(0)).round(4).tolist() if len(idx) else None
res=dict(seed=SEED,mode=MODE,EP=EP,rmse_x_train=f(err,tr),rmse_x_test=f(err,te),
         rmse_y_vs_noisy_train=float(np.sqrt((yres[tr]**2).mean())),rmse_y_vs_noisy_test=(float(np.sqrt((yres[te]**2).mean())) if len(te) else None),
         eps_res=float(np.sqrt(parts['res'])),worst_lmax_M=float(wm))
print(json.dumps(res),flush=True);open("results_split.jsonl","a").write(json.dumps(res)+"\n")
