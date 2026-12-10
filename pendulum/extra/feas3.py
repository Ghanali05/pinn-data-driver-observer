import numpy as np, cvxpy as cp
g,b=9.81,0.5
C=np.array([[1.0,0.0]]);Dw=np.array([[1.0]]);n,p=2,1;I2=np.eye(n);H=np.array([[0.0],[1.0]]);E=np.array([[1.0,0.0]])
def sdp(Ac,ell,sigma,pmin,perf=1.0):
    P=cp.Variable((n,n),symmetric=True);R=cp.Variable((n,p));tr=cp.Variable();td=cp.Variable();g2=cp.Variable()
    M11=Ac.T@P+P@Ac-C.T@R.T-R@C
    Z=lambda a,b_:np.zeros((a,b_))
    Mr=cp.bmat([[M11+perf*I2+tr*ell**2*(E.T@E),-R@Dw,P,P@H],[(-R@Dw).T,-g2*np.eye(1),Z(1,n),Z(1,1)],
        [P,Z(n,1),-g2*I2,Z(n,1)],[(P@H).T,Z(1,1),Z(1,n),-tr*np.eye(1)]])
    Md=cp.bmat([[M11+2*sigma*P+td*ell**2*(E.T@E),P@H],[(P@H).T,-td*np.eye(1)]])
    cons=[Mr<<0,Md<<0,P>>pmin*I2,tr>=1e-6,td>=1e-6,g2>=1e-6]
    pr=cp.Problem(cp.Minimize(g2),cons);pr.solve(solver=cp.CLARABEL)
    if pr.status not in("optimal","optimal_inaccurate"): return pr.status,None
    return pr.status,dict(gamma=float(np.sqrt(g2.value)),tau_r=float(tr.value),tau_d=float(td.value),L=np.linalg.solve(P.value,R.value).ravel(),Peig=np.linalg.eigvalsh(P.value))
cases={"global A0, sector[-g,g]":(np.array([[0,1],[0,-b]]),g),
       "|x1|<=1.0 rad, centred":(np.array([[0,1],[0.5*(np.cos(1.0)+1)*g,-b]]),0.5*(1-np.cos(1.0))*g),
       "|x1|<=0.8 rad, centred":(np.array([[0,1],[0.5*(np.cos(0.8)+1)*g,-b]]),0.5*(1-np.cos(0.8))*g),
       "|x1|<=0.5 rad, centred":(np.array([[0,1],[0.5*(np.cos(0.5)+1)*g,-b]]),0.5*(1-np.cos(0.5))*g)}
for name,(Ac,ell) in cases.items():
    for sigma in (1.0,2.0):
        for pmin in (1e-3,0.0396):
            st,r=sdp(Ac,ell,sigma,pmin)
            print(f"{name:26s} ell={ell:5.2f} sigma={sigma} pmin={pmin:<6} {st:20s}", "" if r is None else f"gamma*={r['gamma']:.3f} tau_r={r['tau_r']:.2f} tau_d={r['tau_d']:.2f} L*={r['L'].round(1)} eigP={r['Peig'].round(3)}")
