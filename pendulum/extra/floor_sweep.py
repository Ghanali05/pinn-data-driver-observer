"""floor_sweep.py -- pendulum SDP re-implemented standalone (cvxpy + Clarabel): gamma* and L* against the floor on lambda_min(P), and gamma* against sigma.
Reproduces gamma* = 4.4992 at floor 0.0396, sigma = 2. Used in the pendulum mathematics notes (Word file)."""
import numpy as np, cvxpy as cp
g=9.81; b=0.5; ell=g; sig=2.0
A0=np.array([[0,1],[0,-b]]); H=np.array([[0],[1.]]); C=np.array([[1,0.]]); E=C.copy(); Dw=np.array([[1.]])
def solve(floor, sigma=sig):
    P=cp.Variable((2,2),symmetric=True); R=cp.Variable((2,1)); g2=cp.Variable(); tr=cp.Variable(); td=cp.Variable()
    Psi=A0.T@P+P@A0-C.T@R.T-R@C
    EtE=E.T@E
    top=Psi+np.eye(2)+tr*ell**2*EtE
    M=cp.bmat([[top,-R@Dw,-P,P@H],[(-R@Dw).T,-g2*np.eye(1),np.zeros((1,2)),np.zeros((1,1))],[-P,np.zeros((2,1)),-g2*np.eye(2),np.zeros((2,1))],[(P@H).T,np.zeros((1,1)),np.zeros((1,2)),-tr*np.eye(1)]])
    Md=cp.bmat([[Psi+2*sigma*P+td*ell**2*EtE,P@H],[(P@H).T,-td*np.eye(1)]])
    cons=[(M+M.T)/2<<0,(Md+Md.T)/2<<0,P>>floor*np.eye(2),tr>=1e-6,td>=1e-6]
    pr=cp.Problem(cp.Minimize(g2),cons); pr.solve(solver=cp.CLARABEL)
    return pr.status, (np.sqrt(g2.value) if g2.value is not None else None), np.linalg.solve(P.value,R.value).ravel() if P.value is not None else None, np.linalg.eigvalsh(P.value) if P.value is not None else None
for fl in [0.0396,0.1,0.02,0.01,0.001]:
    print("floor",fl, solve(fl))
print("no floor:", solve(1e-9))
for s in [0.5,1,2,3,4]:
    print("sigma",s, solve(0.0396,s)[:2])
