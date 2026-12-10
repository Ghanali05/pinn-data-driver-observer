import numpy as np
from System5 import *
DT=0.01;NTR=20;T_END=20.0
def make_trajs(seed=777,ntr=NTR):
    rng=np.random.default_rng(seed);out=[]
    for k in range(ntr):
        x0=np.array([0.8,-0.5])+rng.normal(0,0.3,2);ph=rng.uniform(0,2*np.pi)
        t,x,yc,u=simulate_true(x0,T_END,phase=ph);out.append((t,x.T,yc[0]+NOISE_STD*rng.standard_normal(len(t)),u))
    return out
def sim_obs(gain,x0hat,tt,yn,ut):
    """gain: callable t->L (2,) or constant array"""
    G=gain if callable(gain) else (lambda t,_g=np.asarray(gain,float):_g)
    x=x0hat.copy();out=np.zeros((len(tt),2));out[0]=x
    for i in range(len(tt)-1):
        y=yn[i];u=ut[i];h=DT;Lg=G(tt[i])
        f=lambda x:A0@x+f_nl(x)+(B*u).ravel()+Lg*(y-x[0])
        k1=f(x);k2=f(x+h/2*k1);k3=f(x+h/2*k2);k4=f(x+h*k3);x=x+h/6*(k1+2*k2+2*k3+k4);out[i+1]=x
    return out
def sim_ekf(q2,x0hat,tt,yn,ut,r=NOISE_STD**2):
    x=x0hat.copy();Pc=np.eye(2)*1.0;out=np.zeros((len(tt),2));Q=np.diag([1e-8,q2])
    for i in range(len(tt)-1):
        u=ut[i];h=DT;S=Pc[0,0]+r;K=Pc[:,0]/S;x=x+K*(yn[i]-x[0]);Pc=Pc-np.outer(K,Pc[0,:]);Pc=0.5*(Pc+Pc.T);out[i]=x
        f=lambda x:A0@x+f_nl(x)+(B*u).ravel()
        k1=f(x);k2=f(x+h/2*k1);k3=f(x+h/2*k2);k4=f(x+h*k3);Fj=A0+np.array([[0,0],[g*np.cos(x[0]),0]]);x=x+h/6*(k1+2*k2+2*k3+k4)
        Phi=np.eye(2)+Fj*h;Pc=Phi@Pc@Phi.T+Q*h
    out[-1]=x;return out
def stats(tt,xt,xh):
    e=xt-xh;e2=np.abs(e[:,1]);return np.array([*np.sqrt((e**2).mean(0)),e2[tt<=2].mean(),e2[(tt>2)&(tt<=8)].mean(),e2[tt>8].mean()])
