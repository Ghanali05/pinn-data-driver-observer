import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Circle, Polygon
plt.rcParams["mathtext.fontset"]="dejavusans"; plt.rcParams["font.family"]="DejaVu Sans"
W,H=10.8,17.6
fig=plt.figure(figsize=(W,H)); ax=fig.add_axes([0,0,1,1]); ax.set_xlim(0,W); ax.set_ylim(H,0); ax.axis("off")
INK="#1f2937"; GREY="#f3f4f6"; BLUE="#dbeafe"; GREEN="#dcfce7"; YEL="#fef3c7"; RED="#fee2e2"
FS=13.5; FSS=12
def group(x0,y0,x1,y1,title,dashed=False,tcol="#4b5563",ty=0.42):
    ax.add_patch(FancyBboxPatch((x0,y0),x1-x0,y1-y0,boxstyle="round,pad=0,rounding_size=0.18",fc="none",ec="#6b7280",lw=2.0,ls=(0,(6,4)) if dashed else "-"))
    ax.text((x0+x1)/2,y0+ty,title,ha="center",va="center",fontsize=FS,fontweight="bold",color=tcol)
def box(x0,y0,x1,y1,txt,fc=GREY,fs=FS,ls=1.5,num=None):
    ax.add_patch(FancyBboxPatch((x0,y0),x1-x0,y1-y0,boxstyle="round,pad=0,rounding_size=0.14",fc=fc,ec=INK,lw=2.0))
    ax.text((x0+x1)/2,(y0+y1)/2,txt,ha="center",va="center",fontsize=fs,color=INK,linespacing=ls)
    if num:
        ax.add_patch(Circle((x0,y0),0.2,fc=INK,ec=INK)); ax.text(x0,y0,str(num),ha="center",va="center",fontsize=11,color="white",fontweight="bold")
def poly(pts,arrow=True,dashed=False,lw=2.0):
    for a,b in zip(pts[:-2],pts[1:-1]): ax.plot([a[0],b[0]],[a[1],b[1]],color=INK,lw=lw,ls=(0,(5,3)) if dashed else "-",solid_capstyle="butt")
    a,b=pts[-2],pts[-1]
    if arrow: ax.add_patch(FancyArrowPatch(a,b,arrowstyle="-|>",mutation_scale=22,color=INK,lw=lw,shrinkA=0,shrinkB=0,ls=(0,(5,3)) if dashed else "-"))
    else: ax.plot([a[0],b[0]],[a[1],b[1]],color=INK,lw=lw)
def lab(x,y,t,fs=FSS-1,ha="left"):
    ax.text(x,y,t,ha=ha,va="center",fontsize=fs,color=INK)

box(0.6,0.2,9.4,1.3,"Inputs: model $A,B,C,D_w$; recorded data $\\{(t_i,u_i,y_i)\\}$, initial guess $\\hat{x}_0$;\n$\\sigma$, $\\delta$, $s$, $\\kappa_P$, $w_{\\rm cert}$, $w_{\\rm res}$, $N_{\\rm ep}$, $N_{\\rm lbfgs}$",GREY,fs=FS-1)
poly([(5.0,1.3),(5.0,1.75)])
group(0.2,1.75,9.8,5.05,"OFFLINE DESIGN  (model only)")
box(0.9,2.45,4.4,3.3,"Check that $(A,C)$ is\nobservable",GREY,num=1)
box(5.6,2.45,9.1,3.3,"Pole placement: $L_0$ with\n$\\sigma<\\min_j|{\\rm Re}\\,\\lambda_j(A-L_0C)|$",GREY,num=2,fs=FS-1)
poly([(4.4,2.875),(5.6,2.875)])
box(5.6,3.95,9.1,4.8,"Lyapunov equation for $P_0$,\n$\\lambda_{\\min}(P_0)=\\kappa_P$; $R_0=P_0L_0$",YEL,num=3,fs=FS-1.5)
poly([(7.35,3.3),(7.35,3.95)])
box(0.9,3.95,4.4,4.8,"Solve the SDP for $\\gamma^{\\star}$;\nset $\\gamma=(1+s)\\gamma^{\\star}$",YEL,num=4,fs=FS-1)
poly([(5.6,4.375),(4.4,4.375)])
poly([(5.0,5.05),(5.0,5.5)]); lab(5.15,5.28,"$L_0,\\ P_0,\\ R_0,\\ \\gamma$")
group(0.2,5.5,9.8,12.2,"TRAINING  (recorded data only, no state labels)")
box(1.4,6.15,8.6,7.05,"Initialise NN1 randomly, NN2 with a zero last layer,\n$\\hat{P}\\leftarrow{\\rm chol}(P_0-0.99\\,\\kappa_P I)$",BLUE,num=5,fs=FS-1)
poly([(5.0,7.05),(5.0,7.5)])
group(0.6,7.5,9.4,11.1,"for $k=1,\\dots,N_{\\rm ep}$  (Adam)",dashed=True,ty=0.38)
box(1.4,8.25,4.9,9.35,"$\\hat{x}_i=\\mathcal{N}_x(t_i,\\hat{x}_0)$\n$\\dot{\\hat{x}}_i$ by autodiff\n$r_i=y_i-C\\hat{x}_i$",BLUE,num=6,fs=FS-1.5)
box(5.3,8.25,9.0,9.35,"$R_i=R(t_i,r_i)$\n$P=\\hat{P}\\hat{P}^{\\top}+\\kappa_P I$\n$L_i=P^{-1}R_i$",GREEN,num=7,fs=FS-1.5)
poly([(4.9,8.8),(5.3,8.8)])
box(5.3,9.85,9.0,10.85,"$\\mathcal{L}_{\\rm res},\\ \\mathcal{L}_{\\rm cert}(M(P,R_i,\\sigma,\\gamma))$\n$\\mathcal{L}=w_{\\rm cert}\\mathcal{L}_{\\rm cert}+w_{\\rm res}\\mathcal{L}_{\\rm res}$",RED,num=8,fs=FS-2)
poly([(7.15,9.35),(7.15,9.85)])
box(1.4,9.85,4.9,10.7,"Update $(\\theta_x,\\theta_R,\\hat{P})$ by Adam",BLUE,num=9,fs=FS-1.5)
poly([(5.3,10.275),(4.9,10.275)])
poly([(1.4,10.275),(1.0,10.275),(1.0,8.8),(1.4,8.8)])
box(1.4,11.4,8.6,12.0,"Run $N_{\\rm lbfgs}$ iterations of L-BFGS on all parameters, same loss",BLUE,num=10,fs=FS-1.5)
poly([(5.0,11.1),(5.0,11.4)])
poly([(5.0,12.2),(5.0,12.45)]); lab(5.15,12.33,"trained $P$, networks")
group(0.2,12.45,9.8,17.4,"VERIFICATION AND DEPLOYMENT")
box(0.9,13.1,9.1,14.55,"$\\bar{L}=\\frac{1}{N_g}\\sum_k L(t_k,0)$,  $\\bar{R}=P\\bar{L}$\n$\\lambda_{\\rm cert}=\\lambda_{\\max}(M(P,\\bar{R},\\sigma,\\gamma))$\n$\\gamma_{L_2}=\\gamma/\\sqrt{2\\sigma\\lambda_{\\min}(P)}$",GREY,num=11,fs=FS-1.5,ls=2.1)
poly([(5.0,14.55),(5.0,14.9)])
ax.add_patch(Polygon([(5.0,14.9),(7.4,15.6),(5.0,16.3),(2.6,15.6)],closed=True,fc=YEL,ec=INK,lw=2.0))
ax.text(5.0,15.6,"$\\lambda_{\\rm cert}\\leq0$ ?",ha="center",va="center",fontsize=FS-1,color=INK)
box(0.7,16.45,4.4,17.25,"Deploy the observer with $\\bar{L}$;\nTheorem 1 holds with $\\varepsilon\\equiv0$",GREEN,fs=FS-2.5)
box(5.9,16.45,9.4,17.25,"Reject: retrain with more\niterations or other weights",RED,fs=FS-2.5)
poly([(2.6,15.6),(2.0,15.6),(2.0,16.45)]); lab(2.15,15.4,"yes")
poly([(7.4,15.6),(8.0,15.6),(8.0,16.45)]); lab(7.6,15.4,"no")
poly([(9.4,16.85),(10.35,16.85),(10.35,9.2),(9.4,9.2)],dashed=True)
ax.text(10.55,13.0,"retrain",rotation=90,ha="center",va="center",fontsize=FSS,color=INK)
fig.savefig("fig_alg_v.pdf"); fig.savefig("fig_alg_v.png",dpi=150)
