import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Rectangle
plt.rcParams["mathtext.fontset"]="dejavusans"; plt.rcParams["pdf.fonttype"]=42
plt.rcParams["font.family"]="DejaVu Sans"
OX=0.8
W,H=12.8,19.2
fig=plt.figure(figsize=(W,H)); ax=fig.add_axes([0,0,1,1]); ax.set_xlim(0,W); ax.set_ylim(H,0); ax.axis("off")
INK="#1f2937"; GREY="#f3f4f6"; BLUE="#dbeafe"; GREEN="#dcfce7"; YEL="#fef3c7"; RED="#fee2e2"
FS=15; FSS=13

def group(x0,y0,x1,y1,title=None,tx=None,dashed=False,fc="none"):
    ax.add_patch(FancyBboxPatch((x0+OX,y0),x1-x0,y1-y0,boxstyle="round,pad=0,rounding_size=0.18",fc=fc,ec="#6b7280",lw=2.0,ls=(0,(6,4)) if dashed else "-"))
    if title: ax.text(tx+OX,y0+0.42,title,ha="center",va="center",fontsize=FS-1,fontweight="bold",color="#4b5563")

def box(x0,y0,x1,y1,txt,fc=GREY,dashed=False,fs=FS,lw=2.0,ec=INK):
    ax.add_patch(FancyBboxPatch((x0+OX,y0),x1-x0,y1-y0,boxstyle="round,pad=0,rounding_size=0.14",fc=fc,ec=ec,lw=lw,ls=(0,(6,4)) if dashed else "-"))
    ax.text((x0+x1)/2+OX,(y0+y1)/2,txt,ha="center",va="center",fontsize=fs,color=INK,linespacing=1.5)

def poly(pts,arrow=True,dashed=False,lw=2.0,color=INK):
    p=[(x+OX,y) for x,y in pts]
    for a,b in zip(p[:-2],p[1:-1]): ax.plot([a[0],b[0]],[a[1],b[1]],color=color,lw=lw,ls=(0,(5,3)) if dashed else "-",solid_capstyle="butt")
    a,b=p[-2],p[-1]
    if arrow:
        ax.add_patch(FancyArrowPatch(a,b,arrowstyle="-|>",mutation_scale=22,color=color,lw=lw,shrinkA=0,shrinkB=0,ls=(0,(5,3)) if dashed else "-"))
    else: ax.plot([a[0],b[0]],[a[1],b[1]],color=color,lw=lw)
def dot(x,y): ax.plot([x+OX],[y],"o",color=INK,ms=7)
def lab(x,y,t,fs=FSS,ha="left",va="center",it=False,color=INK,rot=0):
    ax.text(x+OX,y,t,ha=ha,va=va,fontsize=fs,color=color,style="italic" if it else "normal",rotation=rot)

# ---------------- group A
group(0.2,0.2,9.8,4.45,"DATA AND INPUTS",4.0)
lab(0.8,1.2,"$u$ (known input)"); poly([(0.65,1.5),(6.2,1.5)])
box(6.2,0.85,8.6,1.85,"Plant",GREY)
from matplotlib.patches import Circle
ax.add_patch(Circle((7.4+OX,2.55),0.27,fc="white",ec=INK,lw=2.0)); ax.text(7.4+OX,2.54,"+",ha="center",va="center",fontsize=17,color=INK)
poly([(7.4,1.85),(7.4,2.28)])
poly([(9.35,2.55),(7.67,2.55)]); lab(8.5,2.25,"$w$ (noise)",ha="center")
dot(5.7,1.5); poly([(5.7,1.5),(5.7,3.75),(6.2,3.75)])
box(6.2,3.3,8.6,4.2,"Recorded data\n$(t_i,\\,u_i,\\,y_i)$",GREY,fs=FS-1)
poly([(7.4,2.82),(7.4,3.3)]); lab(7.55,3.05,"$y$")
box(1.2,2.95,2.5,3.85,"$t_i$",GREY); box(2.9,2.95,4.2,3.85,"$\\hat{x}_0$",GREY)
lab(1.2,4.15,"time",fs=FSS-1,it=True,color="#4b5563"); lab(2.9,4.15,"initial guess",fs=FSS-1,it=True,color="#4b5563")

# u vertical bus to the loss
poly([(0.65,1.5),(0.65,13.4),(1.2,13.4)])
dot(0.65,1.5)

# ---------------- group B  observer
group(0.2,4.8,9.8,11.2,"PINN OBSERVER",5.9)
box(1.2,5.55,4.3,7.0,"NN1: state network\n$\\hat{x}(t)=\\mathcal{N}_x(t,\\hat{x}_0;\\theta_x)$",BLUE)
poly([(1.85,3.85),(1.85,5.55)]); poly([(3.55,3.85),(3.55,5.55)])
box(5.9,5.55,9.0,6.6,"Innovation\n$r=y-C\\hat{x}$",GREEN)
poly([(7.4,4.2),(7.4,5.55)]); lab(7.55,4.9,"$y$")
poly([(4.3,6.07),(5.9,6.07)]); lab(5.1,5.78,"$\\hat{x}$",ha="center")
box(5.9,7.55,8.6,9.0,"NN2: gain network\n$R=R_0+\\mathcal{N}_R(t,r;\\theta_R)$",BLUE)
poly([(7.4,6.6),(7.4,7.55)]); lab(7.55,7.08,"$r$")
dot(7.4,7.08); poly([(7.4,7.08),(5.1,7.08),(5.1,11.2)],arrow=False)
box(5.7,9.85,7.2,10.75,"$L_\\theta=P^{-1}R$",GREEN,fs=FS)
box(7.5,9.85,9.0,10.75,"$P=\\hat{P}\\hat{P}^{\\top}\\!+\\kappa_P I$",BLUE,fs=FS-2.5)
poly([(7.5,10.3),(7.2,10.3)])
poly([(6.4,9.0),(6.4,9.85)]); lab(6.55,9.43,"$R$")
poly([(8.6,8.75),(9.35,8.75),(9.35,11.2)],arrow=False); dot(8.6,8.75)
# ports (x-hat, dx-hat/dt, L, P) leaving the observer
poly([(1.85,7.0),(1.85,11.2)],arrow=False); lab(1.98,8.3,"$\\hat{x}$")
poly([(3.55,7.0),(3.55,11.2)],arrow=False); lab(3.68,8.3,"$\\dot{\\hat{x}}$ (autodiff)")
poly([(6.4,10.75),(6.4,11.2)],arrow=False)
poly([(8.25,10.75),(8.25,11.2)],arrow=False)

# ---------------- group C loss
group(0.2,11.7,9.8,16.5,"PINN LOSS",4.25)
poly([(1.85,11.2),(1.85,12.6)]); poly([(3.55,11.2),(3.55,12.6)])
poly([(5.1,11.2),(5.1,12.6)]); poly([(6.4,11.2),(6.4,12.6)])
poly([(8.25,11.2),(8.25,12.6)]); poly([(9.35,11.2),(9.35,12.6)])
lab(5.22,11.5,"$r$",fs=FSS); lab(6.52,11.5,"$L_\\theta$",fs=FSS); lab(8.37,11.5,"$P$",fs=FSS); lab(9.47,11.5,"$R$",fs=FSS)
lab(1.98,11.5,"$\\hat{x}$",fs=FSS); lab(3.68,11.5,"$\\dot{\\hat{x}}$",fs=FSS)
box(1.2,12.6,6.9,14.3,"Observer residual\n$\\varepsilon=\\dot{\\hat{x}}-A\\hat{x}-Bu_i-L_\\theta\\,r$",YEL,fs=FS-1)
poly([(0.65,13.4),(1.2,13.4)]); 
box(7.5,12.6,9.6,14.3,"LMI penalty\n$M\\preceq0$\n$\\to\\mathcal{L}_{\\rm cert}$",RED,fs=FS-3)
box(1.2,15.2,9.6,16.15,"Total loss $\\;\\mathcal{L}=w_{\\rm cert}\\mathcal{L}_{\\rm cert}+w_{\\rm res}\\mathcal{L}_{\\rm res}$",GREY,fs=FS-1.5)
poly([(4.05,14.3),(4.05,15.2)]); lab(4.2,14.75,"$\\mathcal{L}_{\\rm res}=\\frac{1}{N_c}\\sum_i\\|\\varepsilon(t_i)\\|^2$")
poly([(8.55,14.3),(8.55,15.2)]); lab(8.7,14.75,"$\\mathcal{L}_{\\rm cert}$",fs=FSS-1)

# gradient feedback
poly([(1.2,15.68),(-0.25,15.68),(-0.25,8.0),(0.2,8.0)],dashed=True)
lab(-0.62,11.85,"gradient step on $\\theta_x,\\theta_R,\\hat{P}$ (Adam, L-BFGS)",fs=FSS,ha="center",rot=90)

# offline strip
box(10.3,6.75,11.9,9.05,"Offline\n$L_0$ (pole\nplacement),\n$P_0$, $R_0=$\n$P_0L_0$",GREY,dashed=True,fs=FS-3)
poly([(10.3,8.0),(8.6,8.0)],dashed=True)  # into NN2 at x=8.6 right edge
box(10.3,12.7,11.9,14.2,"Offline SDP\n$\\gamma=(1+s)\\gamma^{\\star}$,\n$\\sigma$",GREY,dashed=True,fs=FS-3)
poly([(10.3,13.45),(9.6,13.45)],dashed=True)

# group D
group(0.2,17.0,9.8,18.55,None,dashed=True)
poly([(5.0,16.5),(5.0,17.0)]); lab(5.15,16.75,"trained $\\theta$, $P$",fs=FSS-1)
ax.text(5.0+OX,17.78,"After training: constant gain $\\bar{L}$ and deployed observer $\\dot{\\hat{x}}=A\\hat{x}+Bu+\\bar{L}(y-C\\hat{x})$;\nexact eigenvalue test of $M$ for the final $(P,\\bar{R})$",ha="center",va="center",fontsize=FS-2,linespacing=1.5,color=INK)
ax.text(5.0+OX,16.78,"",fontsize=1)
ax.text(5.0+OX,18.95,"blue: trainable     green: computed from the networks     yellow, red: loss terms     dashed: offline / after training",ha="center",va="center",fontsize=FSS-1.5,color="#4b5563")
fig.savefig("fig_block_v.pdf"); fig.savefig("fig_block_v.png",dpi=220)
