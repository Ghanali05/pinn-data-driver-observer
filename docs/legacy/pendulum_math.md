---
title: "Inverted pendulum observer: the complete mathematics, step by step"
subtitle: "Derivation notes for Test 2 (PINN observer paper), with the numbers from the code and a verified reference list"
author: "Prepared for Ghanali Prasad Jadhav, 23 October 2026"
---

# Read this first

The pendulum test asks one question: can the certificate that worked for the oscillator survive a nonlinear plant? The answer in the paper is yes, with a price (a larger bound $\gamma^\star$, and a slack factor during training). This document derives every line of that answer. You can check each step with a pencil, and Step 17 shows where the same step lives in the code.

The whole argument fits in six sentences.

1. The pendulum is a linear part plus one nonlinear term, $g\sin x_1$, which depends on the measured angle only.
2. That term obeys a global sector bound: its change is at most $g$ times the change in the angle (Step 3).
3. With a Lyapunov function $V=e^\top Pe$ and the substitution $R=PL$, the error derivative becomes a quadratic form (Steps 4 and 5).
4. Adding the sector bound with a multiplier (the S-procedure) turns "the error decays at rate $\sigma$" into a $3\times 3$ matrix inequality and "the noise gain is at most $\gamma$" into a $6\times 6$ matrix inequality (Steps 6 and 7).
5. Both inequalities are linear in $(P,R,\gamma^2,\tau_r,\tau_d)$, so a semidefinite program finds the smallest $\gamma$ (Step 11).
6. The network is trained against $\gamma=\kappa\gamma^\star$ with $\kappa>1$, a constant gain $\bar L$ is deployed, and both inequalities are checked exactly at $(P,P\bar L)$ (Steps 13 and 14).

What the certificate does not say is listed in Step 16. Read that part before you present.

# Part 1. Setup

## Step 1. The plant

A pendulum with unit mass, unit length, viscous damping $b$ and an applied torque $u$ has the angle $x_1$ and the angular velocity $x_2$:

$$\dot x_1 = x_2,\qquad \dot x_2 = g\sin x_1 - b\,x_2 + u,\qquad y = x_1 + D_w w. \qquad\text{(E1)}$$

The numbers are $g=9.81$, $b=0.5$ and $D_w=1$. Only the angle is measured, and $w$ is the measurement noise. In the experiments $w$ has standard deviation $0.02$ rad. The input is known: $u=-Kx+7\sin(t+\phi_0)$ with $K=[15.81,\ 4.5]$, which places the poles of the linearised closed loop at $-2$ and $-3$ and keeps the angle within about $\pm 1$ rad. The feedback keeps the plant bounded. The observer analysis below does not depend on it, because $u$ cancels in the error (Step 4).

## Step 2. Split into a linear part and one nonlinear term

Write $\varphi(a)=g\sin a$ and

$$\dot x = A_0 x + H\varphi(x_1) + Bu,\qquad A_0=\begin{bmatrix}0&1\\0&-b\end{bmatrix},\quad H=B=\begin{bmatrix}0\\1\end{bmatrix},\quad C=E=\begin{bmatrix}1&0\end{bmatrix}. \qquad\text{(E2)}$$

Two matrices have the same numbers but different jobs. $C$ is what the sensor sees. $E$ is the argument of the nonlinearity. $H$ says that the nonlinearity pushes only the second state. Keeping $E$ and $H$ separate, instead of lumping everything into one Lipschitz constant, is what makes the bound tight enough to be feasible (Step 10).

Check the open-loop behaviour. Replacing $\varphi(x_1)$ by its slope at zero, $gx_1$, gives $A_0+gHE=\begin{bmatrix}0&1\\g&-b\end{bmatrix}$. Its eigenvalues solve $\lambda^2+b\lambda-g=0$, so $\lambda=\frac{-0.5\pm\sqrt{0.25+39.24}}{2}=2.892$ and $-3.392$. One eigenvalue is positive, so the upright position is unstable. That is why the pendulum needs the feedback, and why a fixed observer gain must work for an unstable plant.

## Step 3. The sector bound

**Lemma 1.** For all real $a,c$: $|\varphi(a)-\varphi(c)|\le \ell\,|a-c|$ with $\ell=g$. For the true state $x$ and the estimate $\hat x$, with $e=x-\hat x$ and $\Delta\varphi=\varphi(x_1)-\varphi(\hat x_1)$,

$$\Delta\varphi^2\le \ell^2 e_1^2 = \ell^2\, e^\top E^\top E\, e. \qquad\text{(E3)}$$

*Proof.* The mean value theorem gives $\varphi(a)-\varphi(c)=g\cos(\xi)(a-c)$ for some $\xi$ between $a$ and $c$. Since $|\cos\xi|\le 1$, the first claim follows. Squaring and using $e_1=Ee$ gives (E3). $\square$

The bound is global. It holds for every angle, so no assumption about where the trajectory stays is needed. It is also the reason the result is conservative: near the upright position the true slope is $g\cos x_1\approx g$, but at $x_1=\pi/2$ it is zero, and the bound ignores that.

# Part 2. The error dynamics

## Step 4. Observer, residual and the error equation

The estimate follows

$$\dot{\hat x}=A_0\hat x+H\varphi(\hat x_1)+Bu+L\,r+\varepsilon,\qquad r=y-C\hat x. \qquad\text{(E4)}$$

The vector $\varepsilon$ is not an input we choose. It is defined as whatever is left over:

$$\varepsilon:=\dot{\hat x}-A_0\hat x-H\varphi(\hat x_1)-Bu-L\,r.$$

For the network estimate NN1, $\varepsilon\ne 0$, and the loss term $\mathcal L_{\mathrm{res}}$ pushes it down. For the deployed constant-gain observer, which integrates (E4) as an ordinary differential equation, $\varepsilon\equiv 0$ by construction.

Subtract (E4) from (E2) and use $r=y-C\hat x=Ce+D_ww$:

$$\begin{aligned}
\dot e &= A_0x+H\varphi(x_1)+Bu-\big[A_0\hat x+H\varphi(\hat x_1)+Bu+L(Ce+D_ww)+\varepsilon\big]\\
&= A_0e+H\Delta\varphi-LCe-LD_ww-\varepsilon .
\end{aligned}$$

The input $Bu$ appears in both and cancels. So

$$\dot e=(A_0-LC)\,e+H\,\Delta\varphi-L D_w\,w-\varepsilon. \qquad\text{(E5)}$$

Four things drive the error: the linear correction $(A_0-LC)e$, the nonlinearity mismatch $\Delta\varphi$, the measurement noise $w$ (amplified by the gain $L$), and the network residual $\varepsilon$.

## Step 5. The Lyapunov derivative

Take $V=e^\top Pe$ with $P=P^\top\succ 0$. Then $\dot V=2e^\top P\dot e$. Insert (E5):

$$\dot V=2e^\top P(A_0-LC)e+2e^\top PH\,\Delta\varphi-2e^\top PLD_w\,w-2e^\top P\varepsilon.$$

The first term is the only one that needs work. A scalar equals its transpose, so $2e^\top P(A_0-LC)e=e^\top\big[(A_0-LC)^\top P+P(A_0-LC)\big]e$. Expand the bracket:

$$(A_0-LC)^\top P+P(A_0-LC)=A_0^\top P+PA_0-C^\top L^\top P-PLC.$$

Now substitute $R:=PL$. Because $P$ is symmetric, $L^\top P=(PL)^\top=R^\top$, so the bracket becomes

$$\Psi(P,R):=A_0^\top P+PA_0-C^\top R^\top-RC. \qquad\text{(E6)}$$

This is the reason the network outputs $R$ and not $L$. The product $PL$ is bilinear in the unknowns $P$ and $L$. In the variable $R$ the expression is linear, so it can go into a semidefinite program. The gain is recovered afterwards as $L=P^{-1}R$. The same substitution turns $-2e^\top PLD_ww$ into $-2e^\top RD_ww$. Altogether:

$$\dot V=e^\top\Psi e+2e^\top PH\,\Delta\varphi-2e^\top RD_w\,w-2e^\top P\varepsilon. \qquad\text{(E7)}$$

# Part 3. The two certificates

## Step 6. Decay rate (the $3\times 3$ inequality)

**What it says.** With no noise and no residual, the error shrinks at least as fast as $e^{-\sigma t}$.

Set $w\equiv 0$ and $\varepsilon\equiv 0$ in (E7), and look at $\dot V+2\sigma V$. We want it to be $\le 0$, because that gives $V(t)\le e^{-2\sigma t}V(0)$.

$$\dot V+2\sigma V=e^\top(\Psi+2\sigma P)e+2e^\top PH\,\Delta\varphi.$$

We cannot make this negative by choosing $P,R$ alone, because $\Delta\varphi$ is unknown. What we know is (E3): for any $\tau_d>0$,

$$s_d:=\tau_d\big(\ell^2e^\top E^\top Ee-\Delta\varphi^2\big)\ \ge 0.$$

Adding a nonnegative number can only increase the right side, so

$$\dot V+2\sigma V\le \dot V+2\sigma V+s_d=\begin{bmatrix}e\\ \Delta\varphi\end{bmatrix}^{\top} M_{\mathrm{dec}}\begin{bmatrix}e\\ \Delta\varphi\end{bmatrix},$$

$$M_{\mathrm{dec}}(P,R,\sigma,\tau_d)=\begin{bmatrix}\Psi+2\sigma P+\tau_d\ell^2E^\top E & PH\\ H^\top P & -\tau_d\end{bmatrix}. \qquad\text{(E8)}$$

You can read the entries off the expansion: the $e$–$e$ block collects all terms quadratic in $e$ (including $\tau_d\ell^2e^\top E^\top Ee$ from $s_d$), the off-diagonal block is the cross term $2e^\top PH\Delta\varphi$, and $-\tau_d$ is the coefficient of $\Delta\varphi^2$ in $s_d$.

**Lemma 2 (decay).** If $M_{\mathrm{dec}}\preceq 0$ at every $(t,r)$ the solution visits, then for $w\equiv 0$, $\varepsilon\equiv 0$ and every initial error,
$$V(t)\le e^{-2\sigma t}V(0),\qquad \|e(t)\|\le\sqrt{\lambda_{\max}(P)/\lambda_{\min}(P)}\;e^{-\sigma t}\,\|e(0)\|.$$

*Proof.* The chain above gives $\dot V+2\sigma V\le 0$. Then $\frac{d}{dt}\big(e^{2\sigma t}V\big)=e^{2\sigma t}(\dot V+2\sigma V)\le 0$, so $e^{2\sigma t}V(t)\le V(0)$. The norm bound follows from $\lambda_{\min}(P)\|e\|^2\le V\le\lambda_{\max}(P)\|e\|^2$. $\square$

## Step 7. Bounded-real gain (the $6\times 6$ inequality)

**What it says.** The energy of the error is bounded by the initial error plus $\gamma^2$ times the energy of the noise and the residual.

Now keep $w$ and $\varepsilon$. We want, for all $t_{\mathrm{end}}$,

$$\int_0^{t_{\mathrm{end}}}\|e\|^2dt\le e(0)^\top Pe(0)+\gamma^2\Big(\int_0^{t_{\mathrm{end}}}\|w\|^2dt+\int_0^{t_{\mathrm{end}}}\|\varepsilon\|^2dt\Big).$$

This follows if the integrand satisfies $\dot V+\|e\|^2-\gamma^2\|w\|^2-\gamma^2\|\varepsilon\|^2\le 0$ at every time, because integrating gives $V(t_{\mathrm{end}})-V(0)+\int\|e\|^2-\gamma^2\int(\|w\|^2+\|\varepsilon\|^2)\le 0$ and $V(t_{\mathrm{end}})\ge 0$.

Add the S-procedure term $s_r:=\tau_r(\ell^2e^\top E^\top Ee-\Delta\varphi^2)\ge 0$ with a second multiplier $\tau_r>0$. Collect the vector $\xi=[e;\ w;\ \varepsilon;\ \Delta\varphi]$, which has $2+1+2+1=6$ entries:

$$\dot V+\|e\|^2-\gamma^2\|w\|^2-\gamma^2\|\varepsilon\|^2\le \xi^\top M_{\mathrm{rob}}\,\xi,$$

$$M_{\mathrm{rob}}(P,R,\gamma,\tau_r)=\begin{bmatrix}
\Psi+I+\tau_r\ell^2E^\top E & -RD_w & -P & PH\\
-D_w^\top R^\top & -\gamma^2 I & 0 & 0\\
-P & 0 & -\gamma^2 I & 0\\
H^\top P & 0 & 0 & -\tau_r
\end{bmatrix}. \qquad\text{(E9)}$$

Again the entries come straight from (E7): $\Psi+I$ and $\tau_r\ell^2E^\top E$ are the $e$–$e$ terms, $-2e^\top RD_ww$ gives the block $-RD_w$, $-2e^\top P\varepsilon$ gives $-P$, $2e^\top PH\Delta\varphi$ gives $PH$, and the diagonal carries $-\gamma^2$ for $w$ and $\varepsilon$ and $-\tau_r$ for $\Delta\varphi$.

**Lemma 3 (bounded-real gain).** If $M_{\mathrm{rob}}\preceq 0$ at every visited $(t,r)$, the integral bound above holds along every solution of (E5).

*Proof.* The chain gives $\dot V+\|e\|^2-\gamma^2\|w\|^2-\gamma^2\|\varepsilon\|^2\le\xi^\top M_{\mathrm{rob}}\xi\le 0$. Integrate and drop $V(t_{\mathrm{end}})\ge 0$. $\square$

**A sign remark.** The code writes $+P$ in the third block of the first row. That matrix is obtained from (E9) by the congruence $\mathrm{diag}(I_2,1,-I_2,1)$, which only flips the sign of $\varepsilon$. A congruence does not change the eigenvalues' signs, so the two matrices are equally (non)positive.

## Step 8. The Schur-complement form, and what the blocks mean

The rule: for $D\succ 0$,
$$\begin{bmatrix}A&B\\B^\top&-D\end{bmatrix}\preceq 0\iff A+BD^{-1}B^\top\preceq 0.$$

Apply it to $M_{\mathrm{rob}}$ with $A=\Psi+I+\tau_r\ell^2E^\top E$, $B=[-RD_w,\ -P,\ PH]$ and $D=\mathrm{diag}(\gamma^2I,\ \gamma^2I,\ \tau_r)$. The result is a $2\times 2$ inequality:

$$\Psi+I+\tau_r\ell^2E^\top E+\frac{RD_wD_w^\top R^\top+P^2}{\gamma^2}+\frac{PHH^\top P}{\tau_r}\preceq 0. \qquad\text{(E10)}$$

For the decay matrix:

$$\Psi+2\sigma P+\tau_d\ell^2E^\top E+\frac{PHH^\top P}{\tau_d}\preceq 0. \qquad\text{(E11)}$$

This form shows the trade-offs. In (E10), $\Psi$ contains $-C^\top R^\top-RC$, so a larger gain makes the first term more negative (good). But $RD_wD_w^\top R^\top/\gamma^2$ grows with the square of the gain (bad): this is the noise amplification, and it is paid for by a larger $\gamma$. The term $P^2/\gamma^2$ is the price of the residual channel. The term $PHH^\top P/\tau_r$ is the price of not knowing $\Delta\varphi$. The code checks both forms. At the optimum both are zero up to solver accuracy, about $10^{-8}$ (Step 15). The two forms need not give the same eigenvalue, only the same sign.

# Part 4. The matrices written out

## Step 9. Explicit entries for $n=2$

Write $P=\begin{bmatrix}p_1&p_2\\p_2&p_3\end{bmatrix}$ and $R=\begin{bmatrix}r_1\\r_2\end{bmatrix}$. Compute the pieces of $\Psi$ one at a time.

$$PA_0=\begin{bmatrix}p_1&p_2\\p_2&p_3\end{bmatrix}\begin{bmatrix}0&1\\0&-b\end{bmatrix}=\begin{bmatrix}0&p_1-bp_2\\0&p_2-bp_3\end{bmatrix},\quad A_0^\top P+PA_0=\begin{bmatrix}0&p_1-bp_2\\p_1-bp_2&2(p_2-bp_3)\end{bmatrix}.$$

$$RC=\begin{bmatrix}r_1&0\\r_2&0\end{bmatrix},\qquad C^\top R^\top+RC=\begin{bmatrix}2r_1&r_2\\r_2&0\end{bmatrix}.$$

Therefore

$$\Psi=\begin{bmatrix}-2r_1&p_1-bp_2-r_2\\ p_1-bp_2-r_2&2(p_2-bp_3)\end{bmatrix},\qquad PH=\begin{bmatrix}p_2\\p_3\end{bmatrix}. \qquad\text{(E12)}$$

Notice the $(2,2)$ entry of $\Psi$ contains no $r$. Because $C=[1\ 0]$, the gain acts only on the first coordinate.

The decay matrix (E8) is

$$M_{\mathrm{dec}}=\begin{bmatrix}-2r_1+2\sigma p_1+\tau_d\ell^2 & p_1-bp_2-r_2+2\sigma p_2 & p_2\\ \ast & 2(p_2-bp_3)+2\sigma p_3 & p_3\\ \ast&\ast&-\tau_d\end{bmatrix}. \qquad\text{(E13)}$$

The robust matrix (E9), with the order $(e_1,e_2,w,\varepsilon_1,\varepsilon_2,\Delta\varphi)$, is

$$M_{\mathrm{rob}}=\begin{bmatrix}
-2r_1+1+\tau_r\ell^2 & p_1-bp_2-r_2 & -r_1 & -p_1 & -p_2 & p_2\\
\ast & 2(p_2-bp_3)+1 & -r_2 & -p_2 & -p_3 & p_3\\
\ast&\ast&-\gamma^2&0&0&0\\
\ast&\ast&0&-\gamma^2&0&0\\
\ast&\ast&0&0&-\gamma^2&0\\
\ast&\ast&0&0&0&-\tau_r
\end{bmatrix}. \qquad\text{(E14)}$$

The star means the symmetric entry. The first two columns of the lower rows are filled by symmetry, for example the $(3,1)$ entry is $-r_1$.

## Step 10. Why the structured term matters

The weight $\tau\ell^2E^\top E$ has a single nonzero entry, in position $(1,1)$. The gain can fight it through $-2r_1$. A weight $\tau\ell^2 I$ would also add $\tau\ell^2$ to the $(2,2)$ entry, where the gain has no leverage (Step 9), so only $P$ could compensate. That is the mechanism. The numbers confirm it. We compared three ways of bounding the nonlinearity in the same SDP, with $\sigma=2$ and the same floor on $P$:

| $\ell$ | full vector $\Delta f\in\mathbb R^2$, weight $\ell^2 I$, input matrix $I$ | direction $H$ kept, weight $\ell^2I$ | structured: direction $H$, weight $\ell^2E^\top E$ (used) |
|:--:|:--:|:--:|:--:|
| 1 | infeasible | 3.19 | 2.10 |
| 2 | infeasible | 4.76 | 2.39 |
| 3 | infeasible | 6.57 | 2.69 |
| 5 | infeasible | 10.81 | 3.27 |
| 9.81 | infeasible | 23.66 | 4.50 |

Table 1. Optimal $\gamma^\star$ for three bounds of the nonlinearity (script `lipschitz_forms.py`).

The textbook Lipschitz condition on the whole vector field is infeasible at every $\ell$ from 1 to 9.81. Keeping the direction $H$ rescues feasibility but costs a factor of about five in $\gamma^\star$ at $\ell=g$. An earlier draft said that "a plain $\ell^2 I$ term is infeasible". That sentence was too broad. It holds only for the first column. The paper now says so.

# Part 5. The optimisation problem and its numbers

## Step 11. The semidefinite program

Every entry of $M_{\mathrm{dec}}$ and $M_{\mathrm{rob}}$ is affine in the decision variables $(P,R,\gamma^2,\tau_r,\tau_d)$. That is the payoff of $R=PL$ and of treating $\gamma^2$ (not $\gamma$) as the variable. The bound is therefore found by

$$\gamma^{\star2}=\min_{P,R,\gamma^2,\tau_r,\tau_d}\gamma^2\ \ \text{s.t.}\ \ M_{\mathrm{rob}}\preceq 0,\ M_{\mathrm{dec}}\preceq 0,\ P\succeq p_{\mathrm{floor}}I,\ \tau_r,\tau_d>0. \qquad\text{(E15)}$$

It is solved with CVXPY [15, 16] and the Clarabel solver [17], at $\sigma=2$ and $\ell=g$.

The floor $p_{\mathrm{floor}}$ needs an explanation, because the optimum sits on it. We set $p_{\mathrm{floor}}=\lambda_{\min}(P_0)=0.0396$, where $P_0$ is the Lyapunov matrix of a pole-placement design. That design uses $L_0=[12.5,\ 35.75]^\top$, which places the eigenvalues of $A_0-L_0C$ at $-6$ and $-7$, and $P_0$ solves $(A_0-L_0C)^\top P_0+P_0(A_0-L_0C)=-I$. It gives

$$P_0=\begin{bmatrix}1.209&-0.409\\-0.409&0.182\end{bmatrix},\qquad \lambda(P_0)=\{0.0396,\ 1.352\}.$$

The solution is

$$\gamma^\star=4.499,\quad\tau_r=0.109,\quad\tau_d=0.254,\quad L^\star=\begin{bmatrix}60.92\\158.46\end{bmatrix},\quad P^\star=\begin{bmatrix}2.810&-0.939\\-0.939&0.358\end{bmatrix},\quad R^\star=\begin{bmatrix}22.392\\-0.499\end{bmatrix}.$$

The eigenvalues of $P^\star$ are $0.0396$ and $3.128$. The first equals the floor, so the floor is active. The closed-loop poles of $A_0-L^\star C$ are $-58.17$ and $-3.25$.

The warm start $(P_0,R_0=P_0L_0)$ is not certified: the largest eigenvalue of $M_{\mathrm{rob}}$ at $\gamma^\star$ is $+10.58$, and that of $M_{\mathrm{dec}}$ is $+28.37$. The pole-placement gain is fast, but it does not satisfy the decay condition with the sector bound at $\sigma=2$.

**How much does the floor matter?** The check below re-solves (E15) with other floors. It reproduces $\gamma^\star=4.499$ at $0.0396$ (script `floor_sweep.py`).

| floor on $\lambda_{\min}(P)$ | $\gamma^\star$ | $L^\star$ |
|:--:|:--:|:--:|
| 0.1 | 4.871 | [30.5, 70.9] |
| 0.0396 (used) | 4.499 | [60.9, 158.4] |
| 0.02 | 4.380 | [111.0, 301.7] |
| 0.01 | 4.320 | [212.8, 591.9] |
| 0.001 | 4.267 | [2047, 5821] |
| none | 4.261 | of order $10^{9}$, $P$ singular |

Table 2. Effect of the floor on the pendulum SDP ($\sigma=2$, $\ell=g$).

Two points follow. First, $\gamma^\star$ moves only between 4.26 and 4.87, so the headline number is not fragile. Second, the gain is fragile: without a floor the optimiser drives $P$ towards singular and the gain towards infinity, while $\gamma$ barely improves. The floor is a design choice that keeps the gain finite. It is not a physical constant, and the paper should call $\gamma^\star$ "the optimum for this floor".

The decay rate also enters $\gamma^\star$. For $\sigma\le 1$ the decay condition is not binding and $\gamma^\star=4.483$. It rises to $4.499$ at $\sigma=2$, $4.769$ at $\sigma=3$ and $5.369$ at $\sigma=4$.

## Step 12. A worked numerical check by hand

Insert $P^\star$ and $R^\star$ into (E12): $r_1=22.392$, $r_2=-0.499$, $p_1=2.810$, $p_2=-0.939$, $p_3=0.358$, $b=0.5$.

$$\Psi_{11}=-2(22.392)=-44.784,$$
$$\Psi_{12}=2.810-0.5(-0.939)-(-0.499)=2.810+0.470+0.499=3.778,$$
$$\Psi_{22}=2\big(-0.939-0.5(0.358)\big)=2(-1.118)=-2.236.$$

The decay matrix (E13), with $\tau_d\ell^2=0.2539\times 96.236=24.43$ and $2\sigma=4$:

$$M_{\mathrm{dec}}=\begin{bmatrix}-44.784+11.240+24.432&3.778-3.756&-0.939\\ \ast&-2.236+1.431&0.358\\ \ast&\ast&-0.254\end{bmatrix}=\begin{bmatrix}-9.113&0.023&-0.939\\0.023&-0.804&0.358\\-0.939&0.358&-0.254\end{bmatrix}.$$

Its eigenvalues are $-9.21$, $-0.96$ and $0$ (to $10^{-8}$). The zero eigenvalue says the decay condition is tight at the optimum. That is expected: the optimiser pushes $\gamma$ down until a constraint binds.

For the robust matrix, with $\tau_r\ell^2=0.1091\times 96.236=10.50$, the $(1,1)$ entry is $-44.784+1+10.50=-33.28$, the $(2,2)$ entry is $-2.236+1=-1.236$, and the $(1,3)$ and $(2,3)$ entries are $-r_1=-22.39$ and $-r_2=0.499$. The two largest eigenvalues of the $6\times 6$ matrix are $0$ to solver accuracy, so this constraint also binds.

The decay condition also tells us how fast the error can fall at worst. For $P^\star$, $\sqrt{\lambda_{\max}/\lambda_{\min}}=\sqrt{3.128/0.0396}=8.89$, so Lemma 2 gives $\|e(t)\|\le 8.89\,e^{-2t}\|e(0)\|$.

# Part 6. Training and deployment

## Step 13. Training against $\kappa\gamma^\star$

The loss has four terms: the two hinge penalties built from $M_{\mathrm{rob}}$ and $M_{\mathrm{dec}}$, the observer-residual term $\mathcal L_{\mathrm{res}}$, and a data term. For the pendulum $w_{\mathrm{data}}=0$ and the weights are $w_{\mathrm{rob}}=w_{\mathrm{dec}}=100$ and $w_{\mathrm{res}}=1$. The multipliers are trainable, $\tau_r=e^{s_r}$ and $\tau_d=e^{s_d}$, so the network can reshape the S-procedure. The known term $g\sin\hat x_1$ is inside $\mathcal L_{\mathrm{res}}$. The network does not learn the nonlinearity.

The hinge penalty uses a margin $\delta=0.1$: it asks for $\lambda_{\max}(M)\le-\delta$, not just $\le 0$. At $\gamma=\gamma^\star$ exactly, the SDP optimum leaves no slack, because it has $\lambda_{\max}=0$. Training at $\gamma^\star$ therefore stalled with a robust margin of $+0.04$ (not certified), even after 20 000 steps. Training at $\gamma=\kappa\gamma^\star$ with $\kappa=1.15$ or $1.3$ leaves room. The price is stated in the paper: the certified noise gain of the trained observer is $\kappa\gamma^\star$, which is $5.17$ or $5.85$, not $4.50$.

## Step 14. The deployed gain and the exact check

NN2 learned an essentially constant gain (standard deviation below $0.005$ over time). The deployed gain is the grid average $\bar L=\frac1{N_g}\sum_kL_\theta(t_k,0)$. With a constant gain the observer is the ordinary differential equation (E4) with $\varepsilon\equiv 0$, and both certificates are checked once, exactly, at $(P,\,P\bar L,\,\tau_r,\,\tau_d)$ with the learned values.

| $\kappa$, seed | $\bar L$ | eig $P$ | $\tau_r$, $\tau_d$ | margins $M_{\mathrm{rob}}$ / $M_{\mathrm{dec}}$ | $\sqrt{\lambda_{\max}/\lambda_{\min}}$ |
|:--|:--|:--|:--|:--|:--:|
| 1.15, seed 0 | [24.64, 60.35] | [0.107, 4.343] | 0.134, 0.379 | $-0.0086$ / $-0.0958$ | 6.4 |
| 1.15, seed 1 | [25.87, 63.22] | [0.105, 4.264] | 0.138, 0.378 | $-0.0118$ / $-0.0954$ | 6.4 |
| 1.3, seed 0 | [22.06, 52.26] | [0.149, 5.184] | 0.196, 0.454 | $-0.0529$ / $-0.0984$ | 5.9 |
| 1.3, seed 1 | [22.39, 53.28] | [0.147, 5.157] | 0.197, 0.457 | $-0.0545$ / $-0.0985$ | 5.9 |

Table 3. Deployed gains and exact margins. Negative means certified. The robust margin is measured at $\gamma=\kappa\gamma^\star$.

All four runs are certified. The trained gains are about 40 percent of $L^\star$. This is consistent with Table 2: the learned $P$ has a larger smallest eigenvalue (0.105 to 0.149) than the SDP solution (0.0396), and a larger floor went with a smaller gain there. The slack $\kappa$ also plays a part, and we did not separate the two effects.

**What is guaranteed.** If both matrices are negative semidefinite at $(P,P\bar L,\tau_r,\tau_d)$, Lemmas 2 and 3 give, for every initial guess and every angle,

$$\|e(t)\|\le\sqrt{\tfrac{\lambda_{\max}(P)}{\lambda_{\min}(P)}}\,e^{-\sigma t}\|e(0)\|\ \ (w\equiv 0),\qquad \int_0^{t_{\mathrm{end}}}\|e\|^2dt\le e(0)^\top Pe(0)+\gamma^2\int_0^{t_{\mathrm{end}}}\|w\|^2dt.$$

# Part 7. Checks, limits and code map

## Step 15. Numerical verification

Script `pendulum/verify_pendulum_math.py`, output `results/verify_pendulum_math_out.txt`.

- At the SDP optimum, the largest eigenvalue of the $6\times 6$ matrix is +1.4e-09 and that of its Schur-reduced $2\times 2$ form is +8.1e-09. For the $3\times 3$ matrix and its reduced form the values are -1.3e-08 and -7.8e-08. All four are zero within solver accuracy, so the Schur equivalence holds at the tight point.
- Plant and observer were integrated together with a fourth-order Runge–Kutta method, using $L^\star$ and $\varepsilon=0$. In 100 noisy runs (noise standard deviation 0.02, initial errors drawn at random), the largest value of $\int\|e\|^2dt\,/\,\big(e_0^\top Pe_0+\gamma^{\star2}\int|w|^2dt\big)$ was $0.457$. The lemma requires at most $1$. The bound is safe and not tight: in these runs the real error used less than half of the allowed energy.
- In 100 noise-free runs, $V(t)-e^{-2\sigma t}V(0)$ never exceeded zero (largest value $-4\times 10^{-21}$).
- A first version of this check sampled the output and held it constant between steps, and it falsely showed a violation of the decay lemma. The lemma assumes a continuous output. The check now integrates plant and observer jointly. Keep this in mind when you reproduce it: a sample-and-hold simulation breaks the assumption, not the proof.

## Step 16. What the certificate does not cover

1. **Finite-energy noise on a finite horizon.** The bound says nothing about the variance under stochastic noise, which is what a Kalman filter optimises.
2. **The sector bound is global and conservative.** It does not use the fact that the trajectory stays within about $\pm 1$ rad.
3. **The estimation error only.** Stability of the plant comes from the feedback $u$, not from the observer.
4. **Accuracy.** The certificate does not make the observer accurate. On 20 unseen trajectories the certified gains give an RMSE of $x_2$ close to pole placement (about 0.20 with $\hat x_0=[0,0]$). A tuned extended Kalman filter reaches 0.033, without any guarantee, and is tuned on the test set. Starting the observer at $\hat x_0=[y(0),0]$ lowers the error of all constant gains to about 0.064.
5. **Floor and slack are design choices** (Tables 2 and 3), and $\gamma^\star$ should be quoted together with them.
6. **Two seeds and one training record.**

Open point: we do not yet know why the early error is not better with a larger decay rate. Raising $\sigma$ from 2 to 14 made the later error worse and left the early error at 0.39 to 0.42.

## Step 17. Where each step lives in the code

| Step | File in `pendulum/` | Object |
|:--|:--|:--|
| 1, 2 | `System5.py` | `A0, B, C, D_w, H, E, ELL, SIGMA, f_nl, simulate_true` |
| 6 | `System5.py` | `lmi_matrix_decay(P, R, tau_d)` |
| 7 | `System5.py` | `lmi_matrix_robust(P, R, gamma, tau_r)` (uses $+P$ in the third block) |
| 11 | `System5.py` | SDP on import, giving `GAMMA, TAU_R, TAU_D, P_SDP, R_SDP, L_SDP, P0, R0, L0` |
| 13 | `Loss5.py`, `Network5.py`, `train5.py` | hinge terms, trainable $\tau$, `GF` slack factor |
| 14 | `heldout5.py`, `verify_pendulum_math.py` | exact margins and unseen-trajectory test |
| 10 | `lipschitz_forms.py` | Table 1 |
| 11 | `floor_sweep.py` | Table 2 |

# References, with what was checked

The numbers match `refs.bib` in the paper folder. A commented copy with the same notes is in `docs/refs_with_verification_notes.bib`. "Verified" means the entry was compared with the source named in the last column on 23 October 2026, or in an earlier session where noted.

[1] D. G. Luenberger, "Observers for multivariable systems," *IEEE Trans. Autom. Control*, vol. 11, no. 2, pp. 190–197, 1966.

[2] R. E. Kalman, "A new approach to linear filtering and prediction problems," *J. Basic Eng.*, vol. 82, no. 1, pp. 35–45, 1960.

[3] S. Boyd, L. El Ghaoui, E. Feron, and V. Balakrishnan, *Linear Matrix Inequalities in System and Control Theory*. Philadelphia, PA, USA: SIAM, 1994.

[4] M. Chilali and P. Gahinet, "$H_\infty$ design with pole placement constraints: An LMI approach," *IEEE Trans. Autom. Control*, vol. 41, no. 3, pp. 358–367, 1996.

[5] B. D. O. Anderson and J. B. Moore, *Optimal Filtering*. Englewood Cliffs, NJ, USA: Prentice-Hall, 1979.

[6] I. E. Lagaris, A. Likas, and D. I. Fotiadis, "Artificial neural networks for solving ordinary and partial differential equations," *IEEE Trans. Neural Netw.*, vol. 9, no. 5, pp. 987–1000, 1998.

[7] M. Raissi, P. Perdikaris, and G. E. Karniadakis, "Physics-informed neural networks: A deep learning framework for solving forward and inverse problems involving nonlinear partial differential equations," *J. Comput. Phys.*, vol. 378, pp. 686–707, 2019.

[8] G. E. Karniadakis, I. G. Kevrekidis, L. Lu, P. Perdikaris, S. Wang, and L. Yang, "Physics-informed machine learning," *Nat. Rev. Phys.*, vol. 3, no. 6, pp. 422–440, 2021, doi: 10.1038/s42254-021-00314-5.

[9] S. Chen, S. Cai, T. Chen, C. Xu, and J. Chu, "Neural observer with Lyapunov stability guarantee for uncertain nonlinear systems," *IEEE Trans. Neural Netw. Learn. Syst.*, vol. 35, no. 8, pp. 11527–11541, Aug. 2024.

[10] A. Farkane, M. Boutayeb, M. Oudani, and M. Ghogho, "An adaptive physics-informed neural network observer for state estimation in nonlinear dynamical systems," *Eng. Appl. Artif. Intell.*, vol. 162, Art. no. 112655, 2025, doi: 10.1016/j.engappai.2025.112655.

[11] Y. Marani, I. Filho, T. Al-Naffouri, and T. M. Laleg-Kirati, "Unsupervised physics-informed neural network-based nonlinear observer design for autonomous systems using contraction analysis," in *Proc. 23rd Eur. Control Conf. (ECC)*, Thessaloniki, Greece, Jun. 2025.

[12] J. Liu, Y. Meng, M. Fitzsimmons, and R. Zhou, "Physics-informed neural network Lyapunov functions: PDE characterization, learning, and verification," *Automatica*, vol. 175, Art. no. 112193, 2025, doi: 10.1016/j.automatica.2025.112193.

[13] Z. Wang, J. Liu, S. Chen, C. Xu, and S. Cai, "Learning provable neural network observer for uncertain dynamical systems," arXiv:2609.30819, 2026.

[14] M. U. B. Niazi, J. Cao, M. Barreau, and K. H. Johansson, "KKL observer synthesis for nonlinear systems via physics-informed learning," arXiv:2501.11655, 2025.

[15] S. Diamond and S. Boyd, "CVXPY: A Python-embedded modeling language for convex optimization," *J. Mach. Learn. Res.*, vol. 17, no. 83, pp. 1–5, 2016.

[16] A. Agrawal, R. Verschueren, S. Diamond, and S. Boyd, "A rewriting system for convex optimization problems," *J. Control Decis.*, vol. 5, no. 1, pp. 42–60, 2018.

[17] P. J. Goulart and Y. Chen, "Clarabel: An interior-point solver for conic programs with quadratic objectives," arXiv:2405.12762, 2024.

| Ref. | Status | What was compared, and with what |
|:--:|:--:|:--|
| [1] | verified | title, volume, issue, pages, year against the Crossref record (earlier session) |
| [2] | verified | same, Crossref |
| [3] | verified, city assumed | authors, title, publisher, year, series volume 15 on the Stanford book page. The page does not state the city. Philadelphia is SIAM's address. |
| [4] | verified | Crossref |
| [5] | verified | library catalogue record: Prentice-Hall, Englewood Cliffs, N.J., 1979, x + 357 pages |
| [6] | verified | the author's copy of the paper: IEEE Trans. Neural Netw., vol. 9, no. 5, Sept. 1998, first page 987; last page 1000 from the running headers |
| [7] | verified | Crossref, DOI resolves to J. Comput. Phys. 378 |
| [8] | verified | Princeton bibtex export (volume 3, pages 422–440, DOI 10.1038/s42254-021-00314-5); issue 6 from a reference list in the project |
| [9] | verified | the project PDF: page header 11527 on the first page, 11541 on the last page (references [26]–[40]); published online 10 April 2023, issue date 6 Aug 2024 |
| [10] | verified | the project PDF: journal title, volume 162, article 112655, DOI |
| [11] | partly verified | authors, title, 23rd ECC, Thessaloniki, 24–27 June 2025 and ISBN confirmed in the project PDF. **Page range not confirmed.** The paper's second page carries the footer 2327, so it probably starts at 2326. dblp and ResearchGate could not be fetched. Add the pages from IEEE Xplore. |
| [12] | verified | the project PDF: Automatica 175 (2025) 112193 |
| [13] | verified, corrected | arXiv abstract page (v2, 14 Oct 2026; first submitted 25 Sep 2026). The NeurIPS 2026 poster page lists the same title and authors but writes the third author "Chen Song". The arXiv spelling "Song Chen" is used. The paper is a NeurIPS 2026 poster (10 Dec 2026), so check for a proceedings entry before submission. Earlier drafts had "C. Song". |
| [14] | verified | arXiv page: authors in the order Niazi, Cao, Barreau, Johansson; submitted 20 Jan 2025. No journal line found. |
| [15] | verified | CVXPY documentation page "Citing CVXPY" |
| [16] | verified | same page |
| [17] | verified | arXiv abstract page: title, authors, submitted 21 May 2024. No journal line. |

Two cautions on the reference list. First, the novelty sentence in the introduction rests on abstract-level reading of [13] and [14]. Reference [13] is a recent NeurIPS paper on a provable neural observer, which is the closest competitor to our claim, so read it in full before the sentence goes to a reviewer. Second, the arXiv title of [10] differs from the journal title; the journal version is cited.
