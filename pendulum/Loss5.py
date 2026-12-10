"""Loss5.py -- loss for the pendulum: nonlinear residual + the merged certificate (single multiplier tau, trainable)."""
import math, torch

def lmi_matrix_torch(P, R, A0, C, Dw, H, E, ell, gamma, tau, sigma):
    """Merged certificate (6x6) for one R (n,p) or a batch (N,n,p):
       [[A0'P+PA0-C'R'-RC+2 sigma P+tau ell^2 E'E, -R Dw, -P, P H],[., -g^2 I, 0, 0],[., 0, -g^2 I, 0],[., 0, 0, -tau]]"""
    single = (R.dim() == 2)
    if single: R = R.unsqueeze(0)
    N, n, p = R.shape; w = Dw.shape[1]; dt = P.dtype; dv = P.device
    I = torch.eye(n, dtype=dt, device=dv)
    RC = torch.einsum("Nnp,pm->Nnm", R, C)
    M11 = (A0.T @ P + P @ A0 + 2*sigma*P + tau*ell**2*(E.T @ E)).unsqueeze(0) - RC.transpose(1, 2) - RC
    M12 = -torch.einsum("Nnp,pw->Nnw", R, Dw)
    M13 = -P.unsqueeze(0).expand(N, -1, -1)
    M14 = (P @ H).unsqueeze(0).expand(N, -1, -1)
    z = lambda a, c: torch.zeros(N, a, c, dtype=dt, device=dv)
    M22 = (-(gamma**2)*torch.eye(w, dtype=dt, device=dv)).unsqueeze(0).expand(N, -1, -1)
    M33 = (-(gamma**2)*I).unsqueeze(0).expand(N, -1, -1)
    M44 = (-tau*torch.ones(1, 1, dtype=dt, device=dv)).unsqueeze(0).expand(N, -1, -1)
    row1 = torch.cat([M11, M12, M13, M14], 2)
    row2 = torch.cat([M12.transpose(1, 2), M22, z(w, n), z(w, 1)], 2)
    row3 = torch.cat([M13.transpose(1, 2), z(n, w), M33, z(n, 1)], 2)
    row4 = torch.cat([M14.transpose(1, 2), z(1, w), z(1, n), M44], 2)
    M = torch.cat([row1, row2, row3, row4], 1)
    return M.squeeze(0) if single else M

def hinge(M, delta):
    eigs = torch.linalg.eigvalsh(M if M.dim() == 3 else M.unsqueeze(0))
    viol = torch.relu(eigs + delta).pow(2).sum(dim=1)
    return viol.mean() + viol.max(), eigs.max(dim=1).values.max()

def compute_L_res(net, t, x0id, y, u, A0, B, C, g):
    x_hat = net.x_hat(t, x0id)
    dxdt = torch.cat([torch.autograd.grad(x_hat[:, i].sum(), t, create_graph=True)[0] for i in range(net.n)], 1)
    r = y - x_hat @ C.T
    L = net.L(t, r)
    corr = torch.einsum("Nnp,Np->Nn", L, r)
    nl = torch.zeros_like(x_hat); nl[:, 1] = g*torch.sin(x_hat[:, 0])
    res = dxdt - x_hat @ A0.T - nl - u @ B.T - corr
    return (res**2).sum(1).mean(), r

def compute_L_cert(net, P, R, A0, C, Dw, H, E, ell, gamma, sigma, delta):
    return hinge(lmi_matrix_torch(P, R, A0, C, Dw, H, E, ell, gamma, net.tau(), sigma), delta)

def compute_total_loss(net, t_col, x0id_col, y_col, u_col, A0, B, C, Dw, H, E, ell, g, sigma, gamma,
                       w_cert=100., w_res=1., delta=0.1):
    """L = w_cert L_cert + w_res L_res.  No data term; the true state never enters."""
    P = net.P()
    L_res, r_col = compute_L_res(net, t_col, x0id_col, y_col, u_col, A0, B, C, g)
    R = net.R(t_col, r_col)
    L_cert, margin = compute_L_cert(net, P, R, A0, C, Dw, H, E, ell, gamma, sigma, delta)
    total = w_cert*L_cert + w_res*L_res
    return total, dict(cert=L_cert.item(), res=L_res.item(), margin=margin.item())
