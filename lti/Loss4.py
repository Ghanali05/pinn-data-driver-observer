"""
Loss4.py   (merged certificate, no data term)
-----------------------------------------------------------------
    L(theta) = w_cert * L_cert + w_res * L_res

L_cert penalises the eigenvalues of the single merged matrix M(P, R(t_i, r_i), sigma, gamma) at every
collocation point (see System4.py); L_res is the observer residual. The true state never enters.

NOTATION
    r  lowercase : innovation  y - C x_hat
    R  uppercase : network output, R = P L_theta
-----------------------------------------------------------------
"""

import torch


def lmi_matrix_torch(P, R, A, C, Dw, gamma, sigma):
    """
    [ A'P+PA-C'R'-RC+2 sigma P   -R Dw    -P   ]
    [        -Dw'R'              -g^2 I    0   ]  <= 0
    [          -P                  0     -g^2 I]
    P:(n,n)  R:(N,n,p) batched or (n,p) single.
    """
    single = (R.dim() == 2)
    if single:
        R = R.unsqueeze(0)
    N = R.shape[0]
    n = A.shape[0]
    p_w = Dw.shape[1]
    base11 = A.T @ P + P @ A + 2.0 * sigma * P
    RC = torch.einsum("Nnp,pm->Nnm", R, C)
    M11 = base11.unsqueeze(0) - RC.transpose(1, 2) - RC
    M12 = -torch.einsum("Nnp,pw->Nnw", R, Dw)
    M13 = -P.unsqueeze(0).expand(N, -1, -1)
    M21 = M12.transpose(1, 2)
    M22 = -(gamma ** 2) * torch.eye(p_w, dtype=P.dtype, device=P.device).unsqueeze(0).expand(N, -1, -1)
    M23 = torch.zeros(N, p_w, n, dtype=P.dtype, device=P.device)
    M32 = torch.zeros(N, n, p_w, dtype=P.dtype, device=P.device)
    M33 = -(gamma ** 2) * torch.eye(n, dtype=P.dtype, device=P.device).unsqueeze(0).expand(N, -1, -1)
    top = torch.cat([M11, M12, M13], dim=2)
    mid = torch.cat([M21, M22, M23], dim=2)
    bot = torch.cat([M13.transpose(1, 2), M32, M33], dim=2)
    M = torch.cat([top, mid, bot], dim=1)
    return M.squeeze(0) if single else M


def compute_L_cert(P, R, A, C, Dw, gamma, sigma, delta=0.1):
    """Eigenvalue penalty h_delta, mean over points + worst point. Returns (loss, margin); margin < 0 => certified."""
    M = lmi_matrix_torch(P, R, A, C, Dw, gamma, sigma)
    if M.dim() == 2:
        M = M.unsqueeze(0)
    eigs = torch.linalg.eigvalsh(M)
    viol = torch.relu(eigs + delta).pow(2).sum(dim=1)
    loss = viol.mean() + viol.max()
    margin = eigs.max(dim=1).values.max()
    return loss, margin


def compute_L_res(net, t, x0id, y, u, A, B, C):
    x_hat = net.x_hat(t, x0id)
    cols = []
    for i in range(net.n):
        gi = torch.autograd.grad(x_hat[:, i].sum(), t, create_graph=True)[0]
        cols.append(gi)
    dxdt = torch.cat(cols, dim=1)
    r = y - x_hat @ C.T
    L = net.L(t, r)
    corr = torch.einsum("Nnp,Np->Nn", L, r)
    res = dxdt - x_hat @ A.T - u @ B.T - corr
    return (res ** 2).sum(dim=1).mean(), r


def compute_total_loss(net, t_col, x0id_col, y_col, u_col, A, B, C, Dw, sigma, gamma,
                       w_cert=100.0, w_res=1.0, use_res=True, delta=0.1):
    P = net.P()
    if use_res:
        L_res, r_col = compute_L_res(net, t_col, x0id_col, y_col, u_col, A, B, C)
    else:
        with torch.no_grad():
            r_col = y_col - net.x_hat(t_col, x0id_col) @ C.T
        L_res = torch.zeros((), device=P.device)
    R = net.R(t_col, r_col)
    L_cert, margin = compute_L_cert(P, R, A, C, Dw, gamma, sigma, delta)
    total = w_cert * L_cert + w_res * L_res
    return total, {"cert": L_cert.item(), "res": L_res.item(), "margin": margin.item()}
