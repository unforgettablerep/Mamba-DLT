"""Forward lead-lag transfer of DLTNet (src/model/DLTNet.py).

For a leader j of a variable i at lag tau, the change of i from the last observed step T - 1 to T - 1 + h follows the
change of j over the same span shifted by tau:
    f_i(h) = sum_j sum_tau K_ij(tau) [x_j(T - 1 + h - tau) - x_j(T - 1 - tau)],   h = 1..H,
where x_j is the window of j continued by its base forecast. The change of j splits at T - 1 into
    xo_j: the window held at its last value over the horizon (the observed part of the change),
    d_j:  0 over the window, the base forecast minus the last value over the horizon (the predicted part),
x_j = xo_j + d_j, so f = f_obs + f_pred with the same kernel applied to xo and d. For tau >= h the change of j lies in
the window and f_pred has no term; for lag 0 the observed part is 0 and f is the forecast change of j.
"""
import numpy as np
import torch
import torch.nn.functional as F

TRANSFERS = ("none", "basis", "shift", "lag0")
PARTS = ("both", "obs", "pred")
TRAININGS = ("joint", "twostage")


def log_lag_basis(L):
    """Lag kernels with onsets 0, 1, 2, 4, ... (the powers of two up to L), each a decaying exponential with half its
    onset as scale (at least 1 step), unit norm: [R, L + 1] with R = 2 + floor(log2 L). Unlike the lag basis of
    the DLT branch (onsets 0, 0.2 L, 0.4 L, 0.6 L) it leaves no lag between 1 and L uncovered."""
    if L < 1:
        raise ValueError("log_lag_basis needs L >= 1, got {}".format(L))
    onsets = torch.tensor([0.0] + [float(2 ** m) for m in range(int(np.log2(L)) + 1)])
    tau = torch.arange(L + 1).float()
    scales = (0.5 * onsets).clamp(min=1.0)
    phi = torch.exp(-(tau[None] - onsets[:, None]).clamp(min=0) / scales[:, None]) * (tau[None] >= onsets[:, None])
    return phi / phi.norm(dim=1, keepdim=True)


def split_trajectories(xn, y0):
    """xo, d [B, C, T + H] of the module docstring from the window xn [B, C, T] and the base forecast y0 [B, C, H]."""
    B, C, T = xn.shape
    H = y0.shape[-1]
    last = xn[..., -1:]
    xo = torch.cat([xn, last.expand(B, C, H)], dim=-1)
    d = torch.cat([xn.new_zeros(B, C, T), y0 - last], dim=-1)
    return xo, d


def basis_increments(x, phi, T):
    """u_r(h) = sum_tau phi_r(tau) [x(T - 1 + h - tau) - x(T - 1 - tau)] for every variable of x [B, C, T + H] and every
    kernel of phi [R, L + 1] (L < T): [B, C, R, H]. One convolution over the steps T - 1 - L .. T - 1 + H."""
    B, C, _ = x.shape
    R, taps = phi.shape
    if taps > T:
        raise ValueError("the lag kernels need L < T (L + 1 = {}, T = {})".format(taps, T))
    seg = x[..., T - taps:].reshape(B * C, 1, -1)
    z = F.conv1d(seg, phi.flip(-1).unsqueeze(1)).view(B, C, R, -1)          # sum_tau phi(tau) x(t - tau), t = T - 1 .. T - 1 + H
    return z[..., 1:] - z[..., :1]


def shift_increments(x, lag, T):
    """u(h) = x(T - 1 + h - p) - x(T - 1 - p) for x [B, C, T + H] gathered for the targets ([B, C, ...] = the source of
    every target) at their lags p [C] (0 <= p < T): [B, C, H]."""
    B, C, TH = x.shape
    h = torch.arange(1, TH - T + 1, device=x.device)
    ahead = torch.gather(x, 2, (T - 1 + h[None] - lag[:, None]).unsqueeze(0).expand(B, -1, -1))
    now = torch.gather(x, 2, (T - 1 - lag)[None, :, None].expand(B, -1, 1))
    return ahead - now


DENSE_MAX = 64                    # up to this many variables the pairs are summed as one batched product of a dense C x C map


def observed_basis(xn, phi, H):
    """basis_increments of xo (the window held at its last value) for h = 1..H: [B, C, R, H]. From h = L on every term
    is the held value, so only the first min(H, L) steps are computed."""
    B, C, T = xn.shape
    n = min(H, phi.shape[1] - 1)
    u = basis_increments(torch.cat([xn, xn[..., -1:].expand(B, C, n)], dim=-1), phi, T)
    if H > n:
        u = torch.cat([u, u[..., -1:].expand(B, C, phi.shape[0], H - n)], dim=-1)
    return u


def predicted_basis(dd, phi):
    """basis_increments of d (0 over the window, then the forecast changes dd [B, C, H]): sum_{tau < h} phi(tau) dd(h - tau),
    a causal convolution of dd: [B, C, R, H]"""
    B, C, H = dd.shape
    R, taps = phi.shape
    z = F.conv1d(F.pad(dd, (taps - 1, 0)).reshape(B * C, 1, -1), phi.flip(-1).unsqueeze(1))
    return z.view(B, C, R, H)


class _GatherCombine(torch.autograd.Function):
    """combine() above DENSE_MAX variables: f[b, i] = sum_m coef[b, i, m] . u[b, idx[i, m]], one neighbour slot m at a
    time. The backward pass gathers the sources again instead of keeping the k gathered copies of u, so training needs
    the memory of u, not k times it (Traffic, ECL and PEMS07 at long horizons)."""

    @staticmethod
    def forward(ctx, u, coef, idx):
        # u [B, C, R, H], coef [B, C, k, R], idx [C, k] -> [B, C, H]
        ctx.save_for_backward(u, coef, idx)
        out = u.new_zeros(u.shape[0], u.shape[1], u.shape[3])
        for m in range(idx.shape[1]):
            out += torch.matmul(coef[:, :, m].unsqueeze(-2), u.index_select(1, idx[:, m])).squeeze(-2)
        return out

    @staticmethod
    def backward(ctx, g):
        u, coef, idx = ctx.saved_tensors
        gu = torch.zeros_like(u) if ctx.needs_input_grad[0] else None
        gc = torch.empty_like(coef) if ctx.needs_input_grad[1] else None
        for m in range(idx.shape[1]):
            if gc is not None:
                gc[:, :, m] = torch.matmul(u.index_select(1, idx[:, m]), g.unsqueeze(-1)).squeeze(-1)
            if gu is not None:
                gu.index_add_(1, idx[:, m], coef[:, :, m].unsqueeze(-1) * g.unsqueeze(-2))
        return gu, gc, None


def combine(u, idx, coef):
    """f_i(h) = sum_m sum_r coef[i, m, r] u[idx[i, m], r](h) for the per-source increments u [B, C, R, H] and the
    coefficients coef [(B,) C, k, R]: [B, C, H]"""
    B, C, R, H = u.shape
    k = idx.shape[1]
    if C <= DENSE_MAX:
        lead = coef.shape[:-3]
        A = coef.new_zeros(*lead, C, C, R).scatter(-2, idx[..., None].expand(*lead, C, k, R), coef)
        return torch.matmul(A.reshape(*lead, C, C * R), u.reshape(B, C * R, H))
    return _GatherCombine.apply(u, coef.expand(B, C, k, R), idx)


def observed_transfer(xn, phi, H, idx, coef):
    """f_obs [B, C, H] = combine(observed_basis(xn, phi, H), idx, coef). Above DENSE_MAX variables the held steps
    h >= L, whose increments all equal those of step L, are combined once and repeated (the same values)."""
    n = phi.shape[1] - 1
    if xn.shape[1] <= DENSE_MAX or H <= n:
        return combine(observed_basis(xn, phi, H), idx, coef)
    f = combine(observed_basis(xn, phi, n), idx, coef)
    return torch.cat([f, f[..., -1:].expand(*f.shape[:-1], H - n)], dim=-1)


def transfer(x, T, idx, coef, phi=None, lag=None):
    """f_i(h) = sum_m sum_r coef[i, m, r] u_r,idx[i, m](h) (basis kernels phi), or sum_m coef[i, m] u_idx[i, m](h) at the
    lags lag [C, k] (one tap per pair); x [B, C, T + H] (xo or d), idx [C, k], coef [(B,) C, k, R] or [(B,) C, k]: [B, C, H].
    The reference form of the two parts (the model uses observed_basis / predicted_basis and combine for the kernels)."""
    if phi is not None:
        return combine(basis_increments(x, phi, T), idx, coef)
    out = 0
    for m in range(idx.shape[1]):
        u = shift_increments(x[:, idx[:, m]], lag[:, m], T)                  # [B, C, H]
        out = out + u * coef[..., m, None]
    return out
