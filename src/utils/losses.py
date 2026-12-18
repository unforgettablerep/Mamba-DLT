import torch
import torch.nn.functional as F

from src.layers.DLTNet_layers import DENSE_MAX


def forecast_loss(pred, true, freq=0.0):
    """The forecast loss: the MSE or, with freq = b > 0, (1 - b) MSE + b mean |F(e)| (FreDF, Wang et al., ICLR 2025):
    F the orthonormal DFT of the error e = pred - true over the horizon (dim 1 of [B, H, C]), the mean over the
    frequency bins (rfft), the variables and the batch. The DC bin is one of H / 2 + 1 bins, so a level error over a
    long horizon weighs less than in the MSE."""
    loss = F.mse_loss(pred, true)
    if freq > 0:
        loss = (1 - freq) * loss + freq * torch.fft.rfft(pred - true, dim=1, norm="ortho").abs().mean()
    return loss


def lag_residual_loss(pred, true, neighbours, lags):
    """The lag-aligned residual loss: mean |e_i(t) - e_j(t - tau_ij)| over the k neighbours j of every variable i and the
    horizon steps t >= tau_ij (e = pred - true [B, H, C]; neighbours, lags [C, k]: the selected pairs and their peak
    lags). Above DENSE_MAX variables the pairs are taken one neighbour slot at a time (the same loss, less memory)."""
    e = pred - true
    B, H, C = e.shape
    k = neighbours.shape[1]
    src = torch.arange(H, device=e.device)[None, None, :] - lags[:, :, None]          # [C, k, H]
    valid = (src >= 0).to(e.dtype)
    count = (B * valid.sum()).clamp(min=1)
    if C <= DENSE_MAX:
        ej = e[:, src.clamp(min=0), neighbours[:, :, None].expand(C, k, H)]           # [B, C, k, H]: e_j(t - tau_ij)
        ei = e.permute(0, 2, 1)[:, :, None, :]                                          # [B, C, 1, H]
        return ((ei - ej).abs() * valid).sum() / count
    total = 0
    for m in range(k):
        ej = e.index_select(2, neighbours[:, m])                                        # [B, H, C]: e of the m-th neighbour
        ej = torch.gather(ej, 1, src[:, m].clamp(min=0).T[None].expand(B, H, C))        # at t - tau
        total = total + ((e - ej).abs() * valid[:, m].T).sum()
    return total / count
