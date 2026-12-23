import torch
import torch.nn.functional as F

DENSE_MAX = 64                    # up to this many variables the pairs of the pair loss are taken at once


def forecast_loss(pred, true, freq=0.0):
    """The forecast loss: the MSE or, with freq = b > 0, (1 - b) MSE + b mean |F(e)| (FreDF, Wang et al., ICLR 2025):
    F the orthonormal DFT of the error e = pred - true over the horizon (dim 1 of [B, H, C]), the mean over the
    frequency bins (rfft), the variables and the batch. The DC bin is one of H / 2 + 1 bins, so a level error over a
    long horizon weighs less than in the MSE."""
    loss = F.mse_loss(pred, true)
    if freq > 0:
        loss = (1 - freq) * loss + freq * torch.fft.rfft(pred - true, dim=1, norm="ortho").abs().mean()
    return loss


def pair_loss(pred, true, neighbours):
    """The pair loss: mean |e_i(t) - e_j(t)| over the k neighbours j of every variable i, the steps t of the horizon and
    the batch (e = pred - true [B, H, C]; neighbours [C, k]). It asks a variable and its neighbours to err alike: the
    penalty of CvLoss on the synchronous differences between the errors of two variables, on the selected pairs only.
    Above DENSE_MAX variables the pairs are taken one neighbour slot at a time (the same loss, less memory)."""
    e = pred - true
    if e.shape[-1] <= DENSE_MAX:
        return (e.unsqueeze(-1) - e[:, :, neighbours]).abs().mean()                      # [B, H, C, k]
    k = neighbours.shape[1]
    return sum((e - e.index_select(2, neighbours[:, m])).abs().mean() for m in range(k)) / k
