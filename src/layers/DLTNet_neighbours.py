"""The neighbours of every variable in DLTNet (src/model/DLTNet.py), chosen on the training split: the k other variables
that move with it inside the look-back windows. The series without their cycle are normalised window by window, as the
model normalises its input, and the neighbours are the variables with the largest absolute correlation inside the
windows, averaged over the windows (window_corr): they are chosen on what the neighbour mixer reads. The mixer attends to
them, and the pair loss (src/utils/losses.py) compares their errors. Three controls: the variables whose first differences
correlate most, step by step (diff, diff_corr), k other variables drawn at random (random), and all other variables (all).
"""
import numpy as np
import torch

from src.layers.DLTNet_anchor import residual

NEIGHBOUR_MODES = ("window", "diff", "random", "all")


def as_tensor(values, device):
    """values as a float64 tensor on the device (mps has no float64: the CPU)"""
    dev = torch.device(device)
    return torch.as_tensor(np.asarray(values), dtype=torch.float64, device="cpu" if dev.type == "mps" else dev)


def window_corr(series, seq_len, device="cpu"):
    """The correlation of every pair of variables inside the windows of seq_len steps of the series [rows, C], averaged over
    the windows (one every half window), each normalised as by the model's forward pass: [C, C]"""
    x = as_tensor(series, device)
    starts = range(0, max(1, len(x) - seq_len + 1), max(1, seq_len // 2))
    total = torch.zeros(x.shape[1], x.shape[1], dtype=x.dtype, device=x.device)
    for i in starts:
        w = x[i:i + seq_len]
        w = (w - w.mean(0)) / (w.std(0) + 1e-5)
        total += w.T @ w / (len(w) - 1)
    return total / len(starts)


def diff_corr(series, device="cpu"):
    """The correlation of the first differences of every pair of variables of the series [rows, C], step by step: [C, C]"""
    x = torch.diff(as_tensor(series, device), dim=0)
    x = (x - x.mean(0)) / (x.std(0, unbiased=False) + 1e-8)
    return x.T @ x / len(x)


def closeness(values, mode="window", max_len=8000, seq_len=96, cycle=None, steps=0, device="cpu"):
    """How close every pair of variables is on the last max_len steps of the training split values [rows, C]: the absolute
    correlation inside the windows of seq_len steps of the series without the cycle [C, W] (steps: the phase of the rows,
    src/layers/DLTNet_anchor.py residual), or that of the first differences (diff): [C, C]"""
    if mode == "diff":
        return diff_corr(np.asarray(values)[-(max_len + 1):], device).abs()
    return window_corr(residual(np.asarray(values), steps, cycle)[-max_len:], seq_len, device).abs()


@torch.no_grad()
def select_neighbours(values, k, mode="window", seed=0, **rule):
    """The neighbours [C, k] of every variable, chosen on the training split values [rows, C]: the k closest variables, the
    closest first (window, diff; all: with k = C - 1), or k others drawn at random (random); rule: the other arguments of
    closeness"""
    if mode == "random":
        C = np.asarray(values).shape[1]
        gen = torch.Generator().manual_seed(int(seed))
        others = [[j for j in range(C) if j != i] for i in range(C)]
        return torch.tensor([[others[i][j] for j in torch.randperm(C - 1, generator=gen)[:k].tolist()] for i in range(C)], dtype=torch.long).view(C, k)
    corr = closeness(values, mode, **rule)
    corr.fill_diagonal_(-float("inf"))
    return torch.argsort(corr, dim=1, descending=True)[:, :k]
