"""Neighbour selection of the DLT lag branch, as DLTNet (src/model/DLTNet.py) uses it: for every variable the k
sources with the largest |CCF| over lags 0..L of the first differences on the training split, with each pair's
peak lag."""
import numpy as np
import torch

NEIGHBOUR_MODES = ("ccf", "random", "all")


def diff_standardise(train_values, max_len, device):
    """First differences of the last max_len training steps, standardised per variable (float64)."""
    dev = torch.device(device)
    if dev.type == "mps":
        dev = torch.device("cpu")
    x = torch.as_tensor(np.asarray(train_values), dtype=torch.float64, device=dev)
    x = torch.diff(x, dim=0)[-max_len:]
    return (x - x.mean(0)) / (x.std(0, unbiased=False) + 1e-8)


def abs_ccf(x, tau):
    # |corr(dx_i(t), dx_j(t - tau))|: [C_target, C_source]
    n = x.shape[0]
    return (x[tau:].T @ x[:n - tau]).abs() / (n - tau)


@torch.no_grad()
def select_neighbours(train_values, k, L, max_len=8000, device="cpu", mode="ccf", seed=0):
    """Top-k sources per target by max_tau |CCF| (tau = 0..L) on the training split; returns idx [C, k] and peak lag [C, k]."""
    x = diff_standardise(train_values, max_len, device)
    n, C = x.shape
    best = torch.full((C, C), -1.0, dtype=torch.float64, device=x.device)
    blag = torch.zeros((C, C), dtype=torch.long, device=x.device)
    for tau in range(L + 1):
        c = abs_ccf(x, tau)
        upd = c > best
        best[upd] = c[upd]
        blag[upd] = tau
    best.fill_diagonal_(-float("inf"))
    if mode == "random":
        gen = torch.Generator().manual_seed(int(seed))
        others = [[j for j in range(C) if j != i] for i in range(C)]
        idx = torch.tensor([[others[i][j] for j in torch.randperm(C - 1, generator=gen)[:k].tolist()] for i in range(C)], dtype=torch.long, device=x.device)
    else:
        idx = torch.argsort(best, dim=1, descending=True)[:, :k]
    lag = torch.gather(blag, 1, idx)
    return idx, lag
