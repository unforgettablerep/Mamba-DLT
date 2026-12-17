"""Closed-form anchor of DLTNet (src/model/DLTNet.py, --dn_anchor probe): the cycle and the linear map the model starts
from, fitted on the training split before training.

On the standardised series of the training split, the cycle of every variable [C, W] is its mean at every phase (row mod
W, W the period of the dataset; none for W = 1). With the cycle taken out of the series, a ridge regression shared by the
variables maps the window [T] (and a constant) to the horizon [H], under the model's window normalisation (--use_norm 1:
the window's mean and standard deviation, as RevIN, weighted so that the loss is the MSE on the standardised scale;
--use_norm 0: the standardised scale itself). The model starts as this linear forecaster: its linear map and cycle are
these, and its MLP, neighbour mixer and transfer are corrections that start at zero.
"""
import numpy as np

MAX_ROWS = 2_000_000           # training windows x variables of the regression; more are subsampled by a stride


def cycle_means(values, offset, W):
    """the mean of every variable at every phase (offset + row) mod W: [C, W]; zeros where a phase has no row"""
    phase = (offset + np.arange(len(values))) % W
    out = np.zeros((values.shape[1], W))
    for p in range(W):
        rows = values[phase == p]
        if len(rows):
            out[:, p] = rows.mean(0)
    return out


def residual(values, offset, cycle):
    """the series with the cycle taken out (cycle None: unchanged)"""
    if cycle is None:
        return values
    return values - cycle[:, (offset + np.arange(len(values))) % cycle.shape[1]].T


def windows(series, T, H, stride, size=64):
    """(x [n, T], y [n, H]) of the windows of a series [rows, C], every stride-th window, all variables"""
    if len(series) < T + H:
        return
    sw = np.lib.stride_tricks.sliding_window_view(series, T + H, axis=0)[::stride]      # [N, C, T + H]
    for i in range(0, len(sw), size):
        flat = sw[i:i + size].reshape(-1, T + H)
        yield flat[:, :T], flat[:, T:]


def features(x, norm):
    """(features [n, T + 1] with a constant, shift [n, 1], scale [n, 1]): the statistics of the model's forward pass"""
    if norm:
        mu, sd = x.mean(1, keepdims=True), x.std(1, ddof=1, keepdims=True) + 1e-5
    else:
        mu, sd = np.zeros_like(x[:, :1]), np.ones_like(x[:, :1])
    return np.concatenate([(x - mu) / sd, np.ones_like(x[:, :1])], axis=1), mu, sd


def stride_for(rows, C, T, H):
    return max(1, int(np.ceil(max(0, rows - T - H + 1) * C / MAX_ROWS)))


def fit(series, T, H, norm, stride, ridge=1e-4):
    """ridge regression [T + 1, H] of the windows of a residual series"""
    xtx, xty = np.zeros((T + 1, T + 1)), np.zeros((T + 1, H))
    for x, y in windows(series, T, H, stride):
        f, mu, sd = features(x, norm)
        fw = f * sd ** 2                                                   # weights: the loss on the standardised scale
        xtx += fw.T @ f
        xty += fw.T @ ((y - mu) / sd)
    lam = ridge * np.trace(xtx) / (T + 1)
    return np.linalg.solve(xtx + lam * np.eye(T + 1), xty)


def mse(series, T, H, norm, weights, stride=1):
    """MSE of a fitted regression on the windows of a residual series (standardised scale)"""
    s, n = 0.0, 0
    for x, y in windows(series, T, H, stride):
        f, mu, sd = features(x, norm)
        s += float((((f @ weights) * sd + mu - y) ** 2).sum())
        n += y.size
    return s / n if n else float("nan")


def probe(train, offset, T, H, W, norm=True):
    """the anchor {"cycle": [C, W] or None, "weight": [H, T], "bias": [H], "train_mse": float} of the standardised training
    series [rows, C] (offset: the row of its first step in the whole series), with the window normalisation or without"""
    train = np.asarray(train, dtype=np.float64)
    cycle = cycle_means(train, offset, W) if W > 1 else None
    r = residual(train, offset, cycle)
    stride = stride_for(len(r), r.shape[1], T, H)
    w = fit(r, T, H, norm, stride)
    return {"cycle": cycle, "weight": w[:T].T.copy(), "bias": w[T].copy(), "train_mse": mse(r, T, H, norm, w, stride)}
