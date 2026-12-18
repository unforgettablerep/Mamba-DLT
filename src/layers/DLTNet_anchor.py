"""Closed-form anchor of DLTNet (src/model/DLTNet.py, --dn_anchor probe): the cycle and the linear map the model starts
from, fitted on the training split before training.

On the standardised series of the training split, the cycle of every variable [C, W] is its mean at every phase (row mod
W, W the period of the dataset; none for W = 1). With the cycle taken out of the series, a ridge regression shared by the
variables maps the window [T] (and a constant) to the horizon [H], under the model's window normalisation (--use_norm 1:
the window's mean and standard deviation, as RevIN, weighted so that the loss is the MSE on the standardised scale;
--use_norm 0: the standardised scale itself). The model starts as this linear forecaster: its linear map and cycle are
these, and its MLP, neighbour mixer and transfer are corrections that start at zero.

With ncycle (--dn_ncycle fit), a second cycle [C, W] lies in the normalised window, as CycleNet's: taken out of the
normalised window and added to the normalised forecast, it scales with the window's standard deviation (a daily cycle
whose amplitude changes with the season), while the first stays fixed on the standardised scale (a cycle that holds
when the window is flat, as at night). It is fitted with the linear map by alternating ridge regressions: the forecast
is linear in the cycle when the map is fixed, and in the map when the cycle is fixed. It starts at zero, so that every
round lowers the loss of the training windows below the anchor's without it.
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


def windows(series, offset, T, H, stride, W, size=64):
    """(x [n, T], y [n, H], variable [n], phase [n]) of the windows of a series [rows, C] whose first row lies at offset,
    every stride-th window, all variables; the phase of a window: (offset + its first step) mod W"""
    if len(series) < T + H:
        return
    C = series.shape[1]
    sw = np.lib.stride_tricks.sliding_window_view(series, T + H, axis=0)[::stride]      # [N, C, T + H]
    for i in range(0, len(sw), size):
        blk = sw[i:i + size]
        flat = blk.reshape(-1, T + H)
        start = (offset + (i + np.arange(len(blk))) * stride) % W
        yield flat[:, :T], flat[:, T:], np.tile(np.arange(C), len(blk)), np.repeat(start, C)


def gather(ncycle, var, phase, start, length):
    """the segments [n, length] of a cycle [C, W] from (phase + start) mod W, for the variables var [n]"""
    return ncycle[var[:, None], (phase[:, None] + start + np.arange(length)) % ncycle.shape[1]]


def features(x, norm):
    """(features [n, T + 1] with a constant, shift [n, 1], scale [n, 1]): the statistics of the model's forward pass"""
    if norm:
        mu, sd = x.mean(1, keepdims=True), x.std(1, ddof=1, keepdims=True) + 1e-5
    else:
        mu, sd = np.zeros_like(x[:, :1]), np.ones_like(x[:, :1])
    return np.concatenate([(x - mu) / sd, np.ones_like(x[:, :1])], axis=1), mu, sd


def stride_for(rows, C, T, H):
    return max(1, int(np.ceil(max(0, rows - T - H + 1) * C / MAX_ROWS)))


def fit(series, T, H, norm, stride, ridge=1e-4, ncycle=None, offset=0):
    """ridge regression [T + 1, H] of the windows of a residual series (ncycle [C, W]: with that cycle of the normalised
    window, whose first step lies at offset)"""
    xtx, xty = np.zeros((T + 1, T + 1)), np.zeros((T + 1, H))
    W = 1 if ncycle is None else ncycle.shape[1]
    for x, y, var, ph in windows(series, offset, T, H, stride, W):
        f, mu, sd = features(x, norm)
        t = (y - mu) / sd
        if ncycle is not None:
            f[:, :T] -= gather(ncycle, var, ph, 0, T)
            t = t - gather(ncycle, var, ph, T, H)
        fw = f * sd ** 2                                                   # weights: the loss on the standardised scale
        xtx += fw.T @ f
        xty += fw.T @ t
    lam = ridge * np.trace(xtx) / (T + 1)
    return np.linalg.solve(xtx + lam * np.eye(T + 1), xty)


def fit_ncycle(series, offset, T, H, W, weights, stride, norm, ridge=1e-4):
    """the cycle of the normalised window [C, W] for a fixed regression weights [T + 1, H] (A = weights[:T].T, b): the
    forecast A (x~ - q[p : p + T]) + b + q[p + T : p + T + H] of a window at phase p is linear in q, M(p) q plus that
    of q = 0, with M(p) = P_y(p) - A P_x(p) (P: the phases of the window and of the horizon); normal equations per
    variable, M(p)' M(p) the same matrix rolled by p"""
    C = series.shape[1]
    A = weights[:T].T
    S, v = np.zeros(C * W), np.zeros(C * W)
    for x, y, var, ph in windows(series, offset, T, H, stride, W):
        f, mu, sd = features(x, norm)
        w = sd[:, 0] ** 2
        r = w[:, None] * ((y - mu) / sd - f @ weights)                 # weighted residuals of the forecast with q = 0
        S += np.bincount(var * W + ph, weights=w, minlength=C * W)
        iy = var[:, None] * W + (ph[:, None] + T + np.arange(H)) % W
        ix = var[:, None] * W + (ph[:, None] + np.arange(T)) % W
        v += np.bincount(iy.ravel(), weights=r.ravel(), minlength=C * W)          # P_y(p)' r
        v -= np.bincount(ix.ravel(), weights=(r @ A).ravel(), minlength=C * W)    # - P_x(p)' A' r
    M0 = -A @ np.eye(W)[np.arange(T) % W]                              # M(0) [H, W]
    M0[np.arange(H), (T + np.arange(H)) % W] += 1.0
    K0 = M0.T @ M0
    K = np.stack([np.roll(K0, (p, p), axis=(0, 1)) for p in range(W)])   # M(p)' M(p) [W, W, W]
    S, v = S.reshape(C, W), v.reshape(C, W)
    q = np.zeros((C, W))
    for c in range(C):
        N = np.tensordot(S[c], K, axes=1)
        q[c] = np.linalg.solve(N + (ridge * np.trace(N) / W + 1e-12) * np.eye(W), v[c])
    return q


def mse(series, T, H, norm, weights, stride=1, ncycle=None, offset=0):
    """MSE of a fitted regression on the windows of a residual series (standardised scale)"""
    s, n = 0.0, 0
    W = 1 if ncycle is None else ncycle.shape[1]
    for x, y, var, ph in windows(series, offset, T, H, stride, W):
        f, mu, sd = features(x, norm)
        if ncycle is None:
            yh = f @ weights
        else:
            yh = (f[:, :T] - gather(ncycle, var, ph, 0, T)) @ weights[:T] + weights[T] + gather(ncycle, var, ph, T, H)
        s += float(((yh * sd + mu - y) ** 2).sum())
        n += y.size
    return s / n if n else float("nan")


def probe(train, offset, T, H, W, norm=True, ncycle=False, rounds=2):
    """the anchor {"cycle": [C, W] or None, "ncycle": [C, W] or None, "weight": [H, T], "bias": [H], "train_mse": float}
    of the standardised training series [rows, C] (offset: the row of its first step in the whole series), with the
    window normalisation or without; ncycle: with the cycle of the normalised window, fitted in rounds"""
    train = np.asarray(train, dtype=np.float64)
    cycle = cycle_means(train, offset, W) if W > 1 else None
    r = residual(train, offset, cycle)
    stride = stride_for(len(r), r.shape[1], T, H)
    w = fit(r, T, H, norm, stride)
    q = None
    if ncycle and W > 1:
        for _ in range(rounds):
            q = fit_ncycle(r, offset, T, H, W, w, stride, norm)
            w = fit(r, T, H, norm, stride, ncycle=q, offset=offset)
    return {"cycle": cycle, "ncycle": q, "weight": w[:T].T.copy(), "bias": w[T].copy(),
            "train_mse": mse(r, T, H, norm, w, stride, ncycle=q, offset=offset)}
