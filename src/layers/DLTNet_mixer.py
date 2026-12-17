"""Neighbour mixer of DLTNet (src/model/DLTNet.py, --dn_backbone mixer): a channel-dependent base forecast.

Every variable is a token: the embedding of its normalised window, as the variate tokens of iTransformer, plus an
embedding of its window mean and log standard deviation (--dn_stats), so the level the per-window normalisation takes
out stays visible, and, with the cycles (--dn_cycle), an embedding of the segment of its learnable cycle at the phase
of the window (the periodic query of TQNet: which variable, at which time of the cycle). A block lets every variable
attend to
    itself and its k neighbours (the CCF neighbours of the transfer); the key and value of a neighbour carry an
    embedding of the bucket of its peak lag (0, 1, 2-3, 4-7, ... up to L);
    a core token: the attention-weighted mean of all variables, for the patterns they share;
    the time-mark tokens (calendar features of the window, on the datasets with time stamps);
then a feed-forward layer per token. A linear head maps each token to the horizon; it starts at zero, so the mixer
adds a correction to the channel-independent forecast and the model starts as --dn_backbone ci. The attention costs
C (k + 2 + marks) pairs instead of C^2, so PEMS07 and Traffic (883 and 862 variables) train like the smaller datasets.
"""
import math

import torch
import torch.nn as nn

BACKBONES = ("ci", "mixer", "mamba")


def n_lag_buckets(L):
    """buckets of the peak lags 0..L: lag 0, then 1, 2-3, 4-7, ... (one per power of two up to L)"""
    return 2 + int(math.floor(math.log2(L))) if L >= 1 else 1


def lag_buckets(lag):
    """bucket of every peak lag [C, k]: 0 for lag 0, 1 + floor(log2 lag) above"""
    return torch.where(lag > 0, 1 + torch.floor(torch.log2(lag.clamp(min=1).double())).long(), torch.zeros_like(lag))


class MixerBlock(nn.Module):
    """Pre-norm block: attention of every variable over itself, its neighbours, the core token and the time-mark tokens,
    then a feed-forward layer per token; both residual."""

    def __init__(self, D, n_heads, d_ff, dropout, n_buckets):
        super().__init__()
        if D % n_heads:
            raise ValueError("--d_model ({}) must be a multiple of --dn_heads ({})".format(D, n_heads))
        self.heads, self.dh = n_heads, D // n_heads
        self.norm1, self.norm2 = nn.LayerNorm(D), nn.LayerNorm(D)
        self.q = nn.Linear(D, D)
        self.kv = nn.Linear(D, 2 * D)
        self.out = nn.Linear(D, D)
        self.lag_k = nn.Embedding(n_buckets + 1, D)                  # the last bucket: the variable itself
        self.lag_v = nn.Embedding(n_buckets + 1, D)
        self.pool = nn.Linear(D, 1)
        self.ff = nn.Sequential(nn.Linear(D, d_ff), nn.GELU(), nn.Dropout(dropout), nn.Linear(d_ff, D))
        self.drop = nn.Dropout(dropout)

    def forward(self, z, marks, nb, bucket):
        """z [B, C, D] variable tokens, marks [B, M, D] or None, nb [C, 1 + k] the variable and its neighbours, bucket
        [C, 1 + k] their lag buckets: [B, C, D]"""
        B, C, D = z.shape
        h = self.norm1(z)
        w = torch.softmax(self.pool(h), dim=1)                         # [B, C, 1] weights of the core token
        glob = (w * h).sum(1, keepdim=True)                             # [B, 1, D]
        if marks is not None:
            glob = torch.cat([glob, self.norm1(marks)], dim=1)          # [B, G, D]
        q = self.q(h).view(B, C, self.heads, self.dh)
        k, v = self.kv(h).chunk(2, dim=-1)
        kn = (k[:, nb] + self.lag_k(bucket)).view(B, C, -1, self.heads, self.dh)      # [B, C, 1 + k, heads, dh]
        vn = (v[:, nb] + self.lag_v(bucket)).view(B, C, -1, self.heads, self.dh)
        kg, vg = (t.view(B, -1, self.heads, self.dh) for t in self.kv(glob).chunk(2, dim=-1))   # [B, G, heads, dh]
        scale = self.dh ** -0.5
        s = torch.cat([torch.einsum("bchd,bcjhd->bchj", q, kn), torch.einsum("bchd,bghd->bchg", q, kg)], dim=-1) * scale
        a = self.drop(torch.softmax(s, dim=-1))
        n = nb.shape[1]
        o = torch.einsum("bchj,bcjhd->bchd", a[..., :n], vn) + torch.einsum("bchg,bghd->bchd", a[..., n:], vg)
        z = z + self.drop(self.out(o.reshape(B, C, D)))
        return z + self.drop(self.ff(self.norm2(z)))


class NeighbourMixer(nn.Module):
    """[B, C, T] normalised windows (+ window statistics [B, C, 2], time marks [B, M, T], extra features of every variable
    [B, C, extra_dim], e.g. the temporal path, cycle segments at the phase of the window [B, C, T]) -> [B, C, H],
    zero at initialisation"""

    def __init__(self, T, H, D, n_blocks, n_heads, d_ff, dropout, L, stats=True, extra_dim=0, phase=False):
        super().__init__()
        self.embed = nn.Linear(T, D)
        self.stats = nn.Linear(2, D) if stats else None
        self.phase = nn.Linear(T, D) if phase else None                         # the periodic query
        self.extra = nn.Linear(extra_dim, D) if extra_dim else None             # extra features into the token
        self.extra_head = nn.Linear(extra_dim, H) if extra_dim else None        # and straight to the horizon
        self.n_buckets = n_lag_buckets(L)
        self.blocks = nn.ModuleList([MixerBlock(D, n_heads, d_ff, dropout, self.n_buckets) for _ in range(n_blocks)])
        self.norm = nn.LayerNorm(D)
        self.head = nn.Linear(D, H)
        self.drop = nn.Dropout(dropout)
        for head in (self.head, self.extra_head):                               # the correction starts at zero
            if head is not None:
                nn.init.zeros_(head.weight)
                nn.init.zeros_(head.bias)

    def graph(self, idx, lag):
        """the variable and its neighbours [C, 1 + k] and their lag buckets (the variable itself: the last bucket)"""
        C = idx.shape[0]
        nb = torch.cat([torch.arange(C, device=idx.device)[:, None], idx], dim=1)
        own = torch.full((C, 1), self.n_buckets, dtype=torch.long, device=idx.device)
        return nb, torch.cat([own, lag_buckets(lag).clamp(max=self.n_buckets - 1)], dim=1)

    def forward(self, xn, stats, marks, nb, bucket, extra=None, query=None):
        z = self.embed(xn)
        if self.stats is not None:
            z = z + self.stats(stats)
        if self.phase is not None:
            z = z + self.phase(query)
        if self.extra is not None:
            z = z + self.extra(extra)
        m = self.embed(marks) if marks is not None else None
        z = self.drop(z)
        for block in self.blocks:
            z = block(z, m, nb, bucket)
        out = self.head(self.norm(z))
        return out if self.extra_head is None else out + self.extra_head(extra)
