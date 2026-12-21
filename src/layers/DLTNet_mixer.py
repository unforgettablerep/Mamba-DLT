"""Neighbour mixer of DLTNet (src/model/DLTNet.py, --dn_backbone mixer): a channel-dependent base forecast.

Every variable is a token: the embedding of its normalised window, as the variate tokens of iTransformer, plus an
embedding of its window mean, log standard deviation and level, 3 tanh(-mean / (3 sd)): where 0 (with the anchor's
cycle, the cycle) lies in the normalised window (--dn_stats), so the level the per-window normalisation takes out stays
visible, and, with the cycles (--dn_cycle), an embedding of the segment of its learnable cycle at the phase
of the window (the periodic query of TQNet: which variable, at which time of the cycle). A block lets every variable
attend to
    itself and its k neighbours (the CCF neighbours of the transfer); the key and value of a neighbour carry an
    embedding of the bucket of its peak lag (0, 1, 2-3, 4-7, ... up to L);
    a core token: the attention-weighted mean of all variables, for the patterns they share;
    the time-mark tokens (calendar features of the window, on the datasets with time stamps);
then a feed-forward layer per token. With --dn_global a block also lets every variable attend to all variables after
its neighbours (full attention over the C tokens, as in iTransformer: a pre-norm residual layer between the two, its
output starting at zero), for the dependencies the k neighbours miss. A linear head maps each token to the horizon; it
starts at zero, so the mixer adds a correction to the channel-independent forecast and the model starts as
--dn_backbone ci. The neighbour attention costs C (k + 2 + marks) pairs instead of C^2, so PEMS07 and Traffic (883 and
862 variables) train like the smaller datasets; --dn_global adds the C^2 pairs (as memory-efficient attention where the
device has it).
"""
import math

import torch
import torch.nn as nn
import torch.nn.functional as F

BACKBONES = ("ci", "mixer", "mamba")


def n_lag_buckets(L):
    """buckets of the peak lags 0..L: lag 0, then 1, 2-3, 4-7, ... (one per power of two up to L)"""
    return 2 + int(math.floor(math.log2(L))) if L >= 1 else 1


def lag_buckets(lag):
    """bucket of every peak lag [C, k]: 0 for lag 0, 1 + floor(log2 lag) above"""
    return torch.where(lag > 0, 1 + torch.floor(torch.log2(lag.clamp(min=1).double())).long(), torch.zeros_like(lag))


class MixerBlock(nn.Module):
    """Pre-norm block: attention of every variable over itself, its neighbours, the core token and the time-mark tokens,
    (global_attn: then over all variables,) then a feed-forward layer per token; all residual."""

    def __init__(self, D, n_heads, d_ff, dropout, n_buckets, n_cores=1, global_attn=False):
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
        self.pool = nn.Linear(D, n_cores)                             # one set of pooling weights per core token
        self.ff = nn.Sequential(nn.Linear(D, d_ff), nn.GELU(), nn.Dropout(dropout), nn.Linear(d_ff, D))
        self.drop = nn.Dropout(dropout)
        self.p = dropout
        self.on_attention = None                                      # a callback (weights, buckets): scripts/attention_check.py
        self.glob = None
        if global_attn:                                               # made after the others, without changing their initial values
            rng = torch.get_rng_state()
            self.glob = nn.ModuleDict({"norm": nn.LayerNorm(D), "qkv": nn.Linear(D, 3 * D), "out": nn.Linear(D, D)})
            torch.set_rng_state(rng)
            nn.init.zeros_(self.glob["out"].weight)                    # its output starts at zero: the block starts as without it
            nn.init.zeros_(self.glob["out"].bias)

    def forward(self, z, marks, nb, bucket, lead=None):
        """z [B, C, D] variable tokens, marks [B, M, D] or None, nb [C, 1 + k] the variable and its neighbours, bucket
        [C, 1 + k] their lag buckets, lead [B, C, 1 + k, 2 D] or None the key and value embeddings of the lead segments:
        [B, C, D]"""
        B, C, D = z.shape
        h = self.norm1(z)
        w = torch.softmax(self.pool(h), dim=1)                         # [B, C, cores] weights of the core tokens
        glob = (w * h).sum(1, keepdim=True) if w.shape[-1] == 1 else torch.einsum("bcm,bcd->bmd", w, h)   # [B, cores, D]
        if marks is not None:
            glob = torch.cat([glob, self.norm1(marks)], dim=1)          # [B, G, D]
        q = self.q(h).view(B, C, self.heads, self.dh)
        k, v = self.kv(h).chunk(2, dim=-1)
        kn, vn = k[:, nb] + self.lag_k(bucket), v[:, nb] + self.lag_v(bucket)            # [B, C, 1 + k, D]
        if lead is not None:
            kl, vl = lead.chunk(2, dim=-1)
            kn, vn = kn + kl, vn + vl
        kn, vn = kn.view(B, C, -1, self.heads, self.dh), vn.view(B, C, -1, self.heads, self.dh)     # [B, C, 1 + k, heads, dh]
        kg, vg = (t.view(B, -1, self.heads, self.dh) for t in self.kv(glob).chunk(2, dim=-1))   # [B, G, heads, dh]
        scale = self.dh ** -0.5
        s = torch.cat([torch.einsum("bchd,bcjhd->bchj", q, kn), torch.einsum("bchd,bghd->bchg", q, kg)], dim=-1) * scale
        a = torch.softmax(s, dim=-1)                                   # [B, C, heads, 1 + k + G]
        if self.on_attention is not None:
            self.on_attention(a.detach(), bucket)
        a = self.drop(a)
        n = nb.shape[1]
        o = torch.einsum("bchj,bcjhd->bchd", a[..., :n], vn) + torch.einsum("bchg,bghd->bchd", a[..., n:], vg)
        z = z + self.drop(self.out(o.reshape(B, C, D)))
        if self.glob is not None:                                      # every variable over all variables
            q, k, v = self.glob["qkv"](self.glob["norm"](z)).view(B, C, 3, self.heads, self.dh).permute(2, 0, 3, 1, 4)
            o = F.scaled_dot_product_attention(q, k, v, dropout_p=self.p if self.training else 0.0)      # [B, heads, C, dh]
            z = z + self.drop(self.glob["out"](o.transpose(1, 2).reshape(B, C, D)))
        return z + self.drop(self.ff(self.norm2(z)))


class NeighbourMixer(nn.Module):
    """[B, C, T] normalised windows (+ window statistics [B, C, 2], time marks [B, M, T], extra features of every variable
    [B, C, extra_dim], e.g. the temporal path, cycle segments at the phase of the window [B, C, T]) -> [B, C, H],
    zero at initialisation"""

    def __init__(self, T, H, D, n_blocks, n_heads, d_ff, dropout, L, stats=True, extra_dim=0, phase=False, n_cores=1, lead=False, lags=True,
                 global_attn=False):
        super().__init__()
        self.L, self.use_lags = L, lags
        self.embed = nn.Linear(T, D)
        self.stats = nn.Linear(3, D) if stats else None
        self.phase = nn.Linear(T, D) if phase else None                         # the periodic query
        self.extra = nn.Linear(extra_dim, D) if extra_dim else None             # extra features into the token
        self.extra_head = nn.Linear(extra_dim, H) if extra_dim else None        # and straight to the horizon
        self.n_buckets = n_lag_buckets(L)
        self.blocks = nn.ModuleList([MixerBlock(D, n_heads, d_ff, dropout, self.n_buckets, n_cores, global_attn) for _ in range(n_blocks)])
        # the lead segment of every neighbour: its last tau values, which fall in the variable's horizon (steps 1..tau),
        # embedded into the key and value of the neighbour, in every block. Zero at initialisation, without a bias (a
        # neighbour at lag 0 adds nothing), and made without drawing random numbers: the other parameters, the batches and
        # the dropout masks are those of the run without lead segments
        self.lead = None
        if lead:
            rng = torch.get_rng_state()
            self.lead = nn.ModuleList([nn.Linear(L, 2 * D, bias=False) for _ in range(n_blocks)])
            torch.set_rng_state(rng)
            for m in self.lead:
                nn.init.zeros_(m.weight)
        self.norm = nn.LayerNorm(D)
        self.head = nn.Linear(D, H)
        self.drop = nn.Dropout(dropout)
        for head in (self.head, self.extra_head):                               # the correction starts at zero
            if head is not None:
                nn.init.zeros_(head.weight)
                nn.init.zeros_(head.bias)

    def graph(self, idx, lag):
        """the variable and its neighbours [C, 1 + k], their lag buckets (the variable itself: the last bucket) and their
        peak lags (the variable itself: 0)"""
        C = idx.shape[0]
        if not self.use_lags:                                                   # the ablation: neighbours without their lags
            lag = torch.zeros_like(lag)
        nb = torch.cat([torch.arange(C, device=idx.device)[:, None], idx], dim=1)
        own = torch.full((C, 1), self.n_buckets, dtype=torch.long, device=idx.device)
        lags = torch.cat([torch.zeros_like(own), lag], dim=1)
        return nb, torch.cat([own, lag_buckets(lag).clamp(max=self.n_buckets - 1)], dim=1), lags

    def lead_segments(self, xn, nb, lags):
        """the lead segment of every neighbour [B, C, 1 + k, L]: x_j[T - tau_ij + h] for the steps h < tau_ij, zero after"""
        T = xn.shape[-1]
        windows = F.pad(xn, (0, self.L)).unfold(-1, self.L, 1)                 # [B, C, T + 1, L]: from every start
        return windows[:, nb, T - lags]

    def forward(self, xn, stats, marks, nb, bucket, extra=None, query=None, lags=None):
        z = self.embed(xn)
        if self.stats is not None:
            z = z + self.stats(stats)
        if self.phase is not None:
            z = z + self.phase(query)
        if self.extra is not None:
            z = z + self.extra(extra)
        m = self.embed(marks) if marks is not None else None
        z = self.drop(z)
        seg = self.lead_segments(xn, nb, lags) if self.lead is not None else None
        for b, block in enumerate(self.blocks):
            z = block(z, m, nb, bucket, self.lead[b](seg) if seg is not None else None)
        out = self.head(self.norm(z))
        return out if self.extra_head is None else out + self.extra_head(extra)
