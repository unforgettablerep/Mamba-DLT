"""Temporal path and cycles of DLTNet (src/model/DLTNet.py).

TemporalEncoder (--dn_backbone mamba): the window of every variable is cut into patches of --dn_patch steps; each
patch is embedded, and the sequence of patches passes through bidirectional Mamba-2 blocks (SSD, a selective state
space with a scalar decay per head), forward and backward in time, each block followed by a feed-forward layer. The
patch tokens of a variable, flattened, are its temporal features.

SSD runs in its quadratic dual form: for a sequence of L tokens,
    y_t = sum_{s <= t} exp(sum_{r = s + 1..t} dt_r A) (C_t . B_s) dt_s x_s + D x_t,
gated by SiLU(z): with L = T / patch length (12 for 96 steps) this is a pair of small matrix products, with no scan
kernel and the same numbers on CPU and GPU.

Cycles (--dn_cycle): a learnable cycle of W steps per variable (the residual cycle forecasting of CycleNet, the
periodic queries of TQNet): the cycle, aligned by the phase of the first step of the window, is taken out of the
normalised window before the base forecast and added back to the forecast. W is one week of steps on every dataset
(src/data_provider/data_loader.py cycle_steps).
"""
import math

import torch
import torch.nn as nn
import torch.nn.functional as F


class RMSNorm(nn.Module):
    def __init__(self, d, eps=1e-5):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(d))

    def forward(self, x):
        return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps) * self.weight


class SSD(nn.Module):
    """Mamba-2 layer (Dao and Gu, 2024) in its dual form: [M, L, D] -> [M, L, D]."""

    def __init__(self, D, d_state=16, expand=2, headdim=32, d_conv=4):
        super().__init__()
        E = expand * D
        headdim = min(headdim, E)
        if E % headdim:
            raise ValueError("SSD: expand x d ({}) must be a multiple of the head dimension ({})".format(E, headdim))
        self.E, self.N, self.H, self.P = E, d_state, E // headdim, headdim
        self.in_proj = nn.Linear(D, 2 * E + 2 * d_state + self.H, bias=False)
        width = E + 2 * d_state
        bound = 1 / math.sqrt(d_conv)                                   # the initial values of a depthwise nn.Conv1d
        self.conv_w = nn.Parameter(torch.empty(width, d_conv).uniform_(-bound, bound))
        self.conv_b = nn.Parameter(torch.empty(width).uniform_(-bound, bound))
        dt = torch.exp(torch.rand(self.H) * (math.log(0.1) - math.log(0.001)) + math.log(0.001)).clamp(min=1e-4)
        self.dt_bias = nn.Parameter(dt + torch.log(-torch.expm1(-dt)))              # softplus(dt_bias) = dt
        self.A_log = nn.Parameter(torch.log(torch.empty(self.H).uniform_(1, 16)))
        self.D = nn.Parameter(torch.ones(self.H))
        self.norm = RMSNorm(E)
        self.out_proj = nn.Linear(E, D, bias=False)

    def forward(self, u):
        M, L, _ = u.shape
        z, xbc, dt = torch.split(self.in_proj(u), [self.E, self.E + 2 * self.N, self.H], dim=-1)
        K = self.conv_w.shape[1]                                                           # causal depthwise convolution,
        xp = F.pad(xbc, (0, 0, K - 1, 0))                                                  # as K shifted products (cheaper
        xbc = F.silu(self.conv_b + sum(xp[:, j:j + L] * self.conv_w[:, j] for j in range(K)))   # than nn.Conv1d on CPU)
        x, Bm, Cm = torch.split(xbc, [self.E, self.N, self.N], dim=-1)
        dt = F.softplus(dt + self.dt_bias)                                                 # [M, L, H]
        cs = (dt * -torch.exp(self.A_log)).cumsum(1)                                       # log decay up to each step
        causal = torch.ones(L, L, dtype=torch.bool, device=u.device).tril()[None, :, :, None]
        decay = torch.exp((cs[:, :, None, :] - cs[:, None, :, :]).masked_fill(~causal, float("-inf")))   # [M, t, s, H]
        w = decay * torch.einsum("mtn,msn->mts", Cm, Bm)[..., None]
        xh = x.view(M, L, self.H, self.P)
        y = torch.einsum("mtsh,mshp->mthp", w, xh * dt[..., None]) + xh * self.D[:, None]
        return self.out_proj(self.norm(y.reshape(M, L, self.E) * F.silu(z)))


class TemporalBlock(nn.Module):
    """pre-norm: x + SSD(x) + flip(SSD'(flip(x))), then x + FFN(x)"""

    def __init__(self, D, d_ff, dropout, d_state):
        super().__init__()
        self.norm1, self.norm2 = nn.LayerNorm(D), nn.LayerNorm(D)
        self.fwd, self.bwd = SSD(D, d_state), SSD(D, d_state)
        self.ff = nn.Sequential(nn.Linear(D, d_ff), nn.GELU(), nn.Dropout(dropout), nn.Linear(d_ff, D))
        self.drop = nn.Dropout(dropout)

    def forward(self, u):
        h = self.norm1(u)
        u = u + self.drop(self.fwd(h) + self.bwd(h.flip(1)).flip(1))
        return u + self.drop(self.ff(self.norm2(u)))


class TemporalEncoder(nn.Module):
    """[B, C, T] normalised windows -> [B, C, n x d] temporal features (n patches of every variable, width d)"""

    def __init__(self, T, patch, d, n_blocks, dropout, d_state=16):
        super().__init__()
        self.patch = patch
        self.n = -(-T // patch)
        self.pad = self.n * patch - T                                  # the window is padded in front with its first value
        self.embed = nn.Linear(patch, d)
        self.pos = nn.Parameter(0.02 * torch.randn(self.n, d))
        self.blocks = nn.ModuleList([TemporalBlock(d, 2 * d, dropout, d_state) for _ in range(n_blocks)])
        self.norm = nn.LayerNorm(d)
        self.drop = nn.Dropout(dropout)
        self.out_dim = self.n * d

    def forward(self, xn):
        B, C, T = xn.shape
        if self.pad:
            xn = torch.cat([xn[..., :1].expand(B, C, self.pad), xn], dim=-1)
        u = self.drop(self.embed(xn.reshape(B * C, self.n, self.patch)) + self.pos)
        for block in self.blocks:
            u = block(u)
        return self.norm(u).reshape(B, C, -1)


class Cycles(nn.Module):
    """learnable cycle [C, W] of every variable; segment(start, length) [B, C, length] from the phase start mod W"""

    def __init__(self, C, W):
        super().__init__()
        self.W = W
        self.q = nn.Parameter(torch.zeros(C, W))

    def segment(self, start, length):
        idx = (start[:, None] + torch.arange(length, device=start.device)[None]) % self.W            # [B, length]
        return self.q[:, idx].permute(1, 0, 2)
