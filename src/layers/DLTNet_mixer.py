"""Neighbour mixer of DLTNet (src/model/DLTNet.py, --dn_backbone mixer): the channel-dependent correction.

Every variable is a token: the embedding of its normalised window, as the variate tokens of iTransformer, plus, with the
cycles (--dn_cycle), an embedding of the segment of its cycle at the phase of the window (the periodic query of TQNet:
which variable, at which time of the cycle) and, with --dn_stats, an embedding of its window mean, log standard deviation
and level, 3 tanh(-mean / (3 sd)): where 0 (with the anchor's cycle, the cycle) lies in the normalised window, so that the
level the per-window normalisation takes out stays visible. A block lets every variable attend to
    itself and its k neighbours, the variables that move with it (src/layers/DLTNet_neighbours.py); an embedding in the
    key and value tells the variable itself from its neighbours;
    a core token: the attention-weighted mean of all variables, for the patterns they share;
    the time-mark tokens (--dn_marks; calendar features of the window, on the datasets with time stamps);
then a feed-forward layer per token. --dn_attend leaves the core token, the neighbours or both out; with both out (self) every
variable reads itself alone: the same mixer without access to another variable. With --dn_global a block also
lets every variable attend to all variables after its neighbours (full attention over the C tokens, as in iTransformer: a
pre-norm residual layer between the two, its output starting at zero), for the dependencies the k neighbours miss. A
linear head maps each token to the horizon; it starts at zero, so the mixer adds a correction to the channel-independent
forecast and the model starts as --dn_backbone ci. The attention costs C (k + 2 + marks) pairs instead of C^2, so PEMS07
and Traffic (883 and 862 variables) train like the smaller datasets; --dn_global adds the C^2 pairs (as memory-efficient
attention where the device has it).
"""
import torch
import torch.nn as nn
import torch.nn.functional as F

BACKBONES = ("ci", "mixer", "mamba")
ATTEND = ("both", "neighbours", "core", "self")


class MixerBlock(nn.Module):
    """Pre-norm block: attention of every variable over itself, its neighbours, the core token and the time-mark tokens,
    (global_attn: then over all variables,) then a feed-forward layer per token; all residual."""

    def __init__(self, D, n_heads, d_ff, dropout, n_cores=1, global_attn=False):
        super().__init__()
        if D % n_heads:
            raise ValueError("--d_model ({}) must be a multiple of --dn_heads ({})".format(D, n_heads))
        self.heads, self.dh = n_heads, D // n_heads
        self.norm1, self.norm2 = nn.LayerNorm(D), nn.LayerNorm(D)
        self.q = nn.Linear(D, D)
        self.kv = nn.Linear(D, 2 * D)
        self.out = nn.Linear(D, D)
        self.role_k = nn.Embedding(2, D)                              # 0: the variable itself, 1: a neighbour
        self.role_v = nn.Embedding(2, D)
        self.pool = nn.Linear(D, n_cores) if n_cores else None        # one set of pooling weights per core token
        self.ff = nn.Sequential(nn.Linear(D, d_ff), nn.GELU(), nn.Dropout(dropout), nn.Linear(d_ff, D))
        self.drop = nn.Dropout(dropout)
        self.p = dropout
        self.on_attention = None                                      # a callback (weights): scripts/attention_check.py
        self.glob = None
        if global_attn:                                               # made after the others, without changing their initial values
            rng = torch.get_rng_state()
            self.glob = nn.ModuleDict({"norm": nn.LayerNorm(D), "qkv": nn.Linear(D, 3 * D), "out": nn.Linear(D, D)})
            torch.set_rng_state(rng)
            nn.init.zeros_(self.glob["out"].weight)                    # its output starts at zero: the block starts as without it
            nn.init.zeros_(self.glob["out"].bias)

    def shared_tokens(self, h, marks):
        """the tokens [B, G, D] that every variable attends to: the core tokens of the normalised tokens h [B, C, D] and the
        time marks [B, M, D]; None without either"""
        out = []
        if self.pool is not None:
            w = torch.softmax(self.pool(h), dim=1)                     # [B, C, cores] weights of the core tokens
            out.append((w * h).sum(1, keepdim=True) if w.shape[-1] == 1 else torch.einsum("bcm,bcd->bmd", w, h))
        if marks is not None:
            out.append(self.norm1(marks))
        return torch.cat(out, dim=1) if out else None

    def forward(self, z, marks, nb):
        """z [B, C, D] variable tokens, marks [B, M, D] or None, nb [C, 1 + k] the variable and its neighbours: [B, C, D]"""
        B, C, D = z.shape
        h = self.norm1(z)
        n = nb.shape[1]
        role = torch.ones(n, dtype=torch.long, device=z.device)
        role[0] = 0
        q = self.q(h).view(B, C, self.heads, self.dh)
        k, v = self.kv(h).chunk(2, dim=-1)
        kn = (k[:, nb] + self.role_k(role)).view(B, C, n, self.heads, self.dh)             # [B, C, 1 + k, heads, dh]
        vn = (v[:, nb] + self.role_v(role)).view(B, C, n, self.heads, self.dh)
        s = torch.einsum("bchd,bcjhd->bchj", q, kn)
        shared = self.shared_tokens(h, marks)
        if shared is not None:
            kg, vg = (t.view(B, -1, self.heads, self.dh) for t in self.kv(shared).chunk(2, dim=-1))   # [B, G, heads, dh]
            s = torch.cat([s, torch.einsum("bchd,bghd->bchg", q, kg)], dim=-1)
        a = torch.softmax(s * self.dh ** -0.5, dim=-1)                 # [B, C, heads, 1 + k + G]
        if self.on_attention is not None:
            self.on_attention(a.detach())
        a = self.drop(a)
        o = torch.einsum("bchj,bcjhd->bchd", a[..., :n], vn)
        if shared is not None:
            o = o + torch.einsum("bchg,bghd->bchd", a[..., n:], vg)
        z = z + self.drop(self.out(o.reshape(B, C, D)))
        if self.glob is not None:                                      # every variable over all variables
            q, k, v = self.glob["qkv"](self.glob["norm"](z)).view(B, C, 3, self.heads, self.dh).permute(2, 0, 3, 1, 4)
            o = F.scaled_dot_product_attention(q, k, v, dropout_p=self.p if self.training else 0.0)      # [B, heads, C, dh]
            z = z + self.drop(self.glob["out"](o.transpose(1, 2).reshape(B, C, D)))
        return z + self.drop(self.ff(self.norm2(z)))


class NeighbourMixer(nn.Module):
    """[B, C, T] normalised windows and the neighbours [C, k] (+ window statistics [B, C, 3], time marks [B, M, T], extra
    features of every variable [B, C, extra_dim], e.g. the temporal path, cycle segments at the phase of the window
    [B, C, T]) -> [B, C, H], zero at initialisation. attend: both, the neighbours and the core tokens; neighbours or core,
    only one of them beside the variable itself; self, the variable itself alone"""

    def __init__(self, T, H, D, n_blocks, n_heads, d_ff, dropout, stats=False, extra_dim=0, phase=False, n_cores=1, global_attn=False,
                 attend="both"):
        super().__init__()
        if attend not in ATTEND:
            raise ValueError("--dn_attend must be one of {}, got {}".format(ATTEND, attend))
        self.use_neighbours = attend in ("both", "neighbours")
        self.embed = nn.Linear(T, D)
        self.stats = nn.Linear(3, D) if stats else None
        self.phase = nn.Linear(T, D) if phase else None                         # the periodic query
        self.extra = nn.Linear(extra_dim, D) if extra_dim else None             # extra features into the token
        self.extra_head = nn.Linear(extra_dim, H) if extra_dim else None        # and straight to the horizon
        n_cores = n_cores if attend in ("both", "core") else 0
        self.blocks = nn.ModuleList([MixerBlock(D, n_heads, d_ff, dropout, n_cores, global_attn) for _ in range(n_blocks)])
        self.norm = nn.LayerNorm(D)
        self.head = nn.Linear(D, H)
        self.drop = nn.Dropout(dropout)
        for head in (self.head, self.extra_head):                               # the correction starts at zero
            if head is not None:
                nn.init.zeros_(head.weight)
                nn.init.zeros_(head.bias)

    def forward(self, xn, idx, stats=None, marks=None, extra=None, query=None):
        own = torch.arange(idx.shape[0], device=idx.device)[:, None]
        nb = torch.cat([own, idx], dim=1) if self.use_neighbours else own       # [C, 1 + k]: the variable, then its neighbours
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
            z = block(z, m, nb)
        out = self.head(self.norm(z))
        return out if self.extra_head is None else out + self.extra_head(extra)
