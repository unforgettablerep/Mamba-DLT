import numpy as np
import torch
import torch.nn as nn

from src.layers.closed_form import probe, shrunk_cycle
from src.layers.mamba import Cycles, TemporalEncoder
from src.layers.mixer import BACKBONES, NeighbourMixer
from src.layers.neighbours import NEIGHBOUR_MODES, select_neighbours

CLOSED_FORMS = ("probe", "none")
NCYCLES = ("none", "train", "fit")


class Model(nn.Module):
    """CloCo, a closed-form forecaster with learned corrections: a stand-alone forecaster that predicts every variable from its
    own window and from its neighbours, the variables that move with it.

    0. closed-form forecaster (--dn_closed_form probe; prepare() fits it on the training split, src/layers/closed_form.py):
       the cycle of every variable over a week (its mean at every phase of the day, plus the deviation of the days of the
       week from it as far as it repeats from week to week), taken out of the standardised window before the normalisation
       and added back to the forecast after it, and a linear map of the window shared by the variables (a ridge
       regression); fixed in training with --dn_closed_form_lr 0. The MLP's last layer and the mixer's head then start at
       zero: the untrained model is the closed-form forecaster.
       --dn_ncycle: a second cycle, of a day, in the normalised window (CycleNet's place: taken out of the normalised
       window and added to the normalised forecast, so that it scales with the window's standard deviation), fitted with
       the linear map in closed form and fixed with it (fit) or a correction that starts at zero (train);
       --dn_closed_form none: the cycle is learned from zero and taken out of the normalised window (CycleNet), and the linear
       map is trained from PyTorch's initialisation (the second version);
    1. corrections of the normalised window (RevIN without affine; --use_norm):
       an MLP shared by the variables (channel-independent; --dn_backbone ci stops here), and
       --dn_backbone mixer: the neighbour mixer (src/layers/mixer.py; channel-dependent), a correction that starts
       at zero: variable tokens that attend to themselves, to their neighbours and to a core token of all variables
       (--dn_attend: only one of the two, or neither; --dn_global: then also to all variables); with --dn_cycle, every token
       also holds the segment of the variable's cycle at the phase of the window (the periodic query of TQNet);
       optional: the window mean, log standard deviation and level (where 0, the cycle, lies in the normalised window) in
       every token (--dn_stats), the time-mark tokens (--dn_marks);
       --dn_backbone mamba: the neighbour mixer, its tokens also given the temporal features of every variable: patch
       tokens through bidirectional Mamba-2 blocks (src/layers/mamba.py), which also reach the output directly;
       the neighbours [C, k] (src/layers/neighbours.py; --dn_k, --dn_neighbours) are fixed on the training split by
       prepare(), like the closed-form forecaster; the training loss compares the errors of the same pairs
       (src/utils/losses.py pair_loss);
    2. the forecast is the linear map's plus w(h) times the corrections. --dn_shrink kappa, in validation and test: w(h) =
       n / (n + kappa) at lead h, n = N / h for the N rows of the training split, the h-step moves the corrections learn
       from (lead_weights(): the posterior mean of a correction seen n times, with a noise variance kappa times its
       prior's). In training w = 1: the rows of every lead would only grow by 1 / w(h).
    """

    def __init__(self, configs):
        super().__init__()
        self.seq_len = T = configs.seq_len
        self.pred_len = H = configs.pred_len
        self.C = C = configs.enc_in
        self.use_norm = bool(getattr(configs, "use_norm", 1))
        self.closed_form = getattr(configs, "dn_closed_form", "probe")
        if self.closed_form not in CLOSED_FORMS:
            raise ValueError("--dn_closed_form must be one of {}, got {}".format(CLOSED_FORMS, self.closed_form))
        self.backbone = getattr(configs, "dn_backbone", "mixer")
        if self.backbone not in BACKBONES:
            raise ValueError("--dn_backbone must be one of {}, got {}".format(BACKBONES, self.backbone))
        self.use_marks = bool(getattr(configs, "dn_marks", 0))
        W = int(getattr(configs, "cycle_len", 1) or 1)                  # a week of steps (src/data_provider/data_loader.py)
        self.day = int(getattr(configs, "day_len", 0) or 0)                # a day of steps: the week is shrunk toward it
        self.cycles = Cycles(C, W) if bool(getattr(configs, "dn_cycle", 1)) and W > 1 else None
        # where the cycle is taken out: of the standardised series before the normalisation (the cycle in closed form) or of
        # the normalised window (learned from zero, CycleNet: --dn_closed_form none)
        self.cycle_space = "raw" if self.closed_form == "probe" else "norm"
        # with the closed form, a second cycle in the normalised window (--dn_ncycle): fitted with it or trained from zero
        self.ncycle = getattr(configs, "dn_ncycle", "none")
        if self.ncycle not in NCYCLES:
            raise ValueError("--dn_ncycle must be one of {}, got {}".format(NCYCLES, self.ncycle))
        if self.ncycle != "none" and self.closed_form != "probe":
            raise ValueError("--dn_ncycle needs --dn_closed_form probe (with none the cycle already lies in the normalised window)")
        nW = self.day if 1 < self.day < W and W % self.day == 0 else W   # the cycle of the normalised window: a day
        self.ncycles = Cycles(C, nW) if self.ncycle != "none" and self.cycles is not None else None
        self.neighbours = getattr(configs, "dn_neighbours", "window")
        if self.neighbours not in NEIGHBOUR_MODES:
            raise ValueError("--dn_neighbours must be one of {}, got {}".format(NEIGHBOUR_MODES, self.neighbours))
        self.k = k = C - 1 if self.neighbours == "all" else max(0, min(getattr(configs, "dn_k", 8), C - 1))
        self.corr_len = getattr(configs, "dn_corr_len", 8000)
        self.neighbour_seed = getattr(configs, "seed", 2021)
        d, n_hidden, p = configs.d_model, max(1, configs.e_layers), configs.dropout
        self.linear = nn.Linear(T, H)
        layers, width = [], T
        for _ in range(n_hidden):
            layers += [nn.Linear(width, d), nn.GELU(), nn.Dropout(p)]
            width = d
        self.mlp = nn.Sequential(*layers, nn.Linear(width, H))
        if self.closed_form == "probe":                                    # the model starts as the closed-form forecaster
            nn.init.zeros_(self.mlp[-1].weight)
            nn.init.zeros_(self.mlp[-1].bias)
        if self.backbone != "ci":
            extra = 0
            if self.backbone == "mamba":
                self.temporal = TemporalEncoder(T, getattr(configs, "dn_patch", 8), getattr(configs, "dn_tdim", 64), getattr(configs, "dn_tblocks", 1), p,
                                                getattr(configs, "dn_state", 16))
                extra = self.temporal.out_dim
            self.mixer = NeighbourMixer(T, H, d, getattr(configs, "dn_blocks", 2), getattr(configs, "dn_heads", 4), getattr(configs, "dn_ff", 0) or d, p,
                                        stats=bool(getattr(configs, "dn_stats", 0)), extra_dim=extra, phase=self.cycles is not None,
                                        n_cores=getattr(configs, "dn_cores", 1), global_attn=bool(getattr(configs, "dn_global", 0)),
                                        attend=getattr(configs, "dn_attend", "both"))
        # --dn_shrink kappa: in validation and test the corrections get the weight n / (n + kappa) at lead h, n = N / h with N the
        # rows of the training split. N is a buffer of every model with the closed form, so a saved model carries it and other
        # weights can be tried on it afterwards (scripts/shrink_check.py). Off with --dn_closed_form none: nothing to shrink toward
        self.shrink = float(getattr(configs, "dn_shrink", 0.0) or 0.0) if self.closed_form == "probe" else 0.0
        if self.closed_form == "probe":
            self.register_buffer("n_train", torch.zeros(()))
        self.register_buffer("idx", torch.zeros(C, k, dtype=torch.long))      # the neighbours, for the mixer and the pair loss
        self.register_buffer("prepared", torch.zeros((), dtype=torch.bool))   # prepare() must run before training

    def closed_form_parameters(self):
        """The parameters of the closed-form forecaster (--dn_closed_form probe): the linear map and the cycle (and with
        --dn_ncycle fit, the cycle of the normalised window)."""
        parts = ("linear.", "cycles.", "ncycles.") if self.ncycle == "fit" else ("linear.", "cycles.")
        return [p for name, p in self.named_parameters() if name.startswith(parts)]

    @torch.no_grad()
    def prepare(self, train_data):
        """Before training, on the training split (src/data_provider/data_loader.py Windows, or its values [rows, C]): the
        neighbours (src/layers/neighbours.py) and, with --dn_closed_form probe, the closed-form forecaster
        (src/layers/closed_form.py): the cycle, the window normalisation and the linear map the model starts from."""
        values = getattr(train_data, "values", train_data)
        steps = getattr(train_data, "steps", 0)                        # the phase of every row (Windows)
        W, series_cycle = self.cycles.W if self.cycles is not None else 1, None
        if self.closed_form == "probe":
            fit_ncycle = self.ncycle == "fit" and self.ncycles is not None
            cf = probe(values, steps, self.seq_len, self.pred_len, W, self.use_norm, ncycle=self.ncycles.W if fit_ncycle else 0,
                       day=self.day)
            if self.cycles is not None:
                self.cycles.q.copy_(torch.as_tensor(cf["cycle"]))
            if cf["ncycle"] is not None:
                self.ncycles.q.copy_(torch.as_tensor(cf["ncycle"]))
            self.linear.weight.copy_(torch.as_tensor(cf["weight"]))
            self.linear.bias.copy_(torch.as_tensor(cf["bias"]))
            cycle = "of {} steps".format(W) if W > 1 else "none"
            if cf["share"] is not None:
                cycle += " (the days of the week: a share of {:.2f} kept, median over the variables)".format(float(np.median(cf["share"])))
            print("[CloCo] closed-form forecaster: cycle {}{}, linear map (training MSE {:.4f})".format(
                cycle, " and one of {} steps in the normalised window".format(self.ncycles.W) if cf["ncycle"] is not None else "", cf["train_mse"]))
            self.n_train.fill_(float(values.shape[0]))
            series_cycle = cf["cycle"]
        elif W > 1:                                                    # not in closed form: this cycle only serves the choice of the neighbours
            series_cycle = shrunk_cycle(values, steps, W, self.day)[0]
        self.idx.copy_(select_neighbours(values, self.k, self.neighbours, self.neighbour_seed, max_len=self.corr_len, seq_len=self.seq_len,
                                         cycle=series_cycle, steps=steps, device=self.idx.device))
        self.prepared.fill_(True)
        print("[CloCo] backbone={}: k={} neighbours per variable ({})".format(self.backbone, self.k, self.neighbours))

    def _check_prepared(self):
        if not getattr(self, "_ready", False):
            if not bool(self.prepared):
                raise RuntimeError("CloCo: not prepared (neighbours, closed form); call model.prepare(train_data) before training, or load a trained checkpoint")
            self._ready = True

    def corrections(self, xn, stats=None, marks=None, query=None):
        """what the learned parts add to the linear map's forecast of the normalised windows xn [B, C, T] (stats [B, C, 3]:
        window mean, log standard deviation, level; marks [B, M, T]: time marks; query [B, C, T]: cycle segments at the phase
        of the window; used by the mixer): [B, C, H]"""
        out = self.mlp(xn)
        if self.backbone == "ci":
            return out
        extra = self.temporal(xn) if self.backbone == "mamba" else None
        return out + self.mixer(xn, self.idx, stats, marks, extra, query)

    def lead_weights(self):
        """--dn_shrink: the weight of the corrections at every lead h = 1..H, n / (n + kappa) with n = N / h [H]"""
        n = self.n_train / torch.arange(1, self.pred_len + 1, device=self.n_train.device, dtype=torch.float32)
        return n / (n + self.shrink)

    def forecast(self, x_enc, x_mark_enc=None, start=None):
        self._check_prepared()
        x = x_enc.permute(0, 2, 1)
        # x: [B, C, T]
        cyc = query = nq = ncyc = None
        raw = self.cycle_space == "raw"
        if self.cycles is not None:
            if start is None:
                raise ValueError("CloCo with --dn_cycle needs start, the row of the first step of every window [B]")
            query = self.cycles.segment(start, x.shape[-1])
            cyc = self.cycles.segment(start + x.shape[-1], self.pred_len)
            if raw:                                                        # the cycle of the standardised series
                x = x - query
            if self.ncycles is not None:                                   # and the cycle of the normalised window
                nq = self.ncycles.segment(start, x.shape[-1])
                ncyc = self.ncycles.segment(start + x.shape[-1], self.pred_len)
        if self.use_norm:
            mu = x.mean(-1, keepdim=True).detach()
            sd = x.std(-1, keepdim=True).detach() + 1e-5
        else:
            mu, sd = torch.zeros_like(x[..., :1]), torch.ones_like(x[..., :1])
        xn = (x - mu) / sd
        if query is not None and not raw:                                  # the cycle of the normalised window
            xn = xn - query
        if nq is not None:
            xn = xn - nq
        stats = marks = None
        if self.backbone != "ci":                                          # level: where 0 (the cycle) lies in the normalised window
            stats = torch.cat([mu, sd.log(), 3 * torch.tanh(-mu / (3 * sd))], dim=-1)
            if self.use_marks and x_mark_enc is not None and x_mark_enc.shape[-1] > 0:
                marks = x_mark_enc.permute(0, 2, 1)
        y = self.corrections(xn, stats, marks, query)
        if self.shrink > 0 and not self.training:                          # shrunk toward the closed-form forecast by lead time
            y = self.lead_weights() * y
        y = self.linear(xn) + y
        if cyc is not None and not raw:                                    # forecasts of the residual, plus the cycle
            y = y + cyc
        if ncyc is not None:
            y = y + ncyc
        y = y * sd + mu
        if cyc is not None and raw:
            y = y + cyc
        return y.permute(0, 2, 1)

    def forward(self, x_enc, x_mark_enc, x_dec, x_mark_dec, mask=None, start=None):
        return self.forecast(x_enc, x_mark_enc, start)[:, -self.pred_len:, :]
