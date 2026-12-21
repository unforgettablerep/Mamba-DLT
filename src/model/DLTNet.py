import numpy as np
import torch
import torch.nn as nn

from src.layers.DLT_layers import NEIGHBOUR_MODES, select_neighbours
from src.layers.DLTNet_anchor import probe
from src.layers.DLTNet_layers import PARTS, TRAININGS, TRANSFERS, combine, log_lag_basis, observed_transfer, predicted_basis, split_trajectories, transfer
from src.layers.DLTNet_mamba import Cycles, TemporalEncoder
from src.layers.DLTNet_mixer import BACKBONES, NeighbourMixer
from src.utils.losses import forecast_loss

ANCHORS = ("probe", "none")
NCYCLES = ("none", "train", "fit")


class Model(nn.Module):
    """DLTNet: a stand-alone forecaster that uses the neighbours of every variable and their lags, without S-Mamba.

    0. anchor (--dn_anchor probe; prepare() fits it on the training split, src/layers/DLTNet_anchor.py): the cycle of
       every variable over a week (its mean at every phase of the day, plus the deviation of the days of the week from it
       as far as it repeats from week to week), taken out of the standardised window before the normalisation and added
       back to the forecast after it, and a linear map of the window shared by the variables (a ridge regression in
       closed form); fixed in training with --dn_anchor_lr 0. The MLP's last layer, the mixer's head and the transfer's
       coefficients then start at zero: the untrained model is the anchor's forecaster.
       --dn_ncycle: a second cycle, of a day, in the normalised window (CycleNet's place: taken out of the normalised
       window and added to the normalised forecast, so that it scales with the window's standard deviation), fitted with
       the linear map in closed form and fixed with it (fit) or a correction that starts at zero (train);
       --dn_anchor none: the cycle is learned from zero and taken out of the normalised window (CycleNet), and the linear
       map is trained from PyTorch's initialisation (the second version);
    1. base: per-window normalisation (RevIN without affine; --use_norm), then the linear map of the window plus an MLP
       shared by the variables (channel-independent; --dn_backbone ci), plus, as a correction that starts at zero,
       --dn_backbone mixer: the neighbour mixer (src/layers/DLTNet_mixer.py; channel-dependent): variable tokens that
       attend to their neighbours (with their peak-lag buckets) and a core token of all variables (--dn_global: then
       also to all variables); with --dn_cycle, every token also holds the segment of the variable's cycle at the phase
       of the window (the periodic query of TQNet);
       optional: the window mean, log standard deviation and level (where 0, the cycle, lies in the normalised window) in
       every token (--dn_stats), the time-mark tokens (--dn_marks);
       --dn_backbone mamba: the neighbour mixer, its tokens also given the temporal features of every variable: patch
       tokens through bidirectional Mamba-2 blocks (src/layers/DLTNet_mamba.py), which also reach the output directly;
       the base forecast y0 [B, C, H];
    2. forward lead-lag transfer (src/layers/DLTNet_layers.py) from the k CCF neighbours of every variable (training
       split, as the DLT branch selects them): the change of a leader over [T - 1 - tau, T - 1 + h - tau], its observed
       part f_obs and the part on its base forecast f_pred; kernels --dn_transfer, coefficients alpha_ij, input-dependent
       with --dn_dynamic 1 (alpha_ij (1 + tanh(MLP([s_i || s_j]))), last layer zero-initialised, as dltdyn);
    3. y = y0 + g_obs(h) f_obs + g_pred(h) f_pred with per-step gains (initial value 1);
    4. --dn_shrink kappa, in validation and test: the corrections (y minus the forecast of the linear map, the
       anchor's with --dn_anchor_lr 0) times w(h) = n / (n + kappa) at lead h, n = N / h for the N rows of the
       training split, the h-step moves the corrections learn from (lead_weights(): the posterior mean of a correction
       seen n times, with a noise variance kappa times its prior's). Not in training, where the rows of every lead
       would only grow by 1 / w(h).
    Training adds --dn_aux x L(y0, y) (deep supervision: y0 stays a forecast of its own, the input of f_pred) through
    extra_loss(), which the training loop adds to its loss (README.md: the loss DLTNet was trained with); L is the loss
    of the forecast with configs.freq_loss (src/utils/losses.py forecast_loss; run.py: 0.8, FreDF's), the MSE without it.
    --dn_train twostage (the validation guard, run by the training loop with close_branch(), backbone_parameters() and
    branch_parameters()): stage 1 trains the base alone with the transfer closed (skipped and frozen, no auxiliary loss),
    drawing the same random numbers as --dn_transfer none; stage 2 trains the transfer alone on the frozen base and keeps
    it only if it lowers the validation loss (its coefficients start at 0, so stage 2 starts from the base's forecast).
    """

    def __init__(self, configs):
        super().__init__()
        self.seq_len = T = configs.seq_len
        self.pred_len = H = configs.pred_len
        self.C = C = configs.enc_in
        self.use_norm = bool(getattr(configs, "use_norm", 1))
        self.anchor = getattr(configs, "dn_anchor", "probe")
        if self.anchor not in ANCHORS:
            raise ValueError("--dn_anchor must be one of {}, got {}".format(ANCHORS, self.anchor))
        self.backbone = getattr(configs, "dn_backbone", "mixer")
        if self.backbone not in BACKBONES:
            raise ValueError("--dn_backbone must be one of {}, got {}".format(BACKBONES, self.backbone))
        self.use_marks = bool(getattr(configs, "dn_marks", 0))
        W = int(getattr(configs, "cycle_len", 1) or 1)                  # a week of steps (src/data_provider/data_loader.py)
        self.day = int(getattr(configs, "day_len", 0) or 0)                # a day of steps: the anchor shrinks the week toward it
        self.cycles = Cycles(configs.enc_in, W) if bool(getattr(configs, "dn_cycle", 1)) and W > 1 else None
        # where the cycle is taken out: of the standardised series before the normalisation (the anchor's cycle) or of the
        # normalised window (learned from zero, CycleNet: --dn_anchor none)
        self.cycle_space = "raw" if self.anchor == "probe" else "norm"
        # with the anchor, a second cycle in the normalised window (--dn_ncycle): fitted with the anchor or trained from zero
        self.ncycle = getattr(configs, "dn_ncycle", "none")
        if self.ncycle not in NCYCLES:
            raise ValueError("--dn_ncycle must be one of {}, got {}".format(NCYCLES, self.ncycle))
        if self.ncycle != "none" and self.anchor != "probe":
            raise ValueError("--dn_ncycle needs --dn_anchor probe (with --dn_anchor none the cycle already lies in the normalised window)")
        nW = self.day if 1 < self.day < W and W % self.day == 0 else W   # the cycle of the normalised window: a day
        self.ncycles = Cycles(configs.enc_in, nW) if self.ncycle != "none" and self.cycles is not None else None
        self.transfer_kind = getattr(configs, "dn_transfer", "basis")
        if self.transfer_kind not in TRANSFERS:
            raise ValueError("--dn_transfer must be one of {}, got {}".format(TRANSFERS, self.transfer_kind))
        self.parts = getattr(configs, "dn_parts", "both")
        if self.parts not in PARTS:
            raise ValueError("--dn_parts must be one of {}, got {}".format(PARTS, self.parts))
        self.dynamic = bool(getattr(configs, "dn_dynamic", 1))
        self.lag_train = getattr(configs, "dn_train", "joint")             # joint or two-stage training, read by the training loop
        if self.lag_train not in TRAININGS:
            raise ValueError("--dn_train must be one of {}, got {}".format(TRAININGS, self.lag_train))
        self.lag_closed = False
        self.aux = float(getattr(configs, "dn_aux", 0.5))
        self.freq = float(getattr(configs, "freq_loss", 0.0))                # --freq_loss: the forecast loss of the auxiliary term too
        self.L = L = getattr(configs, "dlt_L", 48)
        self.neighbours = getattr(configs, "dlt_neighbours", "ccf")
        if self.neighbours not in NEIGHBOUR_MODES:
            raise ValueError("--dlt_neighbours must be one of {}, got {}".format(NEIGHBOUR_MODES, self.neighbours))
        self.k = k = C - 1 if self.neighbours == "all" else max(0, min(getattr(configs, "dlt_k", 8), C - 1))
        self.global_attn = bool(getattr(configs, "dn_global", 0))              # --dn_global: the attention over all variables
        self.ccf_len = getattr(configs, "dlt_ccf_len", 8000)
        self.neighbour_seed = getattr(configs, "seed", 2021)
        if self.transfer_kind != "none" and k == 0:
            print("[DLTNet] enc_in={}: no other variables, no transfer".format(C))
            self.transfer_kind = "none"
        if self.lag_train == "twostage" and self.transfer_kind == "none":
            raise ValueError("--dn_train twostage needs a transfer (--dn_transfer basis, shift or lag0)")
        if self.transfer_kind == "lag0" and self.parts == "obs":
            raise ValueError("--dn_transfer lag0 has no observed part (the change of a leader at lag 0 lies after T - 1)")
        if (self.transfer_kind != "none" or self.backbone != "ci") and not 1 <= L < T:
            raise ValueError("--dlt_L must be in 1..seq_len - 1, got {}".format(L))
        d, n_hidden, p = configs.d_model, max(1, configs.e_layers), configs.dropout
        self.linear = nn.Linear(T, H)
        layers, width = [], T
        for _ in range(n_hidden):
            layers += [nn.Linear(width, d), nn.GELU(), nn.Dropout(p)]
            width = d
        self.mlp = nn.Sequential(*layers, nn.Linear(width, H))
        if self.anchor == "probe":                                         # the model starts as the anchor's forecaster
            nn.init.zeros_(self.mlp[-1].weight)
            nn.init.zeros_(self.mlp[-1].bias)
        if self.backbone != "ci":
            extra = 0
            if self.backbone == "mamba":
                self.temporal = TemporalEncoder(T, getattr(configs, "dn_patch", 8), getattr(configs, "dn_tdim", 64), getattr(configs, "dn_tblocks", 1), p,
                                                getattr(configs, "dn_state", 16))
                extra = self.temporal.out_dim
            self.mixer = NeighbourMixer(T, H, d, getattr(configs, "dn_blocks", 2), getattr(configs, "dn_heads", 4), getattr(configs, "dn_ff", 0) or d,
                                        p, L, stats=bool(getattr(configs, "dn_stats", 0)), extra_dim=extra, phase=self.cycles is not None,
                                        n_cores=getattr(configs, "dn_cores", 1), lead=bool(getattr(configs, "dn_lead", 0)),
                                        lags=bool(getattr(configs, "dn_mixer_lags", 1)), global_attn=self.global_attn)
        self._y0 = None
        # --dn_shrink kappa: in validation and test the corrections get the weight n / (n + kappa) at lead h, n = N / h with N the
        # rows of the training split. N is a buffer of every model with the anchor, so a saved model carries it and other weights
        # can be tried on it afterwards (scripts/shrink_check.py). Off with --dn_anchor none, which has no anchor to shrink toward
        self.shrink = float(getattr(configs, "dn_shrink", 0.0) or 0.0) if self.anchor == "probe" else 0.0
        if self.anchor == "probe":
            self.register_buffer("n_train", torch.zeros(()))
        if self.transfer_kind != "none" or self.backbone != "ci":              # the neighbours of the transfer and the mixer
            self.register_buffer("idx", torch.zeros(C, k, dtype=torch.long))
            self.register_buffer("lag", torch.zeros(C, k, dtype=torch.long))
        if hasattr(self, "idx") or self.anchor == "probe":                    # prepare() must run before training
            self.register_buffer("prepared", torch.zeros((), dtype=torch.bool))
        if self.transfer_kind == "none":
            return
        # two-stage training: the transfer draws its initial values, then the random state is put back, so that stage 1
        # sees the same random numbers (order of the training windows, dropout) as the base alone
        rng = torch.get_rng_state() if self.lag_train == "twostage" else None
        if self.transfer_kind == "basis":
            self.phi = nn.Parameter(log_lag_basis(L))
            self.R = self.phi.shape[0]
            self.alpha = nn.Parameter(0.01 * torch.randn(C, k, self.R))
        else:
            self.R = 1
            self.alpha = nn.Parameter(0.01 * torch.randn(C, k))
        if self.dynamic:
            ds = getattr(configs, "dlt_dyn_dim", 16)
            self.summ = nn.Linear(T, ds)
            self.mod = nn.Sequential(nn.Linear(2 * ds, 32), nn.GELU(), nn.Linear(32, self.R))
            nn.init.zeros_(self.mod[-1].weight)
            nn.init.zeros_(self.mod[-1].bias)
        if self.parts in ("both", "obs") and self.transfer_kind != "lag0":
            self.g_obs = nn.Parameter(torch.ones(H))
        if self.parts in ("both", "pred"):
            self.g_pred = nn.Parameter(torch.ones(H))
        if rng is not None:
            torch.set_rng_state(rng)
            nn.init.zeros_(self.alpha)               # the opened transfer starts at 0: stage 2 starts from the base's forecast
        elif self.anchor == "probe":
            nn.init.zeros_(self.alpha)               # the model starts as the anchor's forecaster

    def branch_parameters(self):
        """The transfer: lag kernels, coefficients, their MLPs and the per-step gains."""
        for name, p in self.named_parameters():
            if not name.startswith(("linear.", "mlp.", "mixer.", "temporal.", "cycles.", "ncycles.")):
                yield p

    def anchor_parameters(self):
        """The anchor's part of the model (--dn_anchor probe): the linear map and the cycle (and with --dn_ncycle fit, the
        cycle of the normalised window)."""
        parts = ("linear.", "cycles.", "ncycles.") if self.ncycle == "fit" else ("linear.", "cycles.")
        return [p for name, p in self.named_parameters() if name.startswith(parts)]

    def backbone_parameters(self):
        """The base: every parameter outside the transfer."""
        branch = {id(p) for p in self.branch_parameters()}
        return [p for p in self.parameters() if id(p) not in branch]

    def close_branch(self, closed=True):
        """Two-stage training, stage 1: skip and freeze the transfer (the forecast is the base's)."""
        self.lag_closed = closed
        for p in self.branch_parameters():
            p.requires_grad_(not closed)

    @torch.no_grad()
    def prepare(self, train_data):
        """Before training, on the training split (src/data_provider/data_loader.py Windows, or its values [rows, C]): the
        neighbours and peak lags (src/layers/DLT_layers.py select_neighbours) and, with --dn_anchor probe, the anchor
        (src/layers/DLTNet_anchor.py): the cycle, the window normalisation and the linear map the model starts from."""
        values = getattr(train_data, "values", getattr(train_data, "data_x", train_data))
        if self.anchor == "probe":
            W = self.cycles.W if self.cycles is not None else 1
            fit_ncycle = self.ncycle == "fit" and self.ncycles is not None
            steps = getattr(train_data, "steps", getattr(train_data, "offset", 0))     # the phase of every row (Windows)
            a = probe(values, steps, self.seq_len, self.pred_len, W, self.use_norm, ncycle=self.ncycles.W if fit_ncycle else 0,
                      day=self.day)
            if self.cycles is not None:
                self.cycles.q.copy_(torch.as_tensor(a["cycle"]))
            if a["ncycle"] is not None:
                self.ncycles.q.copy_(torch.as_tensor(a["ncycle"]))
            self.linear.weight.copy_(torch.as_tensor(a["weight"]))
            self.linear.bias.copy_(torch.as_tensor(a["bias"]))
            cycle = "of {} steps".format(W) if W > 1 else "none"
            if a["share"] is not None:
                cycle += " (the days of the week: a share of {:.2f} kept, median over the variables)".format(float(np.median(a["share"])))
            print("[DLTNet] anchor: cycle {}{}, linear map (training MSE {:.4f})".format(
                cycle, " and one of {} steps in the normalised window".format(self.ncycles.W) if a["ncycle"] is not None else "", a["train_mse"]))
        if hasattr(self, "n_train"):
            self.n_train.fill_(float(values.shape[0]))
        if hasattr(self, "prepared"):
            self.prepared.fill_(True)
        if not hasattr(self, "idx"):
            return
        idx, lag = select_neighbours(values, self.k, self.L, self.ccf_len, device=self.idx.device, mode=self.neighbours, seed=self.neighbour_seed)
        self.idx.copy_(idx)
        self.lag.copy_(lag)
        print("[DLTNet] backbone={} transfer={} parts={}: k={} neighbours per variable ({}), peak lag 0 for {:.0%} of pairs".format(
            self.backbone, self.transfer_kind, self.parts, self.k, self.neighbours, (lag == 0).float().mean().item() if lag.numel() else 0.0))

    def _check_prepared(self):
        if not getattr(self, "_ready", False):
            if not bool(self.prepared):
                raise RuntimeError("DLTNet: not prepared (neighbours, anchor); call model.prepare(train_data) before training, or load a trained checkpoint")
            self._ready = True

    def base(self, xn, stats=None, marks=None, query=None):
        """the base forecast of the normalised windows xn [B, C, T] (stats [B, C, 3]: window mean, log standard deviation, level;
        marks [B, M, T]: time marks; query [B, C, T]: cycle segments at the phase of the window; used by the mixer): [B, C, H]"""
        y0 = self.linear(xn) + self.mlp(xn)
        if self.backbone == "ci":
            return y0
        nb, bucket, lags = self.mixer.graph(self.idx, self.lag)
        extra = self.temporal(xn) if self.backbone == "mamba" else None
        return y0 + self.mixer(xn, stats, marks, nb, bucket, extra, query, lags)

    def lead_weights(self):
        """--dn_shrink: the weight of the corrections at every lead h = 1..H, n / (n + kappa) with n = N / h [H]"""
        if not bool(self.n_train > 0):
            raise RuntimeError("DLTNet --dn_shrink: the rows of the training split are unknown (a checkpoint saved before --dn_shrink); "
                               "call model.prepare(train_data) or fill model.n_train")
        n = self.n_train / torch.arange(1, self.pred_len + 1, device=self.n_train.device, dtype=torch.float32)
        return n / (n + self.shrink)

    def _load_from_state_dict(self, state_dict, prefix, *args, **kwargs):
        key = prefix + "n_train"
        if hasattr(self, "n_train") and key not in state_dict:              # a checkpoint saved before --dn_shrink: keep the rows that
            state_dict[key] = self.n_train.detach().clone()                    # prepare() counted (0 without it)
        super()._load_from_state_dict(state_dict, prefix, *args, **kwargs)

    def coefficients(self, xn):
        """alpha [C, k, R] (basis) or [C, k] (one tap), times 1 + tanh(MLP([s_i || s_j])) with --dn_dynamic 1: [B, C, k, ...]"""
        if not self.dynamic:
            return self.alpha
        s = self.summ(xn)
        B, C, ds = s.shape
        pair = torch.cat([s.unsqueeze(2).expand(B, C, self.k, ds), s[:, self.idx]], dim=-1)
        m = 1 + torch.tanh(self.mod(pair))
        return self.alpha[None] * (m if self.transfer_kind == "basis" else m.squeeze(-1))

    def transfer_parts(self, xn, y0):
        """(f_obs, f_pred) [B, C, H] of the window xn and the base forecast y0; None for a part that is off"""
        coef = self.coefficients(xn)
        obs, pred = hasattr(self, "g_obs"), hasattr(self, "g_pred")
        if self.transfer_kind == "basis":
            H = y0.shape[-1]
            f_obs = observed_transfer(xn, self.phi, H, self.idx, coef) if obs else None
            f_pred = combine(predicted_basis(y0 - xn[..., -1:], self.phi), self.idx, coef) if pred else None
            return f_obs, f_pred
        T = xn.shape[-1]
        xo, d = split_trajectories(xn, y0)
        lag = torch.zeros_like(self.lag) if self.transfer_kind == "lag0" else self.lag
        f_obs = transfer(xo, T, self.idx, coef, lag=lag) if obs else None
        f_pred = transfer(d, T, self.idx, coef, lag=lag) if pred else None
        return f_obs, f_pred

    def forecast(self, x_enc, x_mark_enc=None, start=None):
        x = x_enc.permute(0, 2, 1)
        # x: [B, C, T]
        cyc = query = nq = ncyc = None
        raw = self.cycle_space == "raw"
        if self.cycles is not None:
            if start is None:
                raise ValueError("DLTNet with --dn_cycle needs start, the row of the first step of every window [B]")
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
        if hasattr(self, "prepared"):
            self._check_prepared()
        if query is not None and not raw:                                  # the cycle of the normalised window
            xn = xn - query
        if nq is not None:
            xn = xn - nq
        stats = marks = None
        if self.backbone != "ci":                                          # level: where 0 (the cycle) lies in the normalised window
            stats = torch.cat([mu, sd.log(), 3 * torch.tanh(-mu / (3 * sd))], dim=-1)
            if self.use_marks and x_mark_enc is not None and x_mark_enc.shape[-1] > 0:
                marks = x_mark_enc.permute(0, 2, 1)
        y0 = self.base(xn, stats, marks, query)
        y = y0
        if self.transfer_kind != "none" and not self.lag_closed:
            f_obs, f_pred = self.transfer_parts(xn, y0)
            if f_obs is not None:
                y = y + self.g_obs * f_obs
            if f_pred is not None:
                y = y + self.g_pred * f_pred
        if self.shrink > 0 and not self.training:                          # the corrections, shrunk toward the anchor by lead time
            anchor = self.linear(xn)
            y = anchor + self.lead_weights() * (y - anchor)
        if cyc is not None and not raw:                                    # forecasts of the residual, plus the cycle
            y, y0 = y + cyc, y0 + cyc
        if ncyc is not None:
            y, y0 = y + ncyc, y0 + ncyc
        y, y0 = y * sd + mu, y0 * sd + mu
        if cyc is not None and raw:
            y, y0 = y + cyc, y0 + cyc
        self._y0 = y0.permute(0, 2, 1) if self.training and self.aux > 0 and not self.lag_closed else None
        return y.permute(0, 2, 1)

    def forward(self, x_enc, x_mark_enc, x_dec, x_mark_dec, mask=None, start=None):
        return self.forecast(x_enc, x_mark_enc, start)[:, -self.pred_len:, :]

    def extra_loss(self, batch_x, outputs, batch_y):
        """--dn_aux x the loss of the base forecast of the last forward pass (training): the MSE or, with --freq_loss,
        that of the forecast (src/utils/losses.py forecast_loss)"""
        if self._y0 is None:
            return outputs.new_zeros(())
        y0 = self._y0[:, -self.pred_len:, -outputs.shape[-1]:]
        self._y0 = None
        return self.aux * forecast_loss(y0, batch_y, self.freq)

    def diagnostics(self):
        """result-row columns: the share of the selected pairs at peak lag 0 and the mean per-step gains"""
        out = {}
        if self.transfer_kind == "none":
            return out
        out["dn_lag0_share"] = round(float((self.lag == 0).float().mean()), 4)
        if hasattr(self, "g_obs"):
            out["dn_gain_obs"] = round(float(self.g_obs.detach().mean()), 4)
        if hasattr(self, "g_pred"):
            out["dn_gain_pred"] = round(float(self.g_pred.detach().mean()), 4)
        return out
