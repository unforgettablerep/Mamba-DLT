# DLTNet

Model code of DLTNet, a multivariate long-term forecaster that uses the neighbours of every variable and their lags,
with no Mamba or other sequence backbone.

## The model

1. **Base.** Each input window is normalised per variable (RevIN without affine). A linear map of the window plus an
   MLP gives the base forecast `y0`. The weights are shared by all variables (channel-independent).
2. **Neighbours.** Every variable gets `k` source variables: those with the largest `|CCF|` over lags `0..L` of the
   first differences on the training split, each with the lag of its peak.
3. **Forward lead-lag transfer.** A source `j` at lag `tau` moves its target `i` from the last observed step `T - 1` to
   `T - 1 + h` as `j` moved over the same span shifted by `tau`:

   `f_i(h) = sum_j sum_tau K_ij(tau) [x_j(T - 1 + h - tau) - x_j(T - 1 - tau)]`,  `h = 1..H`,

   where `x_j` is the window of `j` continued by its base forecast. The change splits at `T - 1` into an observed part
   `f_obs` (the window held at its last value) and a predicted part `f_pred` (the base forecast). The kernels
   `K_ij(tau) = sum_r alpha_ijr phi_r(tau)` sit on learned lag kernels with onsets 0, 1, 2, 4, ... up to `L` (0 to 32
   for `L` = 48). The coefficients are input-dependent: `alpha_ij (1 + tanh(MLP([s_i || s_j])))`, with `s` a summary of
   each window.
4. **Output.** `y = y0 + g_obs(h) f_obs + g_pred(h) f_pred`, with per-step gains that start at 1.

## Files

| File | Content |
| --- | --- |
| `src/model/DLTNet.py` | the model, `Model(configs)` |
| `src/layers/DLTNet_layers.py` | the transfer: lag kernels, observed and predicted parts |
| `src/layers/DLT_layers.py` | the neighbour selection (`select_neighbours`) |
| `src/configs/custom_DLTNet.py` | its options for an `argparse` parser (`add_dltnet_parser`) |

Requirements: Python 3, PyTorch, NumPy.

## Usage

With the repository root on the Python path (the modules import `src.*`), for example from the root:

```python
from types import SimpleNamespace

import torch.nn.functional as F

from src.model.DLTNet import Model

configs = SimpleNamespace(
    seq_len=96, pred_len=96, enc_in=7,          # look-back, horizon, variables
    d_model=256, e_layers=1, dropout=0.1,       # width, hidden layers and dropout of the base MLP
    dn_transfer="basis", dn_parts="both", dn_dynamic=1, dn_aux=0.5, dn_train="joint",
    dlt_k=8, dlt_L=48, dlt_dyn_dim=16, dlt_ccf_len=8000, dlt_neighbours="ccf", seed=2021)
model = Model(configs)
model.prepare(train_values)                    # [steps, variables], the scaled training split: selects the neighbours
y = model(x, None, None, None)                 # x [batch, seq_len, variables] -> [batch, pred_len, variables]
loss = F.mse_loss(y, target) + model.extra_loss(x, y, target)   # in training: + dn_aux x MSE of the base forecast
```

The neighbours and their lags are buffers of the model, so a saved `state_dict` carries them and a loaded model needs no
`prepare`. The other arguments of `forward` (time marks, decoder input) are not used.

## Options

| Option | Default | Meaning |
| --- | --- | --- |
| `dn_transfer` | `basis` | kernels: `basis` (lag kernels), `shift` (one tap at the CCF peak lag), `lag0` (lag 0 only), `none` (the base alone) |
| `dn_parts` | `both` | `both`, `obs` (observed changes only), `pred` (forecast changes only) |
| `dn_dynamic` | 1 | input-dependent coefficients (0: static) |
| `dn_aux` | 0.5 | weight of the MSE of the base forecast in `extra_loss` (0: off) |
| `dn_train` | `joint` | `joint`, or `twostage` (below) |
| `dlt_k`, `dlt_L` | 8, 48 | neighbours per variable (at most all others), largest lag |
| `dlt_dyn_dim` | 16 | size of the window summary of the input-dependent coefficients |
| `dlt_ccf_len` | 8000 | most recent training steps used to select the neighbours |
| `dlt_neighbours` | `ccf` | `ccf` (top-k), `random` (k random sources, seeded by `seed`), `all` |

The model also reads `seq_len`, `pred_len`, `enc_in`, `d_model`, `e_layers`, `dropout`, `use_norm` (default 1) and
`seed` from `configs`.

## Training

DLTNet was trained with `0.5 MSE + 0.5 L_lag + extra_loss`, where `L_lag` is the mean of
`|e_i(t) - e_j(t - tau_ij)|` (`e` = forecast minus target) over the selected pairs (`model.idx`, `model.lag`) and the
horizon steps `t >= tau_ij`. Settings: `d_model` 256, one hidden layer, dropout 0.1, Adam at 3e-3 halved every epoch,
batch 32, look-back 96, at most 20 epochs with early stopping on the validation loss (patience 3). The training loop and
`L_lag` are not part of this repository.

`dn_train="twostage"` is a validation guard, run by the training loop through the model's hooks:

1. With `close_branch(True)`, train `backbone_parameters()`: the base alone.
2. With `close_branch(False)`, train `branch_parameters()` on the frozen base. The transfer starts from zero
   coefficients.
3. Keep the transfer only if it lowers the validation loss; otherwise close it again.
