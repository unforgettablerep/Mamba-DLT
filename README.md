# DLTNet

DLTNet is a multivariate long-term forecaster. Each variable gets a channel-independent base forecast. A forward
lead-lag transfer then corrects it with the movements of the variable's neighbours at their lags. There is no Mamba or
other sequence backbone. This repository holds the model and its full training pipeline on the standard benchmarks:
ETT, Weather, ECL, Traffic, Exchange, Solar and PEMS.

## Quick start

```bash
pip install -r requirements.txt
bash scripts/download_data.sh                 # all datasets into data/ (or: bash scripts/download_data.sh ETT PEMS)
python run.py --dataset ETTh1 --pred_len 96   # train, validate and test one setting (seed 2021)
bash scripts/train.sh PEMS04                  # one dataset at its benchmark horizons (PEMS: 12 24 48 96)
bash scripts/train_all.sh                     # every dataset
```

Each run prints its test MSE and MAE and keeps its best checkpoint in `checkpoints/`. It also appends one row to
`results/results.tsv`: metrics, epochs, training time, parameter count, device, code version and all arguments.
`scripts/train.sh` writes a log per run to `logs/<dataset>_<pred_len>.log`. A GPU is used when available
(`--device auto`).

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

## Training

The loss is `(1 - a) MSE + a L_lag + dn_aux MSE(y0)`:

- `L_lag` is the lag-aligned residual loss: the mean of `|e_i(t) - e_j(t - tau_ij)|`, where `e` is the forecast minus
  the target. It is taken over the selected pairs and the horizon steps `t >= tau_ij`, with `a = 0.5` (`--lag_loss`).
- The last term keeps the base forecast a forecast of its own (`--dn_aux 0.5`).

Adam runs at 3e-3, halved after every epoch, for at most 20 epochs. Early stopping (patience 3) uses the MSE over every
validation window, and the best checkpoint is tested. The configuration is the same on every dataset:

| Setting | Value | Setting | Value |
| --- | --- | --- | --- |
| look-back `--seq_len` | 96 | base MLP `--d_model`, `--e_layers`, `--dropout` | 256, 1, 0.1 |
| batch `--batch_size` | 32 | neighbours `--dlt_k`, largest lag `--dlt_L` | 8 (at most all others), 48 |
| learning rate | 3e-3, halved every epoch | `--lag_loss`, `--dn_aux` | 0.5, 0.5 |
| epochs, patience | 20, 3 | seed | 2021 |

`--dn_train twostage` is an optional validation guard:

1. Train the base alone, with the transfer closed.
2. Train the transfer alone on the frozen base, starting from zero coefficients.
3. Keep the transfer only if it lowers the validation loss; otherwise the model is the base.

The result row then also has the test metrics of the base (`stage1_mse`, `stage1_mae`) and whether the transfer was
kept.

### On a GPU

`--device auto` (the default) trains on CUDA when PyTorch sees a GPU, and `--device cuda` stops if it does not. GPU runs
are not bit-identical to CPU runs, so give them a result file of their own:

```bash
export ARGS="--device cuda --result_file results/results_gpu.tsv"   # read by scripts/train.sh
bash scripts/train.sh ECL                                  # one dataset at its horizons
CUDA_VISIBLE_DEVICES=1 bash scripts/train.sh Traffic       # on another card
bash scripts/train_all.sh                                  # every dataset
python scripts/results_table.py --file results/results_gpu.tsv
```

## Datasets

| Dataset | Variables | Steps | Interval | Split (train : val : test) | Horizons |
| --- | --- | --- | --- | --- | --- |
| ETTh1, ETTh2 | 7 | 17,420 | 1 hour | 12 : 4 : 4 months | 96, 192, 336, 720 |
| ETTm1, ETTm2 | 7 | 69,680 | 15 minutes | 12 : 4 : 4 months | 96, 192, 336, 720 |
| Weather | 21 | 52,696 | 10 minutes | 7 : 1 : 2 | 96, 192, 336, 720 |
| ECL | 321 | 26,304 | 1 hour | 7 : 1 : 2 | 96, 192, 336, 720 |
| Traffic | 862 | 17,544 | 1 hour | 7 : 1 : 2 | 96, 192, 336, 720 |
| Exchange | 8 | 7,588 | 1 day | 7 : 1 : 2 | 96, 192, 336, 720 |
| Solar | 137 | 52,560 | 10 minutes | 7 : 1 : 2 | 96, 192, 336, 720 |
| PEMS03 | 358 | 26,208 | 5 minutes | 6 : 2 : 2 | 12, 24, 48, 96 |
| PEMS04 | 307 | 16,992 | 5 minutes | 6 : 2 : 2 | 12, 24, 48, 96 |
| PEMS07 | 883 | 28,224 | 5 minutes | 6 : 2 : 2 | 12, 24, 48, 96 |
| PEMS08 | 170 | 17,856 | 5 minutes | 6 : 2 : 2 | 12, 24, 48, 96 |

- **Splits and windows.** The protocol is that of the iTransformer and S-Mamba loaders. The validation and test windows
  take their look-back from the split before; on PEMS they lie inside each split. Every window is used: training
  drops only the last incomplete batch.
- **Scaling.** Values are standardised per variable with the statistics of the training split. MSE and MAE are reported
  on that scale.
- **PEMS.** The PEMS files give traffic flow, feature 0 of the `.npz` files.

## Options

`python run.py --help` lists every option. Besides those of the table above:

| Option | Default | Meaning |
| --- | --- | --- |
| `--dataset` | (required) | one of the datasets above |
| `--data_dir` | `./data` | where the data files are (layout of `scripts/download_data.sh`) |
| `--pred_len` | 96 | horizon |
| `--device` | `auto` | `auto` (CUDA when available), `cpu`, `cuda` |
| `--threads` | 0 | CPU threads of PyTorch (0: its default) |
| `--test_batch_size` | 0 | test batch size (0: `--batch_size`) |
| `--result_file` | `./results/results.tsv` | the TSV that gets one row per run |
| `--des` | | free label of the run (result row and checkpoint name) |
| `--dn_transfer` | `basis` | kernels: `basis` (lag kernels), `shift` (one tap at the CCF peak lag), `lag0` (lag 0 only), `none` (the base alone) |
| `--dn_parts` | `both` | `both`, `obs` (observed changes only), `pred` (forecast changes only) |
| `--dn_dynamic` | 1 | input-dependent coefficients (0: static) |
| `--dn_train` | `joint` | `joint`, or `twostage` (the validation guard) |
| `--dlt_dyn_dim` | 16 | size of the window summary of the input-dependent coefficients |
| `--dlt_ccf_len` | 8000 | most recent training steps used to select the neighbours |
| `--dlt_neighbours` | `ccf` | `ccf` (top-k), `random` (k random sources, seeded by `--seed`), `all` |

## Results

Seed 2021, look-back 96, the configuration above, one CPU thread per run. The tables give the test MSE and MAE on the
standardised scale. `python scripts/results_table.py --readme` rebuilds them from `results/results.tsv`.

<!-- results -->
Each cell gives MSE / MAE (device: cpu).

| Dataset | 96 | 192 | 336 | 720 | Mean |
| --- | ---: | ---: | ---: | ---: | ---: |
| ETTh1 | 0.389 / 0.399 | 0.449 / 0.432 | 0.489 / 0.457 | 0.546 / 0.505 | 0.468 / 0.448 |
| ETTh2 | 0.311 / 0.348 | 0.378 / 0.394 | 0.424 / 0.430 | 0.423 / 0.438 | 0.384 / 0.403 |
| Exchange | 0.085 / 0.205 | 0.177 / 0.300 | 0.350 / 0.425 | 1.494 / 0.819 | 0.526 / 0.437 |
| Solar | 0.220 / 0.256 | 0.258 / 0.280 |  |  |  |

| Dataset | 12 | 24 | 48 | 96 | Mean |
| --- | ---: | ---: | ---: | ---: | ---: |
| PEMS03 | 0.077 / 0.186 | 0.120 / 0.234 | 0.211 / 0.315 | 0.362 / 0.427 | 0.193 / 0.291 |
| PEMS04 | 0.084 / 0.192 | 0.120 / 0.236 | 0.191 / 0.305 | 0.342 / 0.423 | 0.184 / 0.289 |
| PEMS07 | 0.071 / 0.176 | 0.115 / 0.226 |  | 0.374 / 0.431 |  |
| PEMS08 | 0.083 / 0.188 | 0.127 / 0.235 | 0.243 / 0.327 | 0.484 / 0.460 | 0.234 / 0.303 |

Not finished yet: ETTm1, ETTm2, Weather, ECL, Traffic, Solar, PEMS07.
<!-- /results -->

## Using the model in your own code

With the repository root on the Python path:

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

- **Saved models.** The neighbours and their lags are buffers of the model, so a saved `state_dict` carries them. A
  loaded model needs no `prepare`.
- **Unused arguments.** `forward` ignores its other arguments (time marks, decoder input).
- **Lag-aligned loss.** `src/utils/losses.py` has it; the pairs are `model.idx` and `model.lag`.

## Files

| File | Content |
| --- | --- |
| `run.py` | train, validate and test one setting; writes the result row |
| `scripts/download_data.sh` | fetch the datasets into `data/` |
| `scripts/train.sh`, `scripts/train_all.sh` | one dataset at its horizons; every dataset |
| `scripts/results_table.py` | the tables of `results/results.tsv` (`--readme`: into this file; `--file`, `--device`: other runs) |
| `src/model/DLTNet.py` | the model, `Model(configs)` |
| `src/layers/DLTNet_layers.py` | the transfer: lag kernels, observed and predicted parts |
| `src/layers/DLT_layers.py` | the neighbour selection (`select_neighbours`) |
| `src/data_provider/data_loader.py` | datasets, splits, scaling and windows |
| `src/exp/exp_forecast.py` | training (joint or two-stage), validation and test |
| `src/utils/losses.py` | the lag-aligned residual loss |
| `src/configs/` | the options of `run.py` |
| `results/results.tsv` | one row per run |

## Notes

- **Many variables.** Above 64 variables the transfer takes the neighbours one slot at a time. Its backward pass
  recomputes the gathered sources instead of storing them, which keeps training memory near that of a single copy.
  ECL, Traffic, Solar and PEMS run this way; the results match the direct computation up to float32 rounding.
- **CPU time.** On one CPU thread an epoch takes about 2 s on Exchange and 4 to 10 minutes on Solar, ECL or PEMS03 at
  96 steps. PEMS07, Traffic and the long horizons of ECL and Solar take longer; use a GPU for them.
- **Reproducibility.** Runs on one CPU thread (`--threads 1`) are deterministic: rerunning a setting gives the same
  numbers.
