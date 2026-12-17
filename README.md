# DLTNet

DLTNet is a multivariate long-term forecaster that predicts every variable from its own window, its neighbours and
their lags. A learnable cycle per variable carries the periodic part. A channel-independent base, with a neighbour
mixer as a channel-dependent correction, forecasts the rest. A forward lead-lag transfer then corrects that forecast
with the movements of the variable's neighbours at their lags. A Mamba-2 temporal path is optional
(`--dn_backbone mamba`). This repository holds the model and its full training pipeline on the standard benchmarks:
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

With the defaults (`--dn_backbone mixer --dn_cycle 1`):

1. **Cycle.** Each input window is normalised per variable (RevIN without affine). Every variable has a learnable
   cycle, one period of the dataset long (`W` steps, table of the datasets). It is aligned with the phase of the window
   and taken out of it, and the model forecasts the rest. The cycle is added back to the forecast at the end (residual
   cycle forecasting, as in CycleNet).
2. **Base.** A linear map of the window plus an MLP, both shared by the variables (channel-independent), give the base
   forecast `y0`. The neighbour mixer adds a channel-dependent correction to it. The mixer's output layer starts at
   zero, so training starts from the channel-independent model.
   - Every variable is a token: the embedding of its window plus the embedding of its cycle at the phase of the window
     (the periodic query of TQNet: which variable, at which point of its cycle).
   - In each of 2 blocks a variable attends to itself, its `k` neighbours and a core token (the attention-weighted mean
     of all variables), then passes a feed-forward layer. The key and value of a neighbour carry an embedding of the
     bucket of its peak lag (0, 1, 2-3, 4-7, ..., up to `L`), as in the delay-aware attention of DeMa.
   - `--dn_backbone mamba` also gives every token temporal features: its window cut into patches of 8 steps, through a
     bidirectional Mamba-2 (SSD) block (`src/layers/DLTNet_mamba.py`).
   - `--dn_backbone ci` leaves the mixer out: the base is channel-independent.
3. **Neighbours.** Every variable gets `k` source variables: those with the largest `|CCF|` over lags `0..L` of the
   first differences on the training split, each with the lag of its peak. The mixer and the transfer share them.
4. **Forward lead-lag transfer.** A source `j` at lag `tau` moves its target `i` from the last observed step `T - 1` to
   `T - 1 + h` as `j` moved over the same span shifted by `tau`:

   `f_i(h) = sum_j sum_tau K_ij(tau) [x_j(T - 1 + h - tau) - x_j(T - 1 - tau)]`,  `h = 1..H`,

   where `x_j` is the window of `j` (without its cycle) continued by its base forecast. The change splits at `T - 1`
   into an observed part `f_obs` (the window held at its last value) and a predicted part `f_pred` (the base forecast).
   The kernels `K_ij(tau) = sum_r alpha_ijr phi_r(tau)` sit on learned lag kernels with onsets 0, 1, 2, 4, ... up to
   `L` (0 to 32 for `L` = 48). The coefficients are input-dependent: `alpha_ij (1 + tanh(MLP([s_i || s_j])))`, with
   `s` a summary of each window.
5. **Output.** `y = y0 + g_obs(h) f_obs + g_pred(h) f_pred + cycle`, with per-step gains that start at 1, then the
   window's mean and standard deviation are put back.

`--dn_backbone ci --dn_cycle 0` is the first version of DLTNet, the configuration of the tables under
[Results](#results). [Why the model changed](#why-the-model-changed) gives the reasons and the tests behind the new
defaults.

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
| base `--dn_backbone` | `mixer` | mixer `--dn_blocks`, `--dn_heads`, token width | 2, 4, `--d_model` |
| cycle `--dn_cycle` | 1 (length: the dataset's period) | window statistics, time marks in the mixer | off |

The cycle length is a property of the data, not a setting tuned per dataset: one day in steps, or one week for the
hourly ECL and Traffic, as in CycleNet and TQNet. Exchange (daily rates) has no cycle.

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
export ARGS="--device cuda --result_file results/results_gpu_v2.tsv"   # read by scripts/train.sh
bash scripts/train.sh PEMS04                               # one dataset at its horizons
CUDA_VISIBLE_DEVICES=1 bash scripts/train.sh Traffic       # on another card
bash scripts/train_all.sh                                  # every dataset
python scripts/results_table.py --file results/results_gpu_v2.tsv
```

Variants go into the same file under their own label (`--des`), and the table takes the label:

```bash
ARGS="--device cuda --result_file results/results_gpu_v2.tsv --des mamba --dn_backbone mamba" bash scripts/train_all.sh
ARGS="--device cuda --result_file results/results_gpu_v2.tsv --des ci_cycle --dn_backbone ci" bash scripts/train_all.sh
ARGS="--device cuda --result_file results/results_gpu_v2.tsv --des v1 --dn_backbone ci --dn_cycle 0" bash scripts/train_all.sh
python scripts/results_table.py --file results/results_gpu_v2.tsv --des mamba
```

`results_gpu.tsv` at the repository root holds the GPU runs of the first version (`--dn_backbone ci --dn_cycle 0`).

## Datasets

| Dataset | Variables | Steps | Interval | Split (train : val : test) | Horizons | Cycle `W` |
| --- | --- | --- | --- | --- | --- | --- |
| ETTh1, ETTh2 | 7 | 17,420 | 1 hour | 12 : 4 : 4 months | 96, 192, 336, 720 | 24 (a day) |
| ETTm1, ETTm2 | 7 | 69,680 | 15 minutes | 12 : 4 : 4 months | 96, 192, 336, 720 | 96 (a day) |
| Weather | 21 | 52,696 | 10 minutes | 7 : 1 : 2 | 96, 192, 336, 720 | 144 (a day) |
| ECL | 321 | 26,304 | 1 hour | 7 : 1 : 2 | 96, 192, 336, 720 | 168 (a week) |
| Traffic | 862 | 17,544 | 1 hour | 7 : 1 : 2 | 96, 192, 336, 720 | 168 (a week) |
| Exchange | 8 | 7,588 | 1 day | 7 : 1 : 2 | 96, 192, 336, 720 | none |
| Solar | 137 | 52,560 | 10 minutes | 7 : 1 : 2 | 96, 192, 336, 720 | 144 (a day) |
| PEMS03 | 358 | 26,208 | 5 minutes | 6 : 2 : 2 | 12, 24, 48, 96 | 288 (a day) |
| PEMS04 | 307 | 16,992 | 5 minutes | 6 : 2 : 2 | 12, 24, 48, 96 | 288 (a day) |
| PEMS07 | 883 | 28,224 | 5 minutes | 6 : 2 : 2 | 12, 24, 48, 96 | 288 (a day) |
| PEMS08 | 170 | 17,856 | 5 minutes | 6 : 2 : 2 | 12, 24, 48, 96 | 288 (a day) |

- **Splits and windows.** The protocol is that of the iTransformer and S-Mamba loaders. The validation and test windows
  take their look-back from the split before; on PEMS they lie inside each split. Every window is used: training
  drops only the last incomplete batch.
- **Scaling.** Values are standardised per variable with the statistics of the training split. MSE and MAE are reported
  on that scale.
- **PEMS.** The PEMS files give traffic flow, feature 0 of the `.npz` files.
- **Phase.** Every window carries the row of its first step in the whole series; its remainder modulo `W` is the phase
  of the window in the cycle.
- **Time marks.** The files with time stamps (ETT, Weather, ECL, Traffic, Exchange) also give the time marks of the
  iTransformer and S-Mamba code (hour of day, day of week, day of month, day of year, in [-0.5, 0.5]). The mixer uses
  them only with `--dn_marks 1`.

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
| `--dn_backbone` | `mixer` | `mixer` (channel-independent base plus the neighbour mixer), `mamba` (the mixer with the Mamba-2 temporal path), `ci` (channel-independent base alone) |
| `--dn_cycle` | 1 | the learnable cycle of every variable (0: off) |
| `--dn_blocks`, `--dn_heads`, `--dn_ff` | 2, 4, 0 | mixer blocks, attention heads, feed-forward width (0: `--d_model`) |
| `--dn_stats` | 0 | window mean and log standard deviation in the mixer tokens |
| `--dn_marks` | 0 | time-mark tokens in the mixer (datasets with time stamps) |
| `--dn_patch`, `--dn_tdim`, `--dn_tblocks`, `--dn_state` | 8, 64, 1, 16 | temporal path of `mamba`: patch length, token width, bidirectional Mamba-2 blocks, state size |

## Results

These are the results of the first version of DLTNet (`--dn_backbone ci --dn_cycle 0`): seed 2021, look-back 96, one
CPU thread per run. The tables give the test MSE and MAE on the standardised scale.
`python scripts/results_table.py --readme` rebuilds them from `results/results.tsv`. The GPU runs of the same version,
all 13 datasets, are in `results_gpu.tsv` (`python scripts/results_table.py --file results_gpu.tsv`). The full benchmark
of the current defaults is still to be run ([On a GPU](#on-a-gpu)).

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

## Why the model changed

The first version (a channel-independent base plus the transfer) was ahead of S-Mamba on ETTm1, ETTm2 and Weather. It
was behind on the datasets with many variables or a strong daily cycle. The table gives GPU runs, mean MSE over the four
horizons; S-Mamba was trained with the same protocol and seed (the runs of the mambadlt repository), with its own settings
per dataset:

| Dataset | First version | S-Mamba | Gap |
| --- | ---: | ---: | ---: |
| PEMS07 | 0.192 | 0.091 | +112% |
| PEMS04 | 0.185 | 0.096 | +93% |
| PEMS08 | 0.233 | 0.157 | +49% |
| PEMS03 | 0.193 | 0.133 | +46% |
| Traffic | 0.501 | 0.414 | +21% |
| Exchange | 0.418 | 0.364 | +15% |
| ECL | 0.192 | 0.174 | +11% |
| Solar | 0.259 | 0.243 | +7% |

The gap grew with the horizon: on PEMS04 it was +15% at 12 steps and +180% at 96. There are three causes:

1. **No phase.** The per-window normalisation takes out the level of the window, and nothing in the base tells where
   in the day the window lies. A 96-step forecast on PEMS (8 hours) depends on the time of day. S-Mamba ran without
   normalisation on PEMS04 and PEMS07, so it sees the level. The models that lead on PEMS (CycleNet, TQNet) carry a
   learnable cycle aligned by phase.
2. **Channel independence.** On datasets with hundreds of correlated variables, models with variate tokens
   (iTransformer, S-Mamba) lead. The transfer reached the neighbours only through linear lag kernels.
3. **Tuning.** The S-Mamba runs used settings per dataset: learning rate, width, depth, normalisation and time marks.
   DLTNet uses one configuration everywhere.

Recent work (2024 to 2026) suggested these changes:

| Work | Idea | In DLTNet |
| --- | --- | --- |
| [CycleNet](https://arxiv.org/abs/2409.18479) (NeurIPS 2024) | residual cycle forecasting: a learnable cycle per variable, aligned by phase | `--dn_cycle` |
| [TQNet](https://arxiv.org/abs/2505.12917) (ICML 2025) | periodic learnable queries in an attention across variables | the cycle at the window's phase in every mixer token |
| [DeMa](https://arxiv.org/abs/2601.05527) (2026) | Mamba-2 temporal path over patches; delay-aware attention across variables from cross-correlation delays | `--dn_backbone mamba`; the peak-lag buckets in the mixer's keys and values |
| [DMamba](https://arxiv.org/abs/2602.09081) (2026) | a channel-independent MLP for the trend, a cross-variable Mamba for the rest | the mixer as a correction on the channel-independent base |
| [iTransformer](https://arxiv.org/abs/2310.06625), [S-Mamba](https://arxiv.org/abs/2403.11144) | variate tokens | the mixer's tokens |
| [Mamba-2](https://arxiv.org/abs/2405.21060) | SSD: a selective state space with a scalar decay per head, and its quadratic dual form | `SSD` in `src/layers/DLTNet_mamba.py` |

Two further ideas were tried in the mixer and left off by default: the window mean and log standard deviation in the
tokens (`--dn_stats 1`, to show the level) and the time-mark tokens (`--dn_marks 1`). On ETTh1 at 720 steps the mixer
with the cycle reached a test MSE of 0.780 with both, 0.575 with the marks alone, and 0.517 with neither.

<!-- tests -->
Tests on one CPU thread (seed 2021, test MSE). The first version is `--dn_backbone ci --dn_cycle 0`, from
`results/results.tsv`, or from `results_gpu.tsv` where marked *:

| Setting | First version | `ci` + cycle | `mixer` + cycle (default) | `mamba` + cycle | S-Mamba |
| --- | ---: | ---: | ---: | ---: | ---: |
| PEMS08 96 | 0.484 | 0.312 | 0.244 | | 0.282 |
| PEMS04 96 | 0.342 | 0.220 | 0.189 † | | 0.123 |
| Weather 96 | 0.162 * | 0.157 | 0.156 | 0.155 | 0.168 |
| ETTm1 96 | 0.314 * | 0.306 | 0.308 | | 0.332 |
| ETTh1 96 | 0.389 | 0.388 | 0.390 | | 0.389 |
| ETTh1 720 | 0.546 | 0.547 | 0.517 | 0.513 | 0.511 |
| ETTh2 96 | 0.311 | | 0.306 | | 0.296 |
| ETTh2 720 | 0.423 | 0.440 | 0.447 | | 0.433 |
| Exchange 96 | 0.085 | no cycle | 0.085 | | 0.087 |
| Exchange 720 | 1.494 | no cycle | 1.692 | | 0.857 |

† The best checkpoint (epoch 9) of a run that was still training; its validation MSE had almost stopped falling.

- **The cycle** gave the largest gain: a third of the error on PEMS at 96 steps, about 3% on Weather and 2% on ETTm1.
  It made ETTh2 at 720 steps 4% worse.
- **The mixer** took another 22% off PEMS08 and 14% off PEMS04, and stayed within 1% of the channel-independent base on
  Weather, ETTm1 and ETTh1 at 96 steps, as its zero start intends. PEMS04 at 96 steps is still 53% behind S-Mamba,
  which ran there without normalisation.
- **Exchange at 720 steps** has 41 validation windows, and the epoch they pick decides the test result: the first
  version gave 1.494 on CPU and 1.061 on GPU with the same settings. One seed says little there.
- **The Mamba-2 path** was under 1% better than the mixer where it was tried (Weather 96, ETTh1 720). It costs about
  three times as much on datasets with many variables, so it is an option, not the default, until the GPU runs compare
  it on all datasets.
<!-- /tests -->

## Using the model in your own code

With the repository root on the Python path:

```python
from types import SimpleNamespace

import torch.nn.functional as F

from src.model.DLTNet import Model

configs = SimpleNamespace(
    seq_len=96, pred_len=96, enc_in=7,          # look-back, horizon, variables
    d_model=256, e_layers=1, dropout=0.1,       # width, hidden layers and dropout of the base MLP (and the mixer)
    dn_backbone="mixer", dn_blocks=2, dn_heads=4, dn_ff=0,
    dn_cycle=1, cycle_len=24,                   # the cycle and its length in steps (a day of hourly data)
    dn_transfer="basis", dn_parts="both", dn_dynamic=1, dn_aux=0.5, dn_train="joint",
    dlt_k=8, dlt_L=48, dlt_dyn_dim=16, dlt_ccf_len=8000, dlt_neighbours="ccf", seed=2021)
model = Model(configs)
model.prepare(train_values)                    # [steps, variables], the scaled training split: selects the neighbours
y = model(x, None, None, None, start=start)    # x [batch, seq_len, variables] -> [batch, pred_len, variables]
loss = F.mse_loss(y, target) + model.extra_loss(x, y, target)   # in training: + dn_aux x MSE of the base forecast
```

- **Phase.** `start` [batch] is the row of the first step of every window in the whole series (the loaders of
  `src/data_provider/data_loader.py` give it); the cycle is read at `start mod cycle_len`. With `dn_cycle=0` it is not
  needed.
- **Saved models.** The neighbours and their lags are buffers of the model, so a saved `state_dict` carries them. A
  loaded model needs no `prepare`.
- **Unused arguments.** `forward` reads the time marks (its second argument) only with `dn_marks=1` and ignores the
  decoder input.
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
| `src/layers/DLTNet_mixer.py` | the neighbour mixer (`--dn_backbone mixer`) |
| `src/layers/DLTNet_mamba.py` | the Mamba-2 temporal path (`--dn_backbone mamba`) and the cycles |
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
- **CPU time.** With the defaults, an epoch on one CPU thread takes about 30 s on ETTh1, 4 minutes on Weather at 96 steps
  and 10 minutes on PEMS08: three to four times the channel-independent base (`--dn_backbone ci`). The Mamba-2 path
  (`--dn_backbone mamba`) costs about three times the mixer on datasets with many variables. Use a GPU for ECL,
  Traffic, Solar and PEMS.
- **Reproducibility.** Runs on one CPU thread (`--threads 1`) are deterministic: rerunning a setting gives the same
  numbers.
