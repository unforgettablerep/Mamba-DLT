# CloCo

CloCo, a **clo**sed-form forecaster with learned **co**rrections, is a multivariate long-term forecaster that predicts
every variable from its own window and from its neighbours, the variables that move with it. Its closed-form forecaster
is fitted on the training split before any training: a cycle per variable and a linear map of the window. On top of it,
two learned corrections add what it misses:

- an MLP of the window, shared by the variables;
- a neighbour mixer, in which every variable attends to its neighbours and to a summary of all variables.

The training loss also compares the errors of every variable with those of its neighbours. The corrections start at
zero, so training starts from the closed-form forecaster, and at long lead times they are shrunk toward it, the more the
fewer horizons the training split holds.

**Status (28 December 2026).** This version is without the lags between the variables, in which the ablation of the last
one found no gain ([Why the lags were removed](#why-the-lags-were-removed)). Its GPU runs are done, the repeats with two
more seeds and the comparison with GTR on the measured sensors of PEMS included: the [results](#results) and [what the
runs decided](#what-the-runs-decided). The paper needs no further run ([What can still run](#what-can-still-run)). The
model needs both its closed form and its corrections. On the datasets with at least 21 variables, reading other variables
lowers the MSE by about 3%, a third of what removing the whole neighbour mixer suggests, and which variables are read
hardly matters. The results of the versions with the lags are in [HISTORY.md](HISTORY.md), and their last code is commit
`a568238`.

This repository holds the model and its full training pipeline on the standard benchmarks: ETT, Weather, ECL, Traffic,
Exchange, Solar and PEMS. Its name comes from the project that the model started from, a Mamba model with a lead-lag
transfer. CloCo needs neither: a Mamba-2 temporal path is optional (`--dn_backbone mamba`), and none of the GPU runs uses
it.

**The names changed on 24 December 2026.** Until then the model was called DLTNet, after the distributed-lag transfer that
it no longer has, and its closed-form forecaster the *anchor*. The code is otherwise the same, and what was written with
the former names still works: old commands (`--dn_anchor` is `--dn_closed_form`, the variant `no_anchor` is
`no_closed_form`), old result files and old checkpoints. `FORMER` in `src/utils/results.py` lists the names. The prefix
`--dn_` of the options stays.

## Quick start

```bash
pip install -r requirements.txt
bash scripts/download_data.sh                 # all datasets into data/ (or: bash scripts/download_data.sh ETT PEMS)
python run.py --dataset ETTh1 --pred_len 96   # train, validate and test one setting (seed 2021)
bash scripts/train.sh PEMS04                  # one dataset at its benchmark horizons (PEMS: 12 24 48 96)
bash scripts/train_all.sh                     # every dataset
python scripts/results_table.py --file results/v6/runs.tsv      # the tables of these runs
```

Each run prints its test MSE and MAE and keeps its best checkpoint in `checkpoints/`. It also appends one row to
`results/v6/runs.tsv`: metrics, epochs, training time, parameter count, device, code version and all arguments.
`scripts/train.sh` writes a log per run to `logs/<dataset>_<pred_len>.log`. A GPU is used when available
(`--device auto`). The experiments of the paper have a launcher of their own, `scripts/experiments.py`
([The experiments of the paper](#the-experiments-of-the-paper)).

## The model

With the defaults:

1. **Normalisation.** Each input window is normalised per variable (RevIN without affine), on every dataset;
   [Normalisation](#normalisation) gives the reasons.
2. **Closed-form forecaster.** Before training, `prepare` fits it on the training split
   (`src/layers/closed_form.py`):
   - **Cycle.** The cycle of a variable covers a week (`W` steps, table of the datasets). It is the mean of its
     standardised training values at every phase of the day, plus the deviation of each day of the week from that
     mean, shrunk by the share of the deviation that repeats from the odd weeks of the training split to the even ones
     ([One cycle for every dataset](HISTORY.md#one-cycle-for-every-dataset) has the tests). It is taken out of the
     window before the normalisation and added back to the forecast at the end: residual cycle forecasting, as in
     CycleNet, with the cycle computed instead of learned.
   - **Linear map.** A ridge regression from the normalised window to the normalised horizon, both without the cycle,
     shared by the variables and fitted on every training window. Each window is weighted by its variance, so that the
     fit minimises the MSE on the standardised scale; the ridge is 1e-4 times the mean diagonal of the Gram matrix.

   The cycle and the linear map stay fixed in training (`--dn_closed_form_lr 0`).
3. **Neighbours.** `prepare` also gives every variable its `k = 8` neighbours (at most all others): the variables that
   move with it inside the look-back windows (`src/layers/neighbours.py`). The last 8,000 steps of the training
   split, without their cycle, are cut into windows of `T` steps, one every half window, and each window is normalised as
   the model normalises its input. The neighbours have the largest absolute correlation inside the windows, averaged over
   the windows. So they are chosen on what the mixer reads. They stay fixed, and the mixer and the pair loss use the same
   ones.
4. **Corrections.** Two learned parts add to the closed-form forecast. Each starts at zero (its output layer), so the
   model is the closed-form forecaster before the first gradient step:
   - **MLP.** An MLP of the window with one hidden layer of `--d_model` units, shared by the variables
     (channel-independent).
   - **Neighbour mixer** (channel-dependent):
     - Every variable is a token: the embedding of its window plus the embedding of its cycle at the phase of the
       window (the periodic query of TQNet: which variable, at which point of its cycle).
     - In each of 2 blocks a variable attends to itself, its `k` neighbours and a core token (the attention-weighted
       mean of all variables), then passes a feed-forward layer. An embedding in the keys and values tells the variable
       itself from its neighbours.
     - `--dn_backbone mamba` also gives every token temporal features: its window cut into patches of 8 steps, through
       a bidirectional Mamba-2 (SSD) block (`src/layers/mamba.py`). `--dn_backbone ci` leaves the mixer out.
5. **Output.** `y = linear map + w(h) (MLP + mixer)`. In validation and test the corrections get the weight
   `w(h) = n / (n + 15)` at lead `h`, with `n = N / h` for the `N` rows of the training split (`--dn_shrink 15`;
   [Long forecasts and all variables](HISTORY.md#long-forecasts-and-all-variables) has the tests); in training
   `w(h) = 1`. The window's mean and standard deviation are then put back, and the cycle is added.

`--dn_closed_form none` starts from PyTorch's initialisation instead: the cycle is learned from zero in the normalised
window (as in CycleNet), and the linear map is trained with the rest.

## Training

The loss is `L + 0.5 L_pair`:

- `L` is the loss of FreDF ([Wang et al., ICLR 2025](https://arxiv.org/abs/2402.02399)), `(1 - b) MSE + b mean |F(e)|`,
  where `e` is the forecast minus the target and `F` the orthonormal DFT over the horizon, with `b = 0.8`
  (`--freq_loss`; 0 gives the MSE). It weighs the level of a long forecast less than the MSE does;
  [Where the third version lags](HISTORY.md#where-the-third-version-lags) has the tests that made it the default.
- `L_pair` is the mean of `|e_i(t) - e_j(t)|` over the neighbours `j` of every variable `i` and the steps `t` of the
  horizon (`--pair_loss`; 0 turns it off). It asks a variable and its neighbours to err alike, so that the forecast keeps
  the differences between them. It is not a new loss but a form of CvLoss ([Ding et al., NeurIPS
  2026](https://arxiv.org/abs/2608.05742)), which penalises the differences between the errors of pairs of variables, patch
  by patch, at the same and at different times: here the pairs are the neighbours, compared step by step at the same time.

Adam runs at 3e-3 for at most 20 epochs. The rate rises linearly from 0 over the first epoch (`--warmup 1`), stays at
3e-3 for two epochs, and is then halved after every epoch. The MSE over every validation window is checked every 50
training steps and after every epoch (`--val_steps 50`). The best checkpoint is tested, and training stops after 3
epochs without a better one. Every run first prints the validation MSE of the closed-form forecaster as epoch 0. That is
not a checkpoint: the tested model always holds its trained corrections. The configuration is the same on every dataset:

| Setting | Value | Setting | Value |
| --- | --- | --- | --- |
| look-back `--seq_len` | 96 | base MLP `--d_model`, `--e_layers`, `--dropout` | 256, 1, 0.1 |
| batch `--batch_size` | 32 | neighbours `--dn_k`, `--dn_neighbours` | 8 (at most all others), `window` |
| learning rate | 3e-3: warm-up over the first epoch, halved from the fourth | pair loss `--pair_loss` | 0.5 |
| epochs, patience | 20, 3 | validation `--val_steps` | every 50 steps and every epoch |
| normalisation `--use_norm` | 1 (RevIN) | closed form `--dn_closed_form`, `--dn_closed_form_lr` | `probe`, 0 (fixed) |
| base `--dn_backbone` | `mixer` | mixer `--dn_blocks`, `--dn_heads`, token width | 2, 4, `--d_model` |
| cycle `--dn_cycle` | 1 (a week, shrunk toward a day) | window statistics, time marks in the mixer | off |
| seed | 2021 | forecast loss `--freq_loss` | 0.8 (FreDF) |
| shrinkage by lead time `--dn_shrink` | 15 (validation and test) | all-variable attention in the mixer `--dn_global` | 0 (off) |

**One configuration.** Every option has the same value on every dataset; no dataset gets a setting of its own. What
still differs between datasets follows from the data or from the benchmark, by one rule for all:

- **The cycle** is one week on every dataset, shrunk toward one day by one rule: 168 steps of hourly data, 672 of
  15-minute, 1,008 of 10-minute, 2,016 of 5-minute and 7 of daily data. How much of the week a variable keeps is
  estimated from its training split, as its cycle is.
- **The neighbours** are the `k = 8` variables with the largest correlation inside the windows of the training split, at
  most all the other variables (`k = C - 1` on ETT and Exchange). The weights of `--dn_shrink` follow the rows of the
  training split.
- **The benchmark** fixes the splits and the horizons (12 to 96 steps on PEMS, 96 to 720 elsewhere), as in the
  iTransformer and S-Mamba loaders, so that the results compare with the published ones.
- **The data rules** (`--fill_sentinel 1 --clock_phase 1`) treat a missing value and a missing time stamp the same way in
  every file; only Weather has any ([The Weather file](#the-weather-file)).

The warm-up and the checks inside an epoch keep the corrections from overshooting on the small datasets. There the
closed-form forecaster is already strong, and one epoch at the full rate takes the corrections past their best ([Why the
model changed](HISTORY.md#why-the-model-changed) has the numbers).

Every result row has the validation MSE of the tested checkpoint (`val_mse`) and of the closed-form forecaster
(`closed_form_val_mse`, in older files `anchor_val_mse`), so that variants can be compared on the validation split. A
variant gets its own label:

```bash
python run.py --dataset ETTh1 --pred_len 96 --pair_loss 0 --des no_pair_loss
ARGS="--device cuda --dn_backbone mamba --des mamba" bash scripts/train_all.sh       # read by scripts/train.sh
CUDA_VISIBLE_DEVICES=1 bash scripts/train.sh Traffic                                 # on another card
python scripts/results_table.py --file results/v6/runs.tsv --des mamba
python scripts/compare_runs.py --file results/v6/runs.tsv --base "" --new mamba      # against the runs without a label
```

`--device auto` (the default) trains on CUDA when PyTorch sees a GPU, and `--device cuda` stops if it does not. GPU runs
are not bit-identical to CPU runs, so give them a result file of their own (`--result_file`).

## Results

The test MSE and MAE of the configuration on the standardised scale: seed 2021, look-back 96
(`results/v6/main.tsv`, label `v6`; `python scripts/results_table.py --readme` writes the tables here).

<!-- results -->
Each cell gives MSE / MAE (device: cuda, --dn_backbone mixer --dn_cycle 1 (a week) --dn_closed_form probe --freq_loss 0.8 --dn_shrink 15).

| Dataset | 96 | 192 | 336 | 720 | Mean |
| --- | ---: | ---: | ---: | ---: | ---: |
| ETTh1 | 0.364 / 0.389 | 0.410 / 0.418 | 0.451 / 0.441 | 0.476 / 0.475 | 0.425 / 0.431 |
| ETTh2 | 0.290 / 0.343 | 0.380 / 0.401 | 0.418 / 0.433 | 0.425 / 0.449 | 0.378 / 0.406 |
| ETTm1 | 0.300 / 0.344 | 0.346 / 0.372 | 0.378 / 0.399 | 0.426 / 0.431 | 0.363 / 0.386 |
| ETTm2 | 0.164 / 0.253 | 0.235 / 0.300 | 0.295 / 0.339 | 0.398 / 0.399 | 0.273 / 0.323 |
| Weather | 0.160 / 0.213 | 0.219 / 0.268 | 0.276 / 0.308 | 0.353 / 0.360 | 0.252 / 0.287 |
| ECL | 0.131 / 0.224 | 0.147 / 0.240 | 0.159 / 0.255 | 0.191 / 0.288 | 0.157 / 0.252 |
| Traffic | 0.394 / 0.249 | 0.417 / 0.258 | 0.436 / 0.266 | 0.475 / 0.286 | 0.430 / 0.265 |
| Exchange | 0.083 / 0.198 | 0.172 / 0.293 | 0.319 / 0.407 | 0.823 / 0.681 | 0.349 / 0.395 |
| Solar | 0.175 / 0.231 | 0.207 / 0.255 | 0.234 / 0.263 | 0.243 / 0.277 | 0.215 / 0.257 |

| Dataset | 12 | 24 | 48 | 96 | Mean |
| --- | ---: | ---: | ---: | ---: | ---: |
| PEMS03 | 0.063 / 0.163 | 0.079 / 0.182 | 0.105 / 0.208 | 0.147 / 0.240 | 0.098 / 0.198 |
| PEMS04 | 0.068 / 0.164 | 0.077 / 0.175 | 0.089 / 0.190 | 0.106 / 0.209 | 0.085 / 0.185 |
| PEMS07 | 0.052 / 0.137 | 0.062 / 0.149 | 0.077 / 0.165 | 0.095 / 0.181 | 0.071 / 0.158 |
| PEMS08 | 0.068 / 0.157 | 0.085 / 0.173 | 0.115 / 0.195 | 0.170 / 0.221 | 0.109 / 0.187 |
<!-- /results -->

The runs are in `results.zip` (`unzip results.zip "results/v6/*"` puts them into `results/v6/` of a fresh clone).

**Three seeds.** The mean over the seeds 2021, 2022 and 2023 of the errors averaged over the four horizons, ± the
standard deviation over the seeds, and beside it MSE / MAE of the control whose mixer reads no other variable
(`self_only`) and of the model without the neighbour mixer and the pair loss (`no_neighbours`), three seeds each
(`main.tsv`, `ablation.tsv` and `seeds.tsv`). These are the numbers of the paper:

| Dataset | MSE | MAE | `self_only` | `no_neighbours` |
| --- | ---: | ---: | ---: | ---: |
| ETTh1 | 0.426 ± 0.0019 | 0.431 ± 0.0010 | 0.427 / 0.431 | 0.425 / 0.432 |
| ETTh2 | 0.380 ± 0.0019 | 0.407 ± 0.0006 | 0.377 / 0.406 | 0.378 / 0.407 |
| ETTm1 | 0.363 ± 0.0011 | 0.387 ± 0.0006 | 0.365 / 0.388 | 0.375 / 0.398 |
| ETTm2 | 0.273 ± 0.0003 | 0.323 ± 0.0002 | 0.271 / 0.321 | 0.271 / 0.322 |
| Weather | 0.251 ± 0.0010 | 0.286 ± 0.0013 | 0.249 / 0.281 | 0.273 / 0.316 |
| ECL | 0.157 ± 0.0003 | 0.252 ± 0.0002 | 0.162 / 0.254 | 0.168 / 0.261 |
| Traffic | 0.430 ± 0.0001 | 0.265 ± 0.0001 | 0.441 / 0.270 | 0.469 / 0.288 |
| Exchange | 0.353 ± 0.0034 | 0.397 ± 0.0020 | 0.352 / 0.396 | 0.356 / 0.398 |
| Solar | 0.213 ± 0.0024 | 0.257 ± 0.0014 | 0.216 / 0.250 | 0.222 / 0.270 |
| PEMS03 | 0.099 ± 0.0002 | 0.198 ± 0.0004 | 0.105 / 0.204 | 0.115 / 0.212 |
| PEMS04 | 0.085 ± 0.0002 | 0.184 ± 0.0001 | 0.088 / 0.190 | 0.092 / 0.195 |
| PEMS07 | 0.072 ± 0.0001 | 0.158 ± 0.0001 | 0.074 / 0.162 | 0.077 / 0.165 |
| PEMS08 | 0.110 ± 0.0005 | 0.187 ± 0.0003 | 0.114 / 0.194 | 0.124 / 0.199 |

**Beside the closed-form forecaster and the version with the lags.** The closed-form forecaster alone is what training
starts from (`python scripts/cycle_check.py --dataset all --horizons all`: no training, on the CPU). `abl_f` is the
nearest version with the lags: without the transfer, but with three smaller uses of them (`results_gpu_v5.tsv`). Test MSE
/ MAE, the mean over the four horizons, and the mean relative change of the MSE by this version (negative: better), below
± its standard error over the datasets:

| Dataset | Closed form alone | With the lags (`abl_f`) | This version (`v6`) | Validation, against the closed form | Validation, against `abl_f` | Test, against `abl_f` |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| ETTh1 | 0.428 / 0.431 | 0.430 / 0.434 | 0.425 / 0.431 | -1.4% | -0.2% | -1.1% |
| ETTh2 | 0.375 / 0.404 | 0.380 / 0.407 | 0.378 / 0.406 | -2.0% | +0.6% | -0.6% |
| ETTm1 | 0.391 / 0.409 | 0.375 / 0.392 | 0.363 / 0.386 | -6.5% | -0.3% | -3.0% |
| ETTm2 | 0.279 / 0.330 | 0.273 / 0.322 | 0.273 / 0.323 | -2.9% | +0.4% | +0.2% |
| Weather | 0.292 / 0.340 | 0.245 / 0.282 | 0.252 / 0.287 | -8.0% | +1.2% | +3.2% |
| ECL | 0.170 / 0.266 | 0.157 / 0.252 | 0.157 / 0.252 | -8.1% | -0.9% | +0.3% |
| Traffic | 0.488 / 0.312 | 0.430 / 0.264 | 0.430 / 0.265 | -8.8% | -0.1% | +0.2% |
| Exchange | 0.353 / 0.396 | 0.354 / 0.397 | 0.349 / 0.395 | -5.5% | -0.4% | -0.5% |
| Solar | 0.248 / 0.323 | 0.211 / 0.255 | 0.215 / 0.257 | -17.5% | +0.3% | +1.4% |
| PEMS03 | 0.121 / 0.219 | 0.098 / 0.198 | 0.098 / 0.198 | -10.5% | +0.5% | +0.0% |
| PEMS04 | 0.095 / 0.200 | 0.085 / 0.184 | 0.085 / 0.185 | -9.8% | -0.3% | -0.1% |
| PEMS07 | 0.080 / 0.168 | 0.071 / 0.158 | 0.071 / 0.158 | -17.1% | +0.1% | +0.8% |
| PEMS08 | 0.130 / 0.204 | 0.115 / 0.188 | 0.109 / 0.187 | -15.1% | -3.3% | -4.6% |
| Mean of the 52 changes | | | | -8.7% ± 1.5 | -0.2% ± 0.3 | -0.3% ± 0.5 |

Against the version with all its lags (`v4`) the change is -1.0% ± 0.6 on validation and -1.7% ± 0.9 on test. Weather is
the exception: this version is worse there than both others, by 1.2% (`abl_f`) and 1.4% (`v4`) on validation and by 3.2%
and 4.1% on test. On Solar it is level with `v4` on validation (+0.3%) and 4.4% worse on test.

**Against the published results.** `python scripts/compare_latest.py` sets the test results beside those reported for
the latest models (seed 2021, look-back 96, the mean over the horizons). With three seeds, CloCo has the lowest MSE of
the models of the paper's Table 1 on six of the 13 datasets (ETTm1, ECL, Exchange, PEMS04, PEMS07, PEMS08) and the
lowest MAE on four. The MSE is the lowest with every single seed on all of them but Exchange, where the lead (0.5%) is
within the spread over the seeds. CloCo is 10% to 13% above the lowest MSE on PEMS03, Weather, ETTh2 and Solar, and 6%
on Traffic. The script's list is longer (`--all`): there Fredformer is lower on Exchange (0.333) and PhaseOT on ETTm1
(0.357), which leaves four. [Against the latest models](HISTORY.md#against-the-latest-models) has that table for `v4`,
with the sources and what the comparison can and cannot say.

## Why the lags were removed

The versions until 23 December 2026 used the lags between the variables in four places: a forward lead-lag transfer (a
variable moves as its neighbours moved, at their lags), embeddings of the peak lag in the neighbour mixer, a loss that
compared the error of a variable with the lagged errors of its neighbours, and the choice of the neighbours by the peak
of the cross-correlation over the lags 0 to 48. The ablation took the first three away one by one, on all 52 settings
([its results](HISTORY.md#ablation)). The changes of the MSE against `v4`, the mean ± its standard error over the 13
datasets (positive: worse without the part):

| Taken away from `v4` | Label | Validation | Test |
| --- | --- | ---: | ---: |
| the lag embeddings of the mixer | `abl_g` | -0.09% ± 0.08 | -0.16% ± 0.12 |
| the lags of the lag-aligned loss (the same pairs at lag 0) | `abl_q` | +0.08% ± 0.09 | -0.07% ± 0.13 |
| the lags of the transfer (every leader at lag 0) | `abl_h` | -0.69% ± 0.46 | -1.49% ± 0.60 |
| the transfer | `abl_f` | -0.81% ± 0.36 | -1.39% ± 0.59 |
| every lag, and the lag-aligned loss with them | `abl_p` | +0.29% ± 0.55 | -0.32% ± 0.56 |
| *for comparison:* the lag-aligned loss | `abl_m` | +1.27% ± 0.52 | +1.82% ± 0.52 |
| *for comparison:* the neighbours | `abl_o` | +4.30% ± 1.18 | +4.26% ± 1.78 |

- **The lags bring no gain.** No use of them lowers the error measurably, and the transfer raises it by about 1%. By lead
  time too: a lag of `d` steps shows what a leader has already done for the first `d` steps of a forecast, so the lags
  should help there if anywhere. But at no lead time does the validation MSE rise by more than 0.3% when the lags of the
  transfer or of the loss are set to zero, and the gain from the neighbours grows with the lead time (from 3.6% at the
  first step to 8.6% at the steps 25 to 48, on the datasets with 21 or more variables) instead of fading where the lags
  end.
- **The mixer and the comparison of the errors do help,** so they stay, at the same step: the mixer attends to the
  neighbours without their lags, the loss compares the errors of a pair at the same step, and the neighbours are the
  variables that move together inside the windows. `abl_o` takes the whole mixer away, not only its access to the
  neighbours, so its change is no measure of the neighbours alone ([What the runs decided](#what-the-runs-decided)).
- **One exception.** Three radiation variables of Weather count as led by up to 47 steps, through a weak correlation
  (0.1) with the temperature of the logger. Without the transfer their test MSE is 6% to 9% higher from step 7 on; that of
  Weather as a whole is 0.245 instead of 0.244.

What changed in the code: the transfer (`src/layers/DLTNet_layers.py`) and the two-stage training that guarded it are
gone; the mixer tells a neighbour from the variable itself instead of telling its lag; the lag-aligned loss became the
pair loss; the supervision of the base forecast went with the transfer that read it, its weight added to that of the
forecast loss (`0.5 L + 0.5 L_lag + 0.5 L(y0)` with `y0 = y` is `L + 0.5 L_pair`, so the balance is the one that `abl_f`
was trained with). The options `--dn_transfer`, `--dn_parts`, `--dn_dynamic`, `--dn_train`, `--dn_lead`,
`--dn_mixer_lags`, `--dn_aux`, `--lag_loss`, `--lag_loss_lags` and `--dlt_*` are gone or renamed ([Options](#options)).

With `--dn_neighbours diff` the new code equals the old one with every lag switched off (`--dn_transfer none
--dn_mixer_lags 0 --lag_loss_lags zero` and the neighbours by the correlation at lag 0). On 13 settings and variants,
from the same weights and batches and with the same dropout, four training steps on the CPU gave the same losses (within
2e-7), gradients and weights (within 5e-5) and validation forecasts (within 3e-5).

**The choice of the neighbours** had to change with the lags, and the ablation does not cover it. The old rule took the
peak of the cross-correlation of the first differences over the lags 0 to 48. Two rules without a lag can take its place:

- `diff`: the same correlation at lag 0 alone. But only the estimate of a lag needed the differences.
- `window`, the default: the correlation inside the look-back windows, without the cycle, normalised as the model's input:
  what the mixer reads. It changes more: on the datasets with more than 8 variables it keeps 22% to 80% of the old
  neighbours, `diff` 67% to 98%. On ETT and Exchange all rules give all the other variables.

Two checks compared them on the validation splits:

- **In closed form,** on the eight datasets with more than 8 variables: a ridge regression shared by the variables, as
  that of the closed-form forecaster, from the window of a variable, the mean window of all variables and the mean window
  of its neighbours to the next 96 steps. The table gives the change of its validation MSE by the neighbours, averaged over
  the datasets. `window` is better than `diff` on seven of the eight (not on Traffic).

  | Neighbours | All 96 steps | The first 12 steps |
  | --- | ---: | ---: |
  | `window` | -0.19% | -1.05% |
  | `diff` | +0.01% | -0.51% |
  | the old rule, with the lags | -0.03% | -0.58% |
  | `random` | +0.08% | +0.07% |

- **Trained,** from the same initial weights and batches (seed 2021), the first steps only, on a CPU. On PEMS08 at 12
  steps `window` was better than `diff` at all 15 checks of the first 700 training steps, by 0.8% on average, and nearly
  as good as the old rule (0.9%). On Solar at 96 steps it was worse than `diff` at five of the six checks of the first 900
  steps, by 0.2% on average.

These differences are small, and the GPU runs decided: trained to the end, `diff` is 0.32% ± 0.20 worse than `window` on
validation and level with it on test, so `window` stays. Random neighbours are not much worse either
([What the runs decided](#what-the-runs-decided)).

**A choice by what a neighbour adds,** instead of by how closely it moves with the variable, is no sure improvement, so it
is not in the code. In closed form (a ridge regression per variable, from the windows of the variable and of its
neighbours to the errors of the closed-form forecaster) the eight variables that lower the error most on the training
split, chosen one after another, looked better than those of `window` on that split in all of seven settings, by 1.6 to
12.7 points. On the validation split they were better in three (Solar 96, PEMS03 96, PEMS04 12: by 0.4 to 2.0 points) and
worse in four (Weather 96, ECL 96, PEMS08 12 and 96: by 0.6 to 4.8 points): with so many variables to choose from, the
choice fits the noise.

**Copies.** The PEMS files hold sensors with exactly the same series, and a copy of the variable itself or of a closer
neighbour tells nothing new. With every pair counted whose differences have a correlation above 0.9999, 47% of the
neighbours are copies on PEMS08, 20% on PEMS07, 6% on PEMS03 and PEMS04 and 1% on Traffic
(`python scripts/neighbour_check.py`). Leaving them out was no better in the closed-form check (+0.12 points on PEMS08,
within 0.01 points on the others), so the rule stays the simple one.

**Sensors that repeat one week.** Many of these copies were filled in, not measured: 156 of the 883 sensors of PEMS07, 26
of the 170 of PEMS08, 22 of the 307 of PEMS04 and 4 of the 358 of PEMS03 have the same values in every week of their
file. Over a part of the file there are more: at every step of the test split, 177, 34, 27 and 21 sensors have the value
of one week before (`scripts/measured_sensors.py` counts these), and in the training split, 166, 29, 22 and 17 keep less
than 2% of their standard deviation without the weekly cycle (`scripts/neighbour_check.py` counts these). They say nothing
about the traffic of the moment, but they matter in three ways:

- **For the comparison with other models.** The shrunk weekly cycle forecasts those that repeat over the whole file
  without any error, and a model without a weekly cycle does not. The leads of CloCo do not come from there, though. GTR
  has the lowest published MSE on PEMS03, PEMS04 and PEMS07; trained with its official code (seed 2024), it comes within
  3.0% of its published MSE on all four sets. The table splits the test errors by sensor (`results/v6/measured.tsv`, the
  mean over the horizons, CloCo and the control with three seeds). A negative change means that the first model is better:

  | | Filled in over the test split | CloCo against GTR, MSE / MAE, all sensors | the measured ones | `self_only` against CloCo, MSE, all sensors | the measured ones | MSE on the filled-in ones: CloCo, `self_only`, GTR |
  | --- | ---: | ---: | ---: | ---: | ---: | ---: |
  | PEMS03 | 21 of 358 | +10.9% / +4.0% | +11.2% / +5.5% | +6.0% | +6.0% | 0.009, 0.009, 0.011 |
  | PEMS04 | 27 of 307 | -2.6% / -3.1% | -2.0% / -0.8% | +3.7% | +3.7% | 0.002, 0.002, 0.008 |
  | PEMS07 | 177 of 883 | -8.6% / -7.6% | -7.9% / -3.3% | +3.6% | +3.0% | 0.008, 0.010, 0.011 |
  | PEMS08 | 34 of 170 | -24.7% / -18.2% | -23.9% / -14.3% | +3.8% | +2.3% | 0.027, 0.037, 0.044 |

  Every seed gives the same signs for the MSE. The gain grows with the horizon: on the measured sensors of PEMS04 and
  PEMS07, CloCo is 4.6% and 1.3% worse than GTR at 12 steps, and 7.8% and 15.3% better at 96. On PEMS08 the closest
  published model is OLinear (0.113 against 0.110), whose errors on these sensors are not known.
- **For what the other series contribute.** On the sensors that repeat over the whole file, CloCo and the control are both
  without error. But some sensors were filled in from some day on, the whole test split included, and there the other
  series help more than elsewhere: filled-in sensors bring 8% to 25% of the gain over the control on PEMS07 and 17% to
  59% on PEMS08, by horizon, and next to nothing on PEMS03 and PEMS04. So on the four sets together, the control is 4.3%
  ± 0.6 worse than CloCo on all sensors and 3.8% ± 0.8 on the measured ones.
- **For the neighbours.** The shrunk cycle leaves a small remainder of them that is free of noise, and normalised it
  correlates with many windows: they are 61% of the neighbours of the other sensors on PEMS08, 3% on PEMS07, 2% on PEMS04
  and 1% on PEMS03. In a closed-form check like the one above, scored on the measured sensors, leaving them out lowers the
  validation MSE of PEMS08 by 0.3 points and changes the other three by less than 0.1 points. No model was trained
  without them. The result on random neighbours does not come from them: without PEMS08, random neighbours are 0.5% ± 0.3
  worse on validation and 0.2% ± 0.4 better on test, against 0.5% ± 0.3 worse and 0.0% ± 0.4 on all eight datasets; on
  PEMS08 itself they are 1.6% worse on test, the most of the eight.

## The experiments of the paper

`scripts/experiments.py` runs the experiments of the paper as lists of jobs on a pool of GPUs, and
`scripts/experiment_tables.py` turns their result files into Markdown tables. The designs follow the experiment workflows
of the paperlib framework (`main.zip` of unforgettablerep/paperlib): an ablation that changes one part at a time against
the full model, one hyperparameter at a time at horizon 96, perturbations of the standardised test inputs of trained
models (zero-shot), and its efficiency protocol, whose records of eleven baselines stand beside CloCo's.

### What the runs decided

The uploads of 24 to 27 December 2026 (RTX 4090) hold the configuration, its 15 trained variants and all the other
experiments with seed 2021 (850 training runs, 53 hours on the GPU), and the configuration and three variants with the
seeds 2022 and 2023 (376 runs, 15 hours). `self_only`, `random_no_core` and the runs of the two seeds have commit
e2667de, all others b428614. The two train the configuration alike: the code differs in names and in the option `self`,
and one epoch on the CPU gave the same errors to eight digits (Exchange 96, PEMS08 12). The mean change of the
validation MSE against `v6` decides, by rules that were written here before the runs. Mean ± its standard error over the
datasets, positive: worse than the configuration, seed 2021 (`python scripts/experiment_tables.py ablation`):

| Variant | Validation, all | Validation, C ≤ 8 | Validation, C ≥ 21 | Test, all | Test, C ≥ 21 |
| --- | ---: | ---: | ---: | ---: | ---: |
| `no_neighbours` | +5.44% ± 1.23 | +1.35% ± 0.77 | +8.00% ± 1.24 | +6.15% ± 1.40 | +9.25% ± 1.31 |
| `no_mixer` | +5.46% ± 1.18 | +1.52% ± 0.98 | +7.92% ± 1.12 | +6.13% ± 1.53 | +9.82% ± 1.18 |
| `no_pair_loss` | +0.81% ± 0.27 | +0.06% ± 0.41 | +1.27% ± 0.26 | +0.92% ± 0.32 | +1.00% ± 0.42 |
| `self_only` | +2.25% ± 0.58 | +0.89% ± 0.86 | +3.10% ± 0.64 | +1.92% ± 0.60 | +2.89% ± 0.80 |
| `core_only` | +0.65% ± 0.24 | +0.13% ± 0.18 | +0.98% ± 0.34 | +0.36% ± 0.31 | +0.33% ± 0.41 |
| `no_core` | +0.39% ± 0.21 | +0.04% ± 0.05 | +0.61% ± 0.32 | +0.46% ± 0.31 | +0.61% ± 0.49 |
| `random_neighbours` | | | +0.81% ± 0.40 | | -0.01% ± 0.55 |
| `random_no_core` | | | +0.95% ± 0.40 | | -0.23% ± 0.85 |
| `diff_neighbours` | | | +0.32% ± 0.20 | | +0.03% ± 0.28 |
| `global` | +0.42% ± 0.19 | +0.42% ± 0.37 | +0.42% ± 0.23 | +0.43% ± 0.29 | +0.47% ± 0.37 |
| `no_closed_form` | +8.48% ± 2.96 | -0.38% ± 1.55 | +14.02% ± 3.49 | +9.76% ± 3.04 | +13.50% ± 4.42 |
| `trained_closed_form` | +1.00% ± 0.31 | +0.28% ± 0.22 | +1.46% ± 0.43 | +1.51% ± 0.43 | +1.93% ± 0.62 |
| `daily_cycle` | +4.69% ± 1.74 | -0.33% ± 0.49 | +7.83% ± 2.17 | +2.73% ± 1.75 | +5.20% ± 2.49 |
| `no_cycle` | +30.62% ± 11.35 | +2.44% ± 1.01 | +48.24% ± 15.59 | +24.64% ± 9.61 | +38.82% ± 13.51 |
| `mse_loss` | +0.99% ± 0.27 | +0.30% ± 0.20 | +1.42% ± 0.36 | +1.13% ± 0.27 | +1.24% ± 0.37 |
| `no_shrink` (`kappa` 0) | -0.16% ± 0.15 | -0.39% ± 0.39 | -0.02% ± 0.05 | +0.38% ± 0.18 | +0.31% ± 0.24 |

The variants with three seeds, every run against `v6` with the same seed, and the mean over the seeds (`python
scripts/experiment_tables.py seeds`):

| Variant | Datasets | Split | Seed 2021 | Seed 2022 | Seed 2023 | Mean |
| --- | --- | --- | ---: | ---: | ---: | ---: |
| `no_neighbours` | C ≥ 21 | validation | +8.00% | +7.86% | +7.65% | +7.84% ± 1.16 |
| | | test | +9.25% | +9.05% | +9.36% | +9.22% ± 1.28 |
| | C ≤ 8 | validation | +1.35% | +1.12% | +1.35% | +1.27% ± 0.76 |
| | | test | +1.18% | +0.01% | +0.18% | +0.46% ± 0.74 |
| `self_only` | C ≥ 21 | validation | +3.10% | +3.07% | +2.82% | +3.00% ± 0.60 |
| | | test | +2.89% | +2.72% | +2.94% | +2.85% ± 0.72 |
| | C ≤ 8 | validation | +0.89% | +0.52% | +0.81% | +0.74% ± 0.66 |
| | | test | +0.38% | -0.69% | -0.40% | -0.24% ± 0.27 |
| `random_neighbours` | C ≥ 21 | validation | +0.81% | +0.51% | +0.27% | +0.53% ± 0.28 |
| | | test | -0.01% | +0.21% | -0.17% | +0.01% ± 0.38 |

What follows gives the means over three seeds for these three variants and for the closed-form forecaster alone, and
seed 2021 for the others.

- **The configuration stays.** No trained variant is better on validation, and `v6` is level with the nearest old
  version (`abl_f`: -0.19% ± 0.30).
- **The seeds agree.** The three changes on the datasets with C ≥ 21 differ by at most 0.6 points from seed to seed, on
  ETT and Exchange by up to 1.2 points, so a change of that size in the table of seed 2021 is no finding. The standard
  deviation of a test MSE over the seeds is 0.95% on average per setting, and at most 0.5% for the mean over the
  horizons of a dataset, except on Exchange (1.0%) and Solar (1.1%).
- **Closed form and corrections need each other.** The closed-form forecaster alone has a 10.0% higher test MSE than the
  model, and the model without it, its cycle and linear map learned from scratch, a 9.8% higher one (PEMS: 21% to 30%).
- **Other variables help where there are many.** `self_only` is the same mixer in which every variable reads itself
  only. The rule for it: the access to the other variables helps if `self_only` is worse than `v6` by more than two
  standard errors on the datasets with C ≥ 21. It is worse by 5.0 of them on validation and in 31 of the 32 settings. By
  dataset the test MSE rises by 1.4% (Solar) to 6.0% (PEMS03), but falls by 1.0% on Weather; on PEMS it is 4.3% ± 0.6,
  on ETT and Exchange -0.2% ± 0.3.
- **Two thirds of what the mixer brings is its network.** `no_neighbours` loses 9.2%, `self_only` 2.9%. The difference
  is the network of the mixer: 0.87 of the 0.92 million trained weights at 96 steps, with two blocks and the periodic
  query, which the MLP does not have. The paper gives 2.9%, not 9.2%, as the worth of the other variables. By MAE it is
  less: 1.2% ± 0.8 of 6.4% ± 0.9.
- **The choice of the neighbours hardly matters.** Random ones cost 0.5% ± 0.3 on validation and nothing on test (0.0% ±
  0.4); only on PEMS does the selection pay, by 1.1% ± 0.2 and 0.8% ± 0.4. The core token alone costs 1.0% ± 0.3 and
  0.3% ± 0.4. The core token does not hide the choice: without it, random neighbours (`random_no_core`)
  are level with the selected ones (`no_core`) as well, by +0.3% ± 0.4 on validation and -0.8% ± 0.7 on test. By the
  rule set before, the paper claims the mixing of the variables, but not the choice of the neighbours. An attention over
  all variables on top adds nothing.
- **The shrinkage by lead time has no support on this version.** `kappa` 15 raises the validation MSE by 0.16% ± 0.16
  against 0, all of it from Exchange (+1.97%; without it +0.01%), and lowers the test MSE by 0.37% ± 0.18, most on ECL
  (-6.1%) and ETTh1 (-4.7%) at 720 steps. By the rule it would not enter today. The difference is about one standard
  error, so the configuration stays as it was fixed before the runs, and the paper says so.
- **One cycle for every dataset has a price.** The daily cycle costs 10.5% ± 1.8 on validation on ECL, Traffic and PEMS.
  On the other seven datasets it is level on validation (-0.3% ± 0.3) and 1.3% ± 0.3 better on test.
- **Holidays.** On PEMS03 the daily cycle is 18.3% worse on validation and 2.3% better on test: the test split holds
  Thanksgiving. The closed-form forecaster alone has a 119% higher error with the week than with the day on 22 November
  2018, and 2% to 49% lower ones on 14 of the 18 days
  (`python scripts/cycle_check.py --dataset PEMS03 --pred_len 12 --by_day 2018-09-01`).

The experiments without a variant (`python scripts/experiment_tables.py <name>`):

| Experiment | Outcome |
| --- | --- |
| `leads` | C ≥ 21: the test MSE of `no_neighbours` is 3.5% higher at the first step and 14.8% at the steps 25 to 48, that of `self_only` 1.6% at the first step, 3.1% to 4.6% up to step 96 and at most 2.0% beyond. On PEMS the gain from the other variables grows from 2% to 6%; on Solar it is 21% to 23% at the steps 4 to 12 (9% to 11% on validation) and below 4% after step 24. |
| `attention` | On the datasets with C ≥ 21, 47% on the eight neighbours, 41% on the core token, 12% on the variable itself; the closest neighbour gets as much as the last one. |
| `sensitivity` | At a look-back of 96 no value lowers the validation MSE by more than 0.43% (learning rate 0.001). A look-back of 336 lowers it by 3.7%. |
| `robustness` | The lead over `self_only`, 1.8% on clean windows, holds under noise. It is 0.2% with half of the values missing, and gone with a tenth of the variables failed or clocks up to 4 steps late. |
| `efficiency` | PEMS07, 883 variables, batch 32: 39 ms and 2.3 GB per training step; 56 ms with the attention over all variables, 8 ms without the neighbours; with all variables as neighbours 24 GB do not suffice for 400. In the protocol of the framework, a test batch of 16 takes 2.8 to 2.9 ms on ETTm1, Weather and ECL, against 1.5 to 2.7 for iTransformer and S-Mamba, 1.5 to 25.5 for PatchTST and 3.9 to 14.2 for TimeMixer. All of it was measured on GPUs. |

### What can still run

The paper is complete without these runs. The three experiments that this list had before are done and in the paper: the
errors on the measured sensors of PEMS (`measured.tsv`), the curves of Figure 3 (`curves.tsv`) and the MAE without the
lead-time shrinkage (`kappa_mae.tsv`). Three more would improve it a little. They need the machine with the RTX 4090.
The model has not changed since the runs, only `scripts/` has; this line fetches that folder and leaves the rest of the
clone as it is:

```bash
git fetch origin main && git checkout FETCH_HEAD -- scripts
```

**1. The four baselines of the paper's cost table on the same card as CloCo.** Every time and memory in that table was
measured on a GPU, but CloCo ran on an RTX 4090 and the baselines on an RTX 4090 D, which is slightly slower. From the
root of the paperlib framework (the project in `main.zip`), in its environment, with nothing else running on the GPU:

```bash
for e in Exp4_ETTm1 Exp3_Weather Exp2_ECL; do
  sed '/^# DLinear/,$d' scripts/efficiency/legacy/$e.sh > scripts/efficiency/legacy/four_$e.sh
  bash scripts/efficiency/legacy/four_$e.sh
done
```

The loop cuts the framework's scripts after their first four models, TimeMixer, PatchTST, iTransformer and S-Mamba. The 12
runs took about an hour on the RTX 4090 D, by the times in the old records. Each one appends a record to
`output/efficiency/results_by_dataset/{ETTm1,Weather,ECL}.jsonl`: upload these three files. We tried the loop here with
`PYTHON_BIN=echo`, which prints the 12 commands, but have not trained with it.

**2. The closed-form forecaster alone on the GPU.** It has no training and no random numbers, and the paper's errors of it
come from `scripts/cycle_check.py` without a GPU. The same errors from the checkpoints on the GPU, where infinite
shrinkage leaves nothing of the corrections:

```bash
python scripts/shrink_check.py --file results/v6/main.tsv --des v6 --kappa inf --out results/v6/closed_form.tsv --device cuda
```

**3. OLinear on the measured sensors of PEMS08,** the one published model that is close to CloCo there. Its official code
needs a pandas before 3.0 and the matrix files of its data download (its README has the links), all of them and
`PEMS08.npz` in `dataset/PEMS/`. The commands have not been tried here:

```bash
cd .. && git clone https://github.com/jackyue1994/OLinear && cd OLinear        # then fill dataset/PEMS/
sed 's#-u run.py#-u ../Mamba-DLT/scripts/record_run.py --name OLinear --out ../Mamba-DLT/checkpoints/official run.py#' scripts/OLinear/PEMS08_orthoLinear.sh | bash
cd ../Mamba-DLT
python scripts/measured_sensors.py --device cuda --dataset PEMS08 --others checkpoints/official --out results/v6/measured_PEMS08.tsv
```

GTR was recorded in the same way, for all four PEMS sets:

```bash
cd .. && git clone https://github.com/macovaseas/GTR && cd GTR
mkdir -p dataset && cp ../Mamba-DLT/data/PEMS/PEMS0*.npz dataset/
for d in 04 07 08 03; do
  sed 's#-u run.py#-u ../Mamba-DLT/scripts/record_run.py --name GTR --out ../Mamba-DLT/checkpoints/official --forecasts 24 run.py#' scripts/GTR/pems$d.sh | bash
done
cd ../Mamba-DLT
python scripts/measured_sensors.py --device cuda --others checkpoints/official --out results/v6/measured.tsv
python scripts/forecast_curves.py --device cuda --dataset PEMS04 --pred_len 24 --other GTR=checkpoints/official/GTR_PEMS04_24_s2024.npy --out results/v6/curves.tsv
```

**Useful, not necessary:**

- **More seeds for the other variants** of the paper's Table 3, which have one: 52 runs, about 2.7 hours on an RTX 4090,
  per variant and seed, for example `python scripts/experiments.py seeds --labels no_closed_form --gpus 0`.
- **A look-back of 336 steps on every dataset,** where the sensitivity shows 3.7% on validation at 96 steps.
- **A weekly cycle shrunk by frequency.** The PEMS files have 5 to 8 training weeks only, so the noise of the weekly means
  is in every forecast: it makes the curves of the paper's Figure 3 jagged. A check of the closed form alone on the
  validation data shrank every one of 12 bands of frequencies by its own split-half share, instead of the whole deviation
  by one. The validation MSE falls by 1.4% to 6.3% on the four PEMS sets (24 and 96 steps ahead), changes by at most 0.4%
  on eight others (96 and 336 steps, Traffic 96 only) and rises by 0.5% and 1.4% on Weather. No model was trained with
  it. It would change the method, and every run would have to be made again.
- **A dataset that no decision has seen.** The test periods used so far are development data.

**What does not have to run again:**

- **The main results, the 15 variants, the sensitivity, the efficiency, the robustness, `kappa`, the attention and the
  lead times:** complete, seed 2021.
- **The seeds 2022 and 2023** of `v6`, `no_neighbours`, `self_only` and `random_neighbours`: complete.
- **GTR on PEMS,** the errors on the measured sensors, the curves of the paper's Figure 3 and the MAE without the lead-time
  shrinkage: complete.
- **The study of the lags** (`abl_f`, `abl_g`, `abl_h`, `abl_p`, `abl_q`, `abl_r` and the error by lead time of the
  versions with them) is complete: it is the reason for the change.
- **What does not depend on a trained model:** the errors of the closed-form forecaster alone under each cycle (`python
  scripts/cycle_check.py --dataset all --horizons all --out closed_form.tsv`), and the correlations and copies of the
  neighbours (`python scripts/neighbour_check.py --out neighbours.tsv`). Both run on a CPU.
- **The published results** of the other models.

### The launcher

Every job is one process (`run.py` or a script of `scripts/`) on one GPU of `--gpus`, with `--para` jobs on a GPU at
a time; its log goes to `logs/<experiment>/`. A job whose rows are in its result file already is skipped, so a stopped
experiment resumes where it stopped (Ctrl-C or `kill` stops its running jobs too). `--datasets`, `--variants`,
`--params`, `--seeds` and `--labels` narrow an experiment, `--dry_run` prints its jobs without running them, `--data_dir`
points at the data and `--out_dir` at another folder for the results. `--para 2` trains two settings at a time on a card;
the memory allows it (a training step of PEMS07 took 2.4 GB with the lags), but the time it saves has not been measured,
and the training times in such rows are no timings. The label of this version is `v6`: there is no label `v5`, because
`results_gpu_v5.tsv` holds the ablation of `v4`.

| Experiment | Training | Result file in `results/v6/` | Label of the rows |
| --- | --- | --- | --- |
| `main` | 52 runs | `main.tsv` | `v6` |
| `ablation` | 52 runs per variant (`random_neighbours`, `diff_neighbours`, `random_no_core`: 32) | `ablation.tsv` | the name of the variant |
| `sensitivity` | one run per value and dataset; the configuration is the run of `main` | `sensitivity.tsv` | `sens_<option>_<value>` |
| `robustness` | none: the checkpoints of `v6` and `self_only` (`--labels`) | `robustness.tsv` | the label of the runs |
| `analysis` | none: the checkpoints of `v6`, by lead time also those of `no_neighbours` and `self_only` | `kappa.tsv`, `attention.tsv`, `leads.tsv` | the label of the runs |
| `efficiency` | four runs at batch 16; the rest timing only | `efficiency.tsv` | the variant |
| `seeds` | per seed 188 runs: `v6`, `no_neighbours`, `self_only` (52 each) and `random_neighbours` (32) (`--labels`) | `seeds.tsv` | the label of the runs |

```bash
python scripts/experiment_tables.py ablation          # also: sensitivity, robustness, kappa, attention, leads, seeds
python scripts/experiment_tables.py ablation --without Weather
python scripts/experiment_tables.py efficiency --baselines <paperlib>/output/efficiency/results_by_dataset
```

### Ablation

Every variant changes one part of the configuration, every other option at its default, and runs on all 52 settings;
`random_neighbours`, `diff_neighbours` and `random_no_core` leave out the 20 of ETT and Exchange, where every other
variable is a neighbour whatever the choice. The first nine take the neighbours apart, the question of the paper; the
others test the parts that the model takes from elsewhere.

| Variant | Options | What it tells |
| --- | --- | --- |
| `self_only` | `--dn_attend self` | what the access to the other variables is worth in the forecast: the same mixer, in which every variable reads itself only |
| `no_neighbours` | `--dn_backbone ci --pair_loss 0` | the mixer, its network included, and the pair loss: no path between the variables, neither in the forecast nor in the loss |
| `no_mixer` | `--dn_backbone ci` | the mixer, its network included: the pair loss stays |
| `no_pair_loss` | `--pair_loss 0` | the neighbours in the loss: the mixer stays |
| `random_neighbours` | `--dn_neighbours random` | does the choice matter: as many neighbours, drawn at random, in the mixer and the loss |
| `diff_neighbours` | `--dn_neighbours diff` | the rule of the choice: the correlation of the first differences instead of that inside the windows |
| `core_only` | `--dn_attend core` | the mixer without the neighbours: only the core token, the mean of all variables |
| `no_core` | `--dn_attend neighbours` | the mixer without the core token: only the neighbours |
| `random_no_core` | `--dn_neighbours random --dn_attend neighbours` | random neighbours where no core token hands every variable a summary of all others |
| `global` | `--dn_global 1` | do the variables beyond the neighbours add anything: also an attention over all variables |
| `no_closed_form` | `--dn_closed_form none` | the closed form: the cycle and the linear map learned from their initial values; the shrinkage is off with it |
| `trained_closed_form` | `--dn_closed_form_lr 1` | that the closed form stays fixed: trained with the rest |
| `daily_cycle` | `--cycle_week 0` | the week: a daily cycle |
| `no_cycle` | `--dn_cycle 0` | the cycle |
| `mse_loss` | `--freq_loss 0` | FreDF's loss: the MSE |
| `no_shrink` | `--dn_shrink 0` | the shrinkage by lead time; no training: `analysis` gives it as `kappa` 0 on the checkpoints of `v6` |

The mixer reads from two sources, the neighbours and the core token, and the neighbours are chosen, random or none. All
six combinations are runs of the same network: `self_only` (none, no core token), `core_only` (none), `random_no_core`,
`random_neighbours`, `no_core` and the configuration itself. The core token takes 37% to 54% of the attention on ECL,
Traffic, Solar and PEMS, so it could hide what the choice of the neighbours is worth: `no_core` against
`random_no_core` shows that it does not.

`python scripts/experiment_tables.py ablation` gives the test MSE per dataset and, against `v6`, the mean relative
change of the validation and of the test MSE over the settings both have, with its standard error over the datasets.
Validation decides; the test periods are development data.

### Hyperparameter sensitivity

One option at a time takes the values below, every other option staying at the configuration, at horizon 96 on ETTh1,
ETTm1, Weather, ECL and PEMS08 (7 to 321 variables, hourly to 5-minute data), with seed 2021 (`--seeds 2021 2022 2023`:
the mean and standard deviation over three). The first five options run by default and `--params all` adds the other
three. A value that gives the configuration on a dataset is not run again: `k` is at most `C - 1`, so on ETTh1 and
ETTm1 (`C = 7`) 8 and 16 are the configuration. The table reports the change of the test and of the validation MSE
against the configuration; the configuration stays as it is, chosen before on validation data.

| Option | Values (configuration first) | What it varies |
| --- | --- | --- |
| `--dn_k` | 8; 2, 4, 16 | the number of neighbours of a variable |
| `--pair_loss` | 0.5; 0, 0.25, 1 | the weight of the pair loss |
| `--d_model` | 256; 64, 128, 512 | the width of the base and the mixer |
| `--learning_rate` | 0.003; 0.0005, 0.001, 0.01 | the learning rate |
| `--seq_len` | 96; 48, 192, 336, 720 | the look-back |
| `--dn_blocks` | 2; 1, 3, 4 | the blocks of the mixer |
| `--freq_loss` | 0.8; 0, 0.5, 1 | the weight of the frequency term of FreDF's loss |
| `--dropout` | 0.1; 0, 0.2, 0.3 | the dropout |

`kappa` (`--dn_shrink`) needs no training: the analysis scores 0, 5, 10, 15, 20, 30 and 50 on the checkpoints of
`v6` (`python scripts/experiment_tables.py kappa`).

### Robustness

No training (`scripts/robustness_check.py`): the checkpoints of the runs of a label forecast every test window from its
clean look-back window and from the window perturbed, at four levels of each perturbation. The targets stay clean, and
the errors are measured on the standardised scale, as in training. The reference for `v6` is `self_only`, the same network
without access to another variable.

| Perturbation | Levels | What happens to the look-back window |
| --- | --- | --- |
| `noise` | sigma 0.1, 0.2, 0.3, 0.5 | Gaussian noise added to every standardised value: the robustness runs of the paperlib framework |
| `missing` | p 0.1, 0.2, 0.3, 0.5 | every value missing with probability p, filled with the last value observed before it |
| `outage` | p 0.1, 0.2, 0.3, 0.5 | every variable missing for the whole window with probability p (a failed sensor), filled with 0, its training mean |
| `delay` | s 1, 2, 4, 8 | the clock of every variable d steps behind, d drawn from 0 to s: a variable and its neighbours fall out of step |

Outages and delays test the neighbours at their weak points: a model that reads its neighbours may forecast a variable
worse when a neighbour fails or its clock drifts. Under an outage the rows also give the MSE over the variables that did
not fail against that of the clean windows on the same values (`change_kept`): 0 for a channel-independent model such as
`self_only`. The perturbations are drawn from generators seeded by the dataset, the horizon, the perturbation and its
level, not by the label, so every label is scored on the same perturbed windows.

### Efficiency

`scripts/efficiency.py` measures on one GPU, in FP32, with nothing else running on it:

- **The protocol of the paperlib framework**: batch 16, 10 epochs (patience 10), seed 2023, on ETTm1 96, Weather 96,
  ECL 336 and PEMS08 12. CloCo is trained and tested there as `run.py` does, every other option at the configuration,
  and then timed: its parameters, the time of a training step (the batch, the forward pass, the loss, the backward pass
  and the step, the mean over 100 steps after 20), the time of the forward pass of a test batch (synchronised, the
  first 5 test batches left out, as the framework does), the peak GPU memory in training and in inference, and the test
  MSE. The framework's records of Autoformer, DLinear, Flowformer, Informer, iTransformer, MMPD, PatchTST, S-Mamba,
  SimpleTM, TimeMixer and Transformer (`output/efficiency/results_by_dataset/` in `main.zip`) were timed on an RTX 4090
  D, on ETTm1, Weather and ECL; the GPU runs of this repository are on an RTX 4090, which has 128 streaming
  multiprocessors to the 4090 D's 114. On another GPU, time them again with the framework (from its root, `bash
  scripts/efficiency/legacy/Exp4_ETTm1.sh`, and `Exp3_Weather.sh`, `Exp2_ECL.sh` and `Exp1_PEMS08.sh`, which append to
  that folder), and pass the folder with `--baselines`. [What can still run](#what-can-still-run) has the command for the
  four baselines of the paper only.
- **The cost by the number of variables**: at batch 32 and horizon 96, timing only, PEMS07 and Traffic with their first
  100, 200 and 400 variables (`--n_vars`) and with all of them (883 and 862), for CloCo (`default`) and three variants:
  `global` (`--dn_global 1`: every mixer block also attends to all variables, as iTransformer does), `dense`
  (`--dn_neighbours all`: every other variable a neighbour) and `ci` (`--dn_backbone ci --pair_loss 0`: no path between
  the variables). The neighbour attention of CloCo takes `C (k + 2)` pairs, against `C^2` for the attention over all
  variables; a setting that runs out of memory gets the status `oom`.

### Analysis and seeds

`analysis` runs `scripts/shrink_check.py` (the validation and test errors of the checkpoints of `v6` at `kappa` 0, 5,
10, 15, 20, 30 and 50, without training again; the MAE only in files begun since 27 December 2026),
`scripts/attention_check.py` (the attention of the mixer on the variable itself, on the core token and on each of its
neighbours, the most correlated first) and, on `v6`, `no_neighbours` and `self_only`, `scripts/lead_check.py`: the
validation and test MSE by lead time, so that `python scripts/experiment_tables.py leads` shows at which lead times the
neighbours help. `seeds` trains the configuration and the three variants that tell what the neighbours are worth
(`no_neighbours`, `self_only`, `random_neighbours`) with the seeds 2022 and 2023: the spread of the main results over
seeds, and that of the changes against the configuration with the same seed. A seed draws other random neighbours too.

### Real forecasts

`scripts/forecast_curves.py` writes the curves of the paper's figure of real forecasts: the truth, the forecasts of the
model and of the control `self_only`, and those of other models from arrays, on test windows that a rule picks and not
the eye. It orders all pairs of a test window and a measured variable by the gain of the model, the MSE of the control
minus its own, and takes the pairs at two quantiles (`--quantiles`, default 0.99 and 0.01) and the one on which the MSE
of every model is nearest to its average. Variables that were filled in over the test split are left out. It needs the
checkpoints of both runs and prints the test errors beside those of the result rows:

```bash
python scripts/forecast_curves.py --dataset PEMS04 --pred_len 24 --out results/v6/curves.tsv
python scripts/forecast_curves.py --dataset PEMS04 --pred_len 24 --other GTR=FILE.npy --out results/v6/curves.tsv
```

`FILE.npy` holds the standardised forecasts `[windows, H, C]` of all test windows in their order: those of an official
implementation through `scripts/record_run.py --forecasts 24`, or those of the paperlib framework with `--save_preds`.

The figure of the paper shows the runs of the tables with seed 2021 and GTR, trained with its official code (seed 2024),
on PEMS04, 24 steps (2 hours) ahead (`results/v6/curves.tsv`, 28 December 2026):

| Model | Test MSE / MAE | on the measured sensors |
| --- | ---: | ---: |
| CloCo | 0.0768 / 0.1748 | 0.0840 / 0.1907 |
| `self_only` | 0.0789 / 0.1788 | 0.0863 / 0.1950 |
| GTR | 0.0750 / 0.1774 | 0.0817 / 0.1893 |

The curves of CloCo and of the control nearly coincide: 91% to 98% of the squared difference between them, by window, is
a shift of the whole forecast. Both are jagged, since the weekly cycle of a sensor is a mean over five training weeks. An
earlier version of the figure showed runs on a CPU, on PEMS08 with iTransformer.

## Normalisation

Without a window normalisation, a linear map can pull the level of a window back toward the cycle. With RevIN it carries
the level of the window forward. The closed-form forecaster shows which of the two the data prefer, before any training.
The table gives its validation MSE with RevIN and without normalisation (`--use_norm 0`, which also fits it without), at
the shortest and the longest horizon:

| Dataset | Horizon | RevIN | none | Change | Horizon | RevIN | none | Change |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| ETTh1 | 96 | 0.689 | 0.651 | -5.5% | 720 | 1.536 | 1.246 | -18.9% |
| ETTh2 | 96 | 0.206 | 0.232 | +12.6% | 720 | 0.594 | 0.674 | +13.5% |
| ETTm1 | 96 | 0.393 | 0.380 | -3.3% | 720 | 0.971 | 0.845 | -13.0% |
| ETTm2 | 96 | 0.119 | 0.125 | +5.0% | 720 | 0.281 | 0.344 | +22.4% |
| Weather | 96 | 0.436 | 0.416 | -4.6% | 720 | 0.723 | 0.619 | -14.4% |
| Exchange | 96 | 0.129 | 0.169 | +31.0% | 720 | 1.087 | 3.300 | +203.6% |
| Solar | 96 | 0.165 | 0.148 | -10.3% | 720 | 0.192 | 0.160 | -16.7% |
| ECL | 96 | 0.116 | 0.115 | -0.9% | | | | |
| PEMS03 | 12 | 0.072 | 0.070 | -2.8% | 96 | 0.197 | 0.164 | -16.8% |
| PEMS04 | | | | | 96 | 0.195 | 0.166 | -14.9% |
| PEMS08 | 12 | 0.091 | 0.092 | +1.1% | 96 | 0.342 | 0.318 | -7.0% |

Without normalisation the validation MSE is lower on most datasets: PEMS, Solar, Weather, ETTh1 and ETTm1. It is much
higher where the level drifts away from that of the training split: ETTh2, ETTm2 and Exchange, up to three times at 720
steps. Over these 20 settings, dropping the normalisation changes the validation MSE by +8.0% on average (+2.5% in the
geometric mean). The mean rests on Exchange at 720 steps: without it the change would be -2.3%. CloCo keeps RevIN on
every dataset: it gives up a few percent where the level holds and never fails where it drifts. The training split does
not tell the two groups apart: a closed-form forecaster fitted on the first part of the split and scored on its last part
(holdouts of the last 20, 30 or 50%, or forward chaining) is better without normalisation on ETTh2, ETTm2 and Exchange
too.

The baselines choose the normalisation per dataset. TQNet runs PEMS03, PEMS04 and PEMS07 without RevIN
([its scripts](https://github.com/ACAT-SCUT/TQNet)), and the S-Mamba runs of the mambadlt repository used no
normalisation on PEMS04 and PEMS07. `--use_norm 0` does the same here, but a choice per dataset is not a configuration
of the method, and the tables do not use it. The choice matters most on PEMS. On PEMS04 at 96 steps (at most six
epochs, cut off in the fourth by a restart of the machine), the third version reached a validation MSE of 0.105 with
RevIN (test MSE 0.122) and 0.091 without normalisation (test MSE 0.100; S-Mamba, without normalisation, 0.123). The
second version had reached 0.187 with RevIN (test MSE 0.189).

## Datasets

| Dataset | Variables | Steps | Interval | Split (train : val : test) | Horizons | Cycle `W` |
| --- | --- | --- | --- | --- | --- | --- |
| ETTh1, ETTh2 | 7 | 17,420 | 1 hour | 12 : 4 : 4 months | 96, 192, 336, 720 | 168 (a week; a day: 24) |
| ETTm1, ETTm2 | 7 | 69,680 | 15 minutes | 12 : 4 : 4 months | 96, 192, 336, 720 | 672 (a week; a day: 96) |
| Weather | 21 | 52,696 | 10 minutes | 7 : 1 : 2 | 96, 192, 336, 720 | 1,008 (a week; a day: 144) |
| ECL | 321 | 26,304 | 1 hour | 7 : 1 : 2 | 96, 192, 336, 720 | 168 (a week; a day: 24) |
| Traffic | 862 | 17,544 | 1 hour | 7 : 1 : 2 | 96, 192, 336, 720 | 168 (a week; a day: 24) |
| Exchange | 8 | 7,588 | 1 day | 7 : 1 : 2 | 96, 192, 336, 720 | 7 (a week; a day: 1) |
| Solar | 137 | 52,560 | 10 minutes | 7 : 1 : 2 | 96, 192, 336, 720 | 1,008 (a week; a day: 144) |
| PEMS03 | 358 | 26,208 | 5 minutes | 6 : 2 : 2 | 12, 24, 48, 96 | 2,016 (a week; a day: 288) |
| PEMS04 | 307 | 16,992 | 5 minutes | 6 : 2 : 2 | 12, 24, 48, 96 | 2,016 (a week; a day: 288) |
| PEMS07 | 883 | 28,224 | 5 minutes | 6 : 2 : 2 | 12, 24, 48, 96 | 2,016 (a week; a day: 288) |
| PEMS08 | 170 | 17,856 | 5 minutes | 6 : 2 : 2 | 12, 24, 48, 96 | 2,016 (a week; a day: 288) |

- **Splits and windows.** The protocol is that of the iTransformer and S-Mamba loaders. The validation and test windows
  take their look-back from the split before; on PEMS they lie inside each split. Every window is used: training
  drops only the last incomplete batch.
- **Scaling.** Values are standardised per variable with the statistics of the training split. MSE and MAE are reported
  on that scale. On Weather those statistics include 81 values -9999, which are then filled with the last value before
  them (`--fill_sentinel 1`; [The Weather file](#the-weather-file)).
- **PEMS.** The PEMS files give traffic flow, feature 0 of the `.npz` files.
- **Phase.** Every window carries the step of its first row since the first time stamp of the series
  (`--clock_phase 1`; the row number on Solar and PEMS, which have no time stamps). It differs from the row number on
  Weather only. Its remainder modulo `W` is the phase of the window in the cycle.
- **Time marks.** The files with time stamps (ETT, Weather, ECL, Traffic, Exchange) also give the time marks of the
  iTransformer and S-Mamba code (hour of day, day of week, day of month, day of year, in [-0.5, 0.5]). The mixer uses
  them only with `--dn_marks 1`.

## The Weather file

The Weather file of the benchmarks (`weather/weather.csv`, from the Time-Series-Library's copy on Hugging Face, as
`scripts/download_data.sh` fetches it) has three defects, all in the training split (`python scripts/data_check.py`,
which finds none in the other files):

| Defect | Rows | Effect |
| --- | --- | --- |
| 81 values -9999, a code for a missing value: 50 of OT (20 Feb to 8 Aug 2020), 30 of max. PAR (30 Apr to 27 Jul) and 1 of wv (20 Feb) | 80 training rows; none in validation or test | they enter the training statistics that standardise every split: the standard deviation of OT is 383.96 instead of 18.18, that of wv 52.10 instead of 1.67 |
| a repeated time stamp, 12 May 2020 06:00 (rows 19043 and 19044, the same values) | training | from there on, the row numbers run one step ahead of the clock |
| 9 missing time stamps, 29 May 2020 09:40 to 11:00 | training | from row 21514 on, the row numbers run 8 steps (80 minutes) behind the clock: in 42% of the training rows and in all of validation and test |

What they do:

- **The scale of the errors.** Every model on this benchmark standardises with these statistics and reports its errors
  on that scale. There an error of OT weighs 1/446 of its weight on the scale without the -9999 (the ratio of the
  variances), an error of wv 1/977: OT, the target of the univariate task, and the wind speed barely count in the
  multivariate MSE. The test split holds no -9999, so this is the same for every published result, and the rules below
  keep it.
- **The training data.** On that scale a -9999 lies 27 standard deviations below the mean of OT (192 for wv, 16 for max.
  PAR). 8.2% of the training windows hold one at 96 steps, 27.0% at 720 steps (most of them in the horizon), and the
  losses follow it: the least-squares fit of the closed-form forecaster, which weights every window by its variance, and
  the training loss of the corrections.
- **The phase.** The cycle reads the phase of a row from its row number. From 29 May on that phase is 80 minutes behind
  the clock, so the training cycle mixes two phases of the day (52% of its rows on the clock, 42% eight steps behind),
  and validation and test read it eight steps behind.

Two rules handle them. Both have been defaults since 22 December 2026, when the GPU runs had decided:

- `--fill_sentinel 1`: the values -9999 are missing values. The standardisation keeps the benchmark's statistics, -9999
  included, so that the errors stay on the scale of the published results; the -9999 are then replaced by the last value
  before them. Only training windows change: validation and test hold none.
- `--clock_phase 1`: the phase of a row comes from its time stamp.

`--fill_sentinel 0 --clock_phase 0` gives the file as it is. They are rules for every file, not switches per dataset: on
the other twelve files they change nothing, in a run on Weather or beside one. They change the training data of CloCo
and the phase that it reads, at test time too, but no value of a test window and not the scale of the errors. The
standard loaders, and as far as we know those of the published baselines, read the file as it is, so the paper states
both rules (Section 4.1).

The GPU runs that decided were those of the version with the lags: on the four settings of Weather each rule lowered the
validation MSE at every horizon, together by 2.88% on average, and the test MSE by 4.47%
([The data rules of Weather](HISTORY.md#the-data-rules-of-weather), also for why Weather does not change the results of
the other datasets). `python scripts/cycle_check.py --dataset Weather --pred_len 96 192 336 720` shows their effect on
the closed-form forecaster alone, without training.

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
| `--n_vars` | 0 | N > 0: only the first N variables of the dataset (the cost by the number of variables of `scripts/efficiency.py`) |
| `--fill_sentinel` | 1 | the values -9999 are missing, filled from the last value before them after the standardisation, whose statistics stay the benchmark's ([The Weather file](#the-weather-file); only Weather has them); 0: kept as values |
| `--clock_phase` | 1 | the phase of a row in the cycle comes from its time stamp; 0: from its row number (they differ on Weather only) |
| `--result_file` | `./results/v6/runs.tsv` | the TSV that gets one row per run |
| `--des` | | free label of the run (result row and checkpoint name) |
| `--use_norm` | 1 | per-window normalisation (RevIN without affine); 0: none, for the closed form too ([Normalisation](#normalisation)) |
| `--dn_closed_form` | `probe` | `probe`: start from the closed-form forecaster; `none`: the cycle learned from zero, the linear map from PyTorch's initialisation |
| `--dn_closed_form_lr` | 0 | learning rate of the closed-form forecaster's cycle and linear map, a multiple of `--learning_rate` (0: fixed) |
| `--dn_ncycle` | `none` | a second cycle, in the normalised window: `fit` (fitted with the closed form), `train` (a correction from zero) |
| `--warmup` | 1 | the learning rate rises linearly from 0 over the first epoch (0: off) |
| `--freq_loss` | 0.8 | weight `b` of the frequency loss (FreDF) in the forecast loss: `(1 - b) MSE + b mean \|F(e)\|`, `F` the orthonormal DFT of the error over the horizon; 0: the MSE ([Where the third version lags](HISTORY.md#where-the-third-version-lags)) |
| `--pair_loss` | 0.5 | weight of the pair loss, the mean of `\|e_i(t) - e_j(t)\|` over the neighbours `j` of every variable `i`; 0: off |
| `--weight_decay` | 0 | AdamW's decoupled weight decay of the trained parameters (0: Adam) |
| `--val_steps` | 50 | also validate every N training steps (0: after every epoch only); the patience stays in epochs |
| `--dn_cores` | 1 | core tokens of the mixer (attention-weighted means of all variables) |
| `--dn_backbone` | `mixer` | `mixer` (the MLP plus the neighbour mixer), `mamba` (the mixer with the Mamba-2 temporal path), `ci` (the MLP alone, channel-independent) |
| `--dn_k` | 8 | neighbours of every variable (at most all the others) |
| `--dn_neighbours` | `window` | `window` (the `k` variables with the largest absolute correlation inside the look-back windows, the cycle taken out), `diff` (those with the largest absolute correlation of the first differences), `random` (`k` others drawn at random, seeded by `--seed`), `all` (every other variable) |
| `--dn_corr_len` | 8000 | most recent training steps used to choose the neighbours |
| `--dn_attend` | `both` | what a variable attends to in the mixer beside itself: `both` (its neighbours and the core token), `neighbours`, `core`, `self` (nothing: the same mixer without access to another variable) |
| `--dn_cycle` | 1 | the cycle of every variable, over a week (0: off) |
| `--dn_blocks`, `--dn_heads`, `--dn_ff` | 2, 4, 0 | mixer blocks, attention heads, feed-forward width (0: `--d_model`) |
| `--dn_stats` | 0 | window mean, log standard deviation and level (where the cycle lies in the normalised window) in the mixer tokens |
| `--dn_marks` | 0 | time-mark tokens in the mixer (datasets with time stamps) |
| `--dn_patch`, `--dn_tdim`, `--dn_tblocks`, `--dn_state` | 8, 64, 1, 16 | temporal path of `mamba`: patch length, token width, bidirectional Mamba-2 blocks, state size |
| `--dn_shrink` | 15 | `kappa`: in validation and test the corrections get the weight `n / (n + kappa)` at lead `h`, `n` = training rows / `h`; 0: off (also off with `--dn_closed_form none`) |
| `--dn_global` | 0 | 1: in every mixer block every variable also attends to all variables, after its neighbours (full attention, as in iTransformer) |
| `--cycle_week` | 1 | 1: the cycle is a week of steps on every dataset, shrunk toward a day; 0: a day on every dataset (none on Exchange) |
| `--cycle_len` | 0 | 0: the cycle of `--cycle_week`; N > 0 only to rebuild runs made before (a day; 168 on ECL and Traffic, 1 on Exchange) |

## Using the model in your own code

With the repository root on the Python path:

```python
from types import SimpleNamespace

from src.model.CloCo import Model
from src.utils.losses import forecast_loss, pair_loss

configs = SimpleNamespace(
    seq_len=96, pred_len=96, enc_in=7,          # look-back, horizon, variables
    d_model=256, e_layers=1, dropout=0.1,       # width, hidden layers and dropout of the MLP (and the mixer)
    use_norm=1, dn_closed_form="probe",         # RevIN; start from the closed-form forecaster
    dn_backbone="mixer", dn_blocks=2, dn_heads=4, dn_ff=0, dn_attend="both",
    dn_k=8, dn_neighbours="window", dn_corr_len=8000, seed=2021,              # the neighbours
    dn_cycle=1, cycle_len=168, day_len=24,      # the cycle: a week of hourly data, shrunk toward a day
    dn_shrink=15)                               # the corrections by lead time, in eval mode (model.eval())
model = Model(configs)
model.prepare(train_values)                    # [steps, variables], the scaled training split: closed form and neighbours
for p in model.closed_form_parameters():       # the closed-form forecaster stays fixed (--dn_closed_form_lr 0)
    p.requires_grad_(False)
y = model(x, None, None, None, start=start)    # x [batch, seq_len, variables] -> [batch, pred_len, variables]
loss = forecast_loss(y, target, 0.8) + 0.5 * pair_loss(y, target, model.idx)
```

- **Training split.** `prepare` fits the closed-form forecaster on `train_values` and assumes that its first row is step 0
  of the series, the phase origin of `start`; a loader's `Windows` of the training split
  (`src/data_provider/data_loader.py`) can be passed instead and carries its offset.
- **Phase.** `start` [batch] is the step of the first value of every window since the start of the series, by the clock: a
  missing row counts (the loaders of `src/data_provider/data_loader.py` give it). The cycle is read at `start mod
  cycle_len`. With `dn_cycle=0` it is not needed.
- **Saved models.** The closed-form forecaster, the neighbours (`model.idx`, [variables, k]) and the number of training
  rows (for `dn_shrink`) are parameters and buffers of the model, so a saved `state_dict` carries them, and a loaded model
  needs no `prepare`. Checkpoints of the versions with the lags do not load; they need the code of commit `a568238`.
- **Unused arguments.** `forward` reads the time marks (its second argument) only with `dn_marks=1` and ignores the
  decoder input.

## Files

| File | Content |
| --- | --- |
| `run.py` | train, validate and test one setting; writes the result row |
| `scripts/download_data.sh` | fetch the datasets into `data/` |
| `scripts/train.sh`, `scripts/train_all.sh` | one dataset at its horizons; every dataset |
| `scripts/experiments.py` | the experiments of the paper (main, ablation, sensitivity, robustness, analysis, efficiency, seeds) on a pool of GPUs |
| `scripts/experiment_tables.py` | the tables of those experiments, the efficiency beside the baselines of the paperlib framework |
| `scripts/results_table.py` | the test MSE and MAE of every setting of a result file (`--readme`: into this file) |
| `scripts/compare_latest.py` | the test results against those reported for the latest models (look-back 96) |
| `scripts/compare_runs.py` | two labels, setting by setting: the validation MSE first, then the test MSE (`--without` leaves datasets out, `--as_is` takes the Weather runs from before the data rules) |
| `scripts/shrink_check.py` | the weights of `--dn_shrink` on finished runs, for several `kappa`, without training again |
| `scripts/attention_check.py` | the attention of the mixer on the variable itself, the core token and every neighbour, on finished runs |
| `scripts/lead_check.py` | the error of finished runs by lead time |
| `scripts/forecast_curves.py` | the forecasts of finished runs, and of other models from arrays, beside the truth on test windows that a rule picks |
| `scripts/record_run.py` | runs the official code of another model unchanged and writes its test errors by window and variable, and its forecasts |
| `scripts/measured_sensors.py` | the test errors on the measured and on the filled-in sensors of PEMS, of finished runs and of the models recorded by `record_run.py` |
| `scripts/robustness_check.py` | finished runs on perturbed look-back windows (noise, missing values, outages, delays) |
| `scripts/band_change.py` | the change of the MSE that a run's corrections make, over the frequency bins of the horizon |
| `scripts/efficiency.py` | parameters, the time of a training step and of inference, peak GPU memory; `--n_vars` for the scaling |
| `scripts/cycle_check.py` | the closed-form forecaster alone: its validation MSE under the day, the week and the shrunk week of a dataset, and its test errors (`--by_day`: by calendar day) |
| `scripts/neighbour_check.py` | how closely the neighbours of every dataset move together, and its weekly shares, before training |
| `scripts/data_check.py` | the defects of the data files: repeated and missing time stamps, NaN, the values -9999 and their effect |
| `src/model/CloCo.py` | the model, `Model(configs)` |
| `src/layers/closed_form.py` | the closed-form forecaster: the cycle and the linear map |
| `src/layers/neighbours.py` | the choice of the neighbours |
| `src/layers/mixer.py` | the neighbour mixer (`--dn_backbone mixer`) |
| `src/layers/mamba.py` | the Mamba-2 temporal path (`--dn_backbone mamba`) and the cycles |
| `src/data_provider/data_loader.py` | datasets, splits, scaling and windows |
| `src/exp/exp_forecast.py` | training, validation and test |
| `src/exp/finished.py` | finished runs, rebuilt from their result rows and checkpoints |
| `src/utils/losses.py` | the forecast loss (FreDF's; the MSE with `--freq_loss 0`) and the pair loss |
| `src/configs/` | the options of `run.py`: those of the model in `custom_CloCo.py`, the others in `common.py` |
| `HISTORY.md` | the versions with the lags: their results, tests and decisions |
| `results/v6/` | where the runs of this version are written; those of 24 to 28 December 2026 are in `v6.zip` and `results.zip` |
| `results_gpu.tsv`, `results_gpu_v3.tsv`, `results_gpu_v3b.tsv` | GPU runs of the first and of the third version; of the third again (`v3`) and with FreDF's loss (`fredf`) |
| `results_gpu_v4.tsv` | GPU runs of the last configuration with the lags (`v4`; on Weather its last rows are those of `clock`), the daily cycle (`day`), all variables (`global`) and Weather under the data rules (`sentinel`: the first, `clock`: both); of a setting the last row counts |
| `results_gpu_v5.tsv` | GPU runs of the other variants of its ablation (`abl_<letter>`), 52 settings each; of a setting the last row counts |
| `v6.zip` | the runs of this version (`v6/`, 27 December 2026), complete: seed 2021, and `seeds.tsv` with the seeds 2022 and 2023 |
| `results.zip` | all results as of 28 December 2026: in `results/v6/`, the files of `v6.zip` and three new ones, `measured.tsv` (the errors on the measured sensors of PEMS, with GTR), `curves.tsv` (the real forecasts) and `kappa_mae.tsv`; in `results/v6_2022_2023/`, a part of `seeds.tsv`; in `results/`, the results of the versions with the lags: the curve of `kappa`, the attention, the error by lead time, the sensitivity, the robustness and the efficiency (23 December 2026) |
| `results/results.tsv` | CPU runs of the first version |

## Notes

- **Many variables.** Above 64 variables the pair loss takes the neighbours one slot at a time, which gives the same loss
  with less memory. The mixer attends to `C (k + 2)` pairs instead of `C^2`, so its cost grows linearly with the number of
  variables.
- **CPU time.** Use a GPU for ECL, Traffic, Solar and PEMS: an epoch of PEMS08 takes about 10 minutes on one CPU thread,
  one of ETTh1 about 30 s. The checks every 50 steps (`--val_steps 50`) add a pass over the validation split each time.
  The Mamba-2 path (`--dn_backbone mamba`) costs about three times the mixer on datasets with many variables.
- **The closed-form fit** takes seconds on ETT and a few minutes on the largest datasets. It uses at most 2 million
  training windows times variables; beyond that it takes every n-th window (`MAX_ROWS` in `src/layers/closed_form.py`).
- **Reproducibility.** Runs on one CPU thread (`--threads 1`) are deterministic: rerunning a setting gives the same
  numbers.
