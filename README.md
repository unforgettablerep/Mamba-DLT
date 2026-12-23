# DLTNet

DLTNet is a multivariate long-term forecaster that predicts every variable from its own window, its neighbours and
their lags. It starts from a linear forecaster fitted in closed form on the training split: a cycle per variable and a
linear map of the window. On top of it, three learned corrections add what that forecaster misses:

- an MLP of the window;
- a neighbour mixer, in which every variable attends to its neighbours, with their lags;
- a forward lead-lag transfer, which moves every variable as its neighbours moved, at their lags.

The corrections start at zero, so training starts from the closed-form forecaster, and at long lead times they are
shrunk toward it, the more the fewer horizons the training split holds. A Mamba-2 temporal path is optional
(`--dn_backbone mamba`): the defaults leave it out, and none of the GPU runs uses it. The repository's name comes from the
project DLTNet started from, a Mamba model with the lead-lag transfer; DLTNet does not need Mamba. This repository holds
the model and its full training pipeline on the standard benchmarks: ETT, Weather, ECL, Traffic, Exchange, Solar and
PEMS.

What the parts are worth, by the ablation on all 52 settings ([Ablation](#ablation)): the closed-form forecaster, the
neighbours in the mixer and the lag-aligned loss lower the error. The lags bring no measurable gain in any of the three
places that use them, and the transfer raises the error by about 1%. The defaults keep it because they are the
configuration that the paper examines; for the lowest error, run with `--dn_transfer none`.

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

With the defaults:

1. **Normalisation.** Each input window is normalised per variable (RevIN without affine), on every dataset;
   [Normalisation](#normalisation) gives the reasons.
2. **Anchor.** Before training, `prepare` fits a linear forecaster on the training split in closed form
   (`src/layers/DLTNet_anchor.py`):
   - **Cycle.** The cycle of a variable covers a week (`W` steps, table of the datasets). It is the mean of its
     standardised training values at every phase of the day, plus the deviation of each day of the week from that
     mean, shrunk by the share of the deviation that repeats from the odd weeks of the training split to the even ones
     ([One cycle for every dataset](#one-cycle-for-every-dataset)). It is taken out of the window before the
     normalisation and added back to the forecast at the end: residual cycle forecasting, as in CycleNet, with the
     cycle computed instead of learned.
   - **Linear map.** A ridge regression from the normalised window to the normalised horizon, both without the cycle,
     shared by the variables and fitted on every training window. Each window is weighted by its variance, so that the
     fit minimises the MSE on the standardised scale; the ridge is 1e-4 times the mean diagonal of the Gram matrix.

   The cycle and the linear map stay fixed in training (`--dn_anchor_lr 0`).
3. **Corrections.** Three learned parts add to the anchor's forecast. Each starts at zero (its output layer or its
   coefficients), so the untrained model is the anchor:
   - **MLP.** An MLP of the window with one hidden layer of `--d_model` units, shared by the variables
     (channel-independent).
   - **Neighbour mixer** (channel-dependent):
     - Every variable is a token: the embedding of its window plus the embedding of its cycle at the phase of the
       window (the periodic query of TQNet: which variable, at which point of its cycle).
     - In each of 2 blocks a variable attends to itself, its `k` neighbours and a core token (the attention-weighted
       mean of all variables), then passes a feed-forward layer. The key and value of a neighbour carry an embedding of
       the bucket of its peak lag (0, 1, 2-3, 4-7, ..., up to `L`), as in the delay-aware attention of DeMa.
     - `--dn_backbone mamba` also gives every token temporal features: its window cut into patches of 8 steps, through
       a bidirectional Mamba-2 (SSD) block (`src/layers/DLTNet_mamba.py`). `--dn_backbone ci` leaves the mixer out.

     The anchor, the MLP and the mixer give the base forecast `y0`.
   - **Forward lead-lag transfer.** A source `j` at lag `tau` moves its target `i` from the last observed step `T - 1`
     to `T - 1 + h` as `j` moved over the same span shifted by `tau`:

     `f_i(h) = sum_j sum_tau K_ij(tau) [x_j(T - 1 + h - tau) - x_j(T - 1 - tau)]`,  `h = 1..H`,

     where `x_j` is the window of `j` continued by its base forecast. The change splits at `T - 1` into an observed part
     `f_obs` (the window held at its last value) and a predicted part `f_pred` (the base forecast). The kernels
     `K_ij(tau) = sum_r alpha_ijr phi_r(tau)` sit on learned lag kernels with onsets 0, 1, 2, 4, ... up to `L` (0 to 32
     for `L` = 48). The coefficients are input-dependent: `alpha_ij (1 + tanh(MLP([s_i || s_j])))`, with `s` a summary
     of each window.
4. **Neighbours.** Every variable gets `k` source variables: those with the largest `|CCF|` over lags `0..L` of the
   first differences on the training split, each with the lag of its peak. The mixer and the transfer share them.
5. **Output.** `y = y0 + g_obs(h) f_obs + g_pred(h) f_pred`, with per-step gains that start at 1. In validation and
   test the corrections (`y` minus the linear map's forecast) are multiplied by `w(h) = n / (n + 15)` at lead `h`, with
   `n = N / h` for the `N` rows of the training split (`--dn_shrink 15`; [Long forecasts and all
   variables](#long-forecasts-and-all-variables)). The window's mean and standard deviation are then put back, and the
   cycle is added.

`--dn_anchor none` gives the second version of DLTNet. Its cycle is learned from zero in the normalised window (as in
CycleNet), and its linear map and corrections are trained from PyTorch's initialisation; add `--warmup 0 --val_steps 0`
for its training. `--dn_anchor none --dn_backbone ci --dn_cycle 0 --warmup 0 --val_steps 0` is the first version. [Why
the model changed](#why-the-model-changed) gives the reasons and the tests behind the defaults.

## Training

The loss is `(1 - a) L + a L_lag + dn_aux L(y0)`:

- `L` is the loss of FreDF ([Wang et al., ICLR 2025](https://arxiv.org/abs/2402.02399)), `(1 - b) MSE + b mean |F(e)|`,
  where `e` is the forecast minus the target and `F` the orthonormal DFT over the horizon, with `b = 0.8`
  (`--freq_loss`; 0 gives the MSE of the third version). It weighs the level of a long forecast less than the MSE does;
  [Where the third version lags](#where-the-third-version-lags) has the tests that made it the default.
- `L_lag` is the lag-aligned residual loss: the mean of `|e_i(t) - e_j(t - tau_ij)|`. It is taken over the selected
  pairs and the horizon steps `t >= tau_ij`, with `a = 0.5` (`--lag_loss`).
- The last term keeps the base forecast a forecast of its own (`--dn_aux 0.5`).

Adam runs at 3e-3 for at most 20 epochs. The rate rises linearly from 0 over the first epoch (`--warmup 1`), stays at
3e-3 for two epochs, and is then halved after every epoch. The MSE over every validation window is checked every 50
training steps and after every epoch (`--val_steps 50`). The best checkpoint is tested, and training stops after 3
epochs without a better one. Every run first prints the anchor's validation MSE as epoch 0. The anchor is not a
checkpoint: the tested model always holds its trained corrections, the neighbours and their lags with them (with the
weights of `--dn_shrink`, at least 0.33 at every lead on these benchmarks). The configuration is the same on every
dataset:

| Setting | Value | Setting | Value |
| --- | --- | --- | --- |
| look-back `--seq_len` | 96 | base MLP `--d_model`, `--e_layers`, `--dropout` | 256, 1, 0.1 |
| batch `--batch_size` | 32 | neighbours `--dlt_k`, largest lag `--dlt_L` | 8 (at most all others), 48 |
| learning rate | 3e-3: warm-up over the first epoch, halved from the fourth | `--lag_loss`, `--dn_aux` | 0.5, 0.5 |
| epochs, patience | 20, 3 | validation `--val_steps` | every 50 steps and every epoch |
| normalisation `--use_norm` | 1 (RevIN) | anchor `--dn_anchor`, `--dn_anchor_lr` | `probe`, 0 (fixed) |
| base `--dn_backbone` | `mixer` | mixer `--dn_blocks`, `--dn_heads`, token width | 2, 4, `--d_model` |
| cycle `--dn_cycle` | 1 (a week, shrunk toward a day) | window statistics, time marks in the mixer | off |
| seed | 2021 | forecast loss `--freq_loss` | 0.8 (FreDF) |
| shrinkage by lead time `--dn_shrink` | 15 (validation and test) | all-variable attention in the mixer `--dn_global` | 0 (off) |

**One configuration.** Every option has the same value on every dataset; no dataset gets a setting of its own. What
still differs between datasets follows from the data or from the benchmark, by one rule for all:

- **The cycle** is one week on every dataset, shrunk toward one day by one rule: 168 steps of hourly data, 672 of
  15-minute, 1,008 of 10-minute, 2,016 of 5-minute and 7 of daily data. How much of the week a variable keeps is
  estimated from its training split, as its cycle is. Until now the model took a day, and a week on ECL and Traffic
  only (as CycleNet and TQNet do): [One cycle for every dataset](#one-cycle-for-every-dataset).
- **The neighbours** are the `k = 8` sources with the largest `|CCF|` on the training split, at most all the other
  variables (`k = C - 1` on ETT and Exchange). The weights of `--dn_shrink` follow the rows of the training split.
- **The benchmark** fixes the splits and the horizons (12 to 96 steps on PEMS, 96 to 720 elsewhere), as in the
  iTransformer and S-Mamba loaders, so that the results compare with the published ones.
- **The data rules** (`--fill_sentinel 1 --clock_phase 1`) treat a missing value and a missing time stamp the same way in
  every file; only Weather has any ([The Weather file](#the-weather-file)).

The warm-up and the checks inside an epoch keep the corrections from overshooting on the small datasets. There the
anchor is already a strong forecaster, and one epoch at the full rate took the corrections past their best: on ETTh2 at
96 steps the validation MSE rose from 0.206 (the anchor) to 0.220 after the first epoch. With the warm-up, the check
after 50 steps finds 0.202. On PEMS08 the validation MSE keeps falling for several epochs, and the checks change little
there. [Why the model changed](#why-the-model-changed) has the numbers.

`--dn_train twostage` is an optional validation guard:

1. Train the base alone, with the transfer closed.
2. Train the transfer alone on the frozen base, starting from zero coefficients.
3. Keep the transfer only if it lowers the validation loss; otherwise the model is the base.

The result row then also has the test metrics of the base (`stage1_mse`, `stage1_mae`) and whether the transfer was
kept. Every row has the validation MSE of the tested checkpoint (`val_mse`) and of the anchor (`anchor_val_mse`), so
that variants can be compared on the validation split. A result file begun by an earlier version keeps its columns, and
its new rows do not get these two.

### On a GPU

`--device auto` (the default) trains on CUDA when PyTorch sees a GPU, and `--device cuda` stops if it does not. GPU runs
are not bit-identical to CPU runs, so give them a result file of their own. Start a new file for this version: its rows
have the validation MSE (`val_mse`, `anchor_val_mse`), and a file begun by an earlier version keeps its columns.

```bash
export ARGS="--device cuda --result_file results/results_gpu_v4.tsv"   # read by scripts/train.sh
bash scripts/train.sh PEMS04                               # one dataset at its horizons
CUDA_VISIBLE_DEVICES=1 bash scripts/train.sh Traffic       # on another card
bash scripts/train_all.sh                                  # every dataset
python scripts/results_table.py --file results/results_gpu_v4.tsv
```

Variants go into the same file under their own label (`--des`), and the table takes the label:

```bash
R="--device cuda --result_file results/results_gpu_v4.tsv"
ARGS="$R --des v2 --dn_anchor none --warmup 0 --val_steps 0" bash scripts/train_all.sh    # the second version (weekly cycle)
ARGS="$R --des nonorm --use_norm 0" bash scripts/train.sh PEMS04     # the baselines' choice on PEMS03/04/07, not the method
ARGS="$R --des mamba --dn_backbone mamba" bash scripts/train_all.sh  # the Mamba-2 temporal path
python scripts/results_table.py --file results/results_gpu_v4.tsv --des v2
python scripts/compare_runs.py --file results/results_gpu_v4.tsv --base "" --new v2    # against the defaults (no label)
```

`results_gpu.tsv`, `results_gpu_v3.tsv` and `results_gpu_v3b.tsv` at the repository root hold the GPU runs of the
first version, of the third, and of the third again (`--des v3`) next to the defaults before the current ones
(`--des fredf`); `results_gpu_v4.tsv` those of the current defaults (`--des v4`), of the daily cycle (`--des day`) and
of the attention over all variables (`--des global`). Of a setting with several rows the last one counts: on Weather the
last rows of `v4` are the runs with the two data rules, defaults since 22 December 2026, and every other Weather row in
these files is a run on the file as it is ([The Weather file](#the-weather-file)).

## Normalisation

Without a window normalisation, a linear map can pull the level of a window back toward the cycle. With RevIN it carries
the level of the window forward. The anchor shows in closed form which of the two the data prefer. The table gives the
validation MSE of the anchor with RevIN and without normalisation (`--use_norm 0`, which also fits the anchor without
it), at the shortest and the longest horizon:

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
geometric mean). The mean rests on Exchange at 720 steps: without it the change would be -2.3%. DLTNet keeps RevIN on
every dataset: it gives up a few percent where the level holds and never fails where it drifts. The training split does
not tell the two groups apart: an anchor fitted on the first part of the split and scored on its last part (holdouts
of the last 20, 30 or 50%, or forward chaining) is better without normalisation on ETTh2, ETTm2 and Exchange too.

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
  losses follow it: the anchor's least-squares fit, which weights every window by its variance, and the training loss of
  the corrections.
- **The phase.** The cycle reads the phase of a row from its row number. From 29 May on that phase is 80 minutes behind
  the clock, so the training cycle mixes two phases of the day (52% of its rows on the clock, 42% eight steps behind),
  and validation and test read it eight steps behind.

Two rules handle them. Both have been defaults since 22 December 2026, when the GPU runs below had decided:

- `--fill_sentinel 1`: the values -9999 are missing values. The standardisation keeps the benchmark's statistics, -9999
  included, so that the errors stay on the scale of the published results; the -9999 are then replaced by the last value
  before them. Only training windows change: validation and test hold none.
- `--clock_phase 1`: the phase of a row comes from its time stamp.

`--fill_sentinel 0 --clock_phase 0` gives the file as it is. All results on Weather in this README are from such runs, but
those marked with the rules in this section and the table of [Against the latest models](#against-the-latest-models).

They are rules for every file, not switches per dataset: on the other twelve files they change nothing (ETTh1 at 96
steps, one epoch on the CPU: test MSE 0.37467408 with them and without). They change the training data of DLTNet and the
phase that it reads, at test time too, but no value of a test window and not the scale of the errors. The standard
loaders, and as far as we know those of the published baselines, read the file as it is, so the paper states the rules
and what they change (its Appendix A).

The anchor alone, by its validation MSE (no training; `python scripts/cycle_check.py --dataset Weather --pred_len 96 192
336 720`, before it with `--clock_phase 0`, and as is with `--fill_sentinel 0` too):

| Horizon | As is | `--fill_sentinel 1` | Change | Both rules | Change | Change of `--clock_phase 1` |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 96 | 0.4374 | 0.4288 | -1.96% | 0.4251 | -2.80% | -0.86% |
| 192 | 0.5135 | 0.5062 | -1.42% | 0.5028 | -2.09% | -0.68% |
| 336 | 0.6031 | 0.5931 | -1.66% | 0.5899 | -2.19% | -0.54% |
| 720 | 0.7300 | 0.7184 | -1.58% | 0.7154 | -1.99% | -0.41% |

One epoch of training at 96 steps on the CPU (seed 2021, two threads, no checks inside the epoch: `--train_epochs 1
--val_steps 0`), the defaults otherwise:

| Run | Validation MSE of the anchor | Validation MSE after the epoch | Test MSE after the epoch |
| --- | ---: | ---: | ---: |
| As is | 0.4374 | 0.4210 | 0.1895 |
| Both rules | 0.4251 | 0.3907 | 0.1627 |

Trained to the end on the CPU, the defaults otherwise (checks every 50 steps, early stopping; 7 epochs each):

| Run | Validation MSE of the anchor | Best validation MSE | Change | Test MSE | Change |
| --- | ---: | ---: | ---: | ---: | ---: |
| As is | 0.4374 | 0.3891 | | 0.1637 | |
| Both rules | 0.4251 | 0.3758 | -3.43% | 0.1527 | -6.71% |

The full GPU run as is ended at a validation MSE of 0.3905 at 96 steps (test 0.1635), next to the CPU run.

The decision used the four settings of Weather on a GPU: as the file is (`v4` then), with the first rule (`sentinel`) and
with both (`clock`). With today's defaults these are:

```bash
R="--device cuda --result_file results/weather_rules.tsv"
ARGS="$R --des as_is --fill_sentinel 0 --clock_phase 0" bash scripts/train.sh Weather
ARGS="$R --des sentinel --clock_phase 0" bash scripts/train.sh Weather
ARGS="$R --des clock" bash scripts/train.sh Weather
python scripts/compare_runs.py --file results/weather_rules.tsv --base as_is --new sentinel
python scripts/compare_runs.py --file results/weather_rules.tsv --base sentinel --new clock
```

A rule was to be kept if it lowered the mean of the relative changes of the validation MSE over the four settings (on the
other 48 it changes nothing). The runs (`results.zip`: `unzip results.zip` in a fresh clone puts the files into
`results/`; seed 2021), every change against the column before it, as the rule compares them:

| Horizon | Validation: as is | `sentinel` | Change | `clock` | Change | Test: as is | `sentinel` | Change | `clock` | Change |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 96 | 0.3905 | 0.3816 | -2.28% | 0.3758 | -1.54% | 0.1635 | 0.1599 | -2.17% | 0.1535 | -3.98% |
| 192 | 0.4641 | 0.4598 | -0.94% | 0.4513 | -1.84% | 0.2138 | 0.2161 | +1.11% | 0.2034 | -5.90% |
| 336 | 0.5541 | 0.5452 | -1.61% | 0.5389 | -1.14% | 0.2758 | 0.2775 | +0.60% | 0.2686 | -3.20% |
| 720 | 0.6831 | 0.6763 | -0.99% | 0.6677 | -1.26% | 0.3644 | 0.3583 | -1.69% | 0.3487 | -2.69% |
| Mean | | | -1.46% | | -1.45% | | | -0.54% | | -3.94% |

- **Both rules pass.** Each lowers the validation MSE at all four horizons. Together they lower it by 2.88% on average
  and the test MSE by 4.47%, at every horizon; the averages of Weather go from 0.2544 to 0.2435 (MSE) and from 0.2918
  to 0.2778 (MAE).
- **The test gain is the clock's.** Filling the -9999 alone leaves the test MSE about where it was, higher at 192 and
  336 steps: two GPU runs of the third version with the same seed differ by 0.1% to 1.9% on Weather.
- **False lags.** On the file as it is, seven of the eight neighbours of OT peak at lags of 5 to 42 steps; with the
  -9999 filled, its eight neighbours all peak at lag 0. Of the 168 neighbour pairs of Weather, 159 stay.

So both rules are defaults, and the `clock` runs are the Weather runs of the configuration: `results_gpu_v4.tsv` holds them
again as its last rows of `v4`, and `scripts/experiments.py` adds these rows to a `results/results_gpu_v4.tsv` that lacks
them. Nothing has to run again on the other twelve datasets. On Weather the runs from before the rules do not count any
more; the ablation, the robustness tests and the analysis have run there again.

### Does Weather change the results of the other datasets?

No. The defects stay in Weather's own rows:

- **Training.** Every run is a process of its own. It reads one data file and computes the statistics, neighbours, cycle
  and anchor from it. With both rules on, the inputs of the other twelve datasets are bitwise the same. ETTh1 and
  Exchange at 96 steps were trained twice on the CPU: without the Weather file, and with it, right after a run on
  Weather (its anchor alone) and with the rules on. Both end at the same checkpoint, bit for bit.
- **The shared configuration** is the one path from Weather to the other datasets: it was chosen by means over 52
  settings, four of them Weather's. Without those four, no decision changes and no ablation changes sign (every row but
  the first two with today's runs of Weather):

| Comparison | Validation: 13 datasets | Without Weather | Test: 13 datasets | Without Weather |
| --- | ---: | ---: | ---: | ---: |
| FreDF's loss (`fredf` against `v3`; kept) | -0.23% | -0.17% | -0.97% | -0.76% |
| The shrunk week and `--dn_shrink 15` (`v4` against `fredf`; kept) | -1.98% | -2.20% | -1.40% | -1.56% |
| (c) the daily cycle (`day` against `v4`; not kept) | +2.63% | +2.87% | +0.64% | +0.74% |
| (j) all variables (`global` against `v4`; not kept) | +0.48% | +0.42% | -0.07% | -0.18% |
| (o) without the neighbours | +4.30% | +4.13% | +4.26% | +3.54% |
| (p) without the lags | +0.29% | +0.24% | -0.32% | -0.52% |
| (e) without the mixer | +3.58% | +3.68% | +4.30% | +4.28% |
| (f) without the transfer | -0.81% | -0.89% | -1.39% | -1.57% |
| (i) random neighbours | +0.30% | +0.20% | -0.11% | -0.08% |
| (g) the mixer without the lags | -0.09% | -0.12% | -0.16% | -0.19% |
| (h) the transfer at lag 0 | -0.69% | -0.74% | -1.49% | -1.66% |
| (m) without the lag-aligned loss | +1.27% | +1.34% | +1.82% | +1.91% |
| (a) without the closed-form anchor | +8.30% | +8.74% | +7.84% | +8.45% |
| (b) the anchor trained with the rest | +1.12% | +0.96% | +2.20% | +2.02% |
| (d) without a cycle | +16.59% | +17.87% | +12.76% | +13.92% |
| (l) the MSE instead of FreDF's loss | +0.87% | +0.90% | +1.57% | +1.60% |
| (n) without the supervision of the base | +0.15% | +0.14% | +0.63% | +0.68% |

- Leaving Weather out moves a validation mean by 0.01 to 0.44 points, and that of (d) by 1.3. Of the thirteen datasets it
  is on average the seventh most influential; PEMS07, PEMS03, PEMS08, Exchange or Traffic moves every one of these means
  most. `kappa` has its lowest validation mean at 20 with Weather and without it, and 15 is about 0.02 points above that
  in both.
- **The averages** over the datasets do change, because Weather is one of the two datasets where DLTNet trails most. In
  the comparison of the paper (12 models) its mean rank by MSE was 4.31, without Weather 4.00, and is 4.23 with the data
  rules; by MAE 4.23, 3.67 and 4.08.

The first two rows had Weather as the file is, which `--as_is` compares:

```bash
python scripts/compare_runs.py --file results_gpu_v4.tsv --new v4 --base_file results_gpu_v3b.tsv --base fredf --as_is
python scripts/compare_runs.py --file results_gpu_v4.tsv --new v4 --base_file results_gpu_v3b.tsv --base fredf --as_is --without Weather
python scripts/experiment_tables.py ablation                        # 13 datasets
python scripts/experiment_tables.py ablation --without Weather      # also: kappa, robustness
```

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
| `--result_file` | `./results/results.tsv` | the TSV that gets one row per run |
| `--des` | | free label of the run (result row and checkpoint name) |
| `--dn_transfer` | `basis` | kernels: `basis` (lag kernels), `shift` (one tap at the CCF peak lag; variant (r) of the [ablation](#ablation)), `lag0` (lag 0 only), `none` (the base alone) |
| `--dn_parts` | `both` | `both`, `obs` (observed changes only), `pred` (forecast changes only) |
| `--dn_dynamic` | 1 | input-dependent coefficients (0: static) |
| `--dn_train` | `joint` | `joint`, or `twostage` (the validation guard) |
| `--dlt_dyn_dim` | 16 | size of the window summary of the input-dependent coefficients |
| `--dlt_ccf_len` | 8000 | most recent training steps used to select the neighbours |
| `--dlt_neighbours` | `ccf` | `ccf` (top-k), `random` (k random sources, seeded by `--seed`), `all` |
| `--use_norm` | 1 | per-window normalisation (RevIN without affine); 0: none, for the anchor too ([Normalisation](#normalisation)) |
| `--dn_anchor` | `probe` | `probe`: start from the closed-form anchor; `none`: start as the second version (cycle and linear map learned from scratch) |
| `--dn_anchor_lr` | 0 | learning rate of the anchor's cycle and linear map, a multiple of `--learning_rate` (0: fixed) |
| `--dn_ncycle` | `none` | a second cycle, in the normalised window: `fit` (fitted with the anchor), `train` (a correction from zero) |
| `--warmup` | 1 | the learning rate rises linearly from 0 over the first epoch (0: off) |
| `--freq_loss` | 0.8 | weight `b` of the frequency loss (FreDF) in the forecast and auxiliary losses: `(1 - b) MSE + b mean \|F(e)\|`, `F` the orthonormal DFT of the error over the horizon; 0: the MSE ([Where the third version lags](#where-the-third-version-lags)) |
| `--lag_loss_lags` | `peak` | the offsets of the lag-aligned loss: `peak`, every pair at its peak lag; `zero`, the same pairs at lag 0 (variant (q) of the [ablation](#ablation)) |
| `--weight_decay` | 0 | AdamW's decoupled weight decay of the trained parameters (0: Adam) |
| `--val_steps` | 50 | also validate every N training steps (0: after every epoch only); the patience stays in epochs |
| `--dn_lead` | 0 | lead segments: the last `tau` values of a neighbour (the horizon steps it leads) in its key and value in the mixer |
| `--dn_cores` | 1 | core tokens of the mixer (attention-weighted means of all variables) |
| `--dn_mixer_lags` | 1 | 0 (a control): the mixer ignores the peak lags of the neighbours |
| `--dn_backbone` | `mixer` | `mixer` (channel-independent base plus the neighbour mixer), `mamba` (the mixer with the Mamba-2 temporal path), `ci` (channel-independent base alone) |
| `--dn_cycle` | 1 | the cycle of every variable, over a week (0: off) |
| `--dn_blocks`, `--dn_heads`, `--dn_ff` | 2, 4, 0 | mixer blocks, attention heads, feed-forward width (0: `--d_model`) |
| `--dn_stats` | 0 | window mean, log standard deviation and level (where the cycle lies in the normalised window) in the mixer tokens |
| `--dn_marks` | 0 | time-mark tokens in the mixer (datasets with time stamps) |
| `--dn_patch`, `--dn_tdim`, `--dn_tblocks`, `--dn_state` | 8, 64, 1, 16 | temporal path of `mamba`: patch length, token width, bidirectional Mamba-2 blocks, state size |
| `--dn_shrink` | 15 | `kappa`: in validation and test the corrections get the weight `n / (n + kappa)` at lead `h`, `n` = training rows / `h`; 0: off (also off with `--dn_anchor none`) |
| `--dn_global` | 0 | 1: in every mixer block every variable also attends to all variables, after its neighbours (full attention, as in iTransformer) |
| `--cycle_week` | 1 | 1: the cycle is a week of steps on every dataset, shrunk toward a day; 0: a day on every dataset (none on Exchange) |
| `--cycle_len` | 0 | 0: the cycle of `--cycle_week`; N > 0 only to rebuild runs made before (a day; 168 on ECL and Traffic, 1 on Exchange) |

## Results

The test MSE and MAE of the defaults on the standardised scale: seed 2021, look-back 96, on one RTX 4090
(`results_gpu_v4.tsv`, label `v4`; [The GPU runs of the defaults](#the-gpu-runs-of-the-defaults)). [Against the latest
models](#against-the-latest-models) compares them with published results. To write the tables again:

```bash
python scripts/results_table.py --file results_gpu_v4.tsv --des v4 --readme
```

`run.py` appends your own runs to `results/results.tsv`, which holds the CPU runs of the first version; without `--file`
the script tabulates that file (`--device cuda` for the GPU runs in it).

The other result files at the repository root: the variants of the [ablation](#ablation) are in `results_gpu_v5.tsv`. The
runs of the first version (`--dn_backbone ci --dn_cycle 0 --dn_anchor none`, all 13 datasets) are in `results_gpu.tsv`,
those of the third version in `results_gpu_v3.tsv`, and those of the defaults before the current ones (the third version
with the frequency loss, `--des fredf`) in `results_gpu_v3b.tsv`. [Where the third version
lags](#where-the-third-version-lags) compares the third version with S-Mamba and TQNet, and [From the second to the third
version](#from-the-second-to-the-third-version) has the tests on one CPU thread.

<!-- results -->
Each cell gives MSE / MAE (device: cuda, --dn_backbone mixer --dn_cycle 1 (a week) --dn_anchor probe --freq_loss 0.8 --dn_shrink 15).

| Dataset | 96 | 192 | 336 | 720 | Mean |
| --- | ---: | ---: | ---: | ---: | ---: |
| ETTh1 | 0.376 / 0.394 | 0.422 / 0.421 | 0.463 / 0.446 | 0.484 / 0.481 | 0.437 / 0.436 |
| ETTh2 | 0.296 / 0.347 | 0.376 / 0.397 | 0.414 / 0.430 | 0.417 / 0.443 | 0.376 / 0.404 |
| ETTm1 | 0.301 / 0.345 | 0.356 / 0.377 | 0.402 / 0.407 | 0.440 / 0.438 | 0.375 / 0.392 |
| ETTm2 | 0.168 / 0.258 | 0.236 / 0.303 | 0.301 / 0.343 | 0.396 / 0.399 | 0.275 / 0.326 |
| Weather | 0.154 / 0.202 | 0.203 / 0.251 | 0.269 / 0.302 | 0.349 / 0.356 | 0.244 / 0.278 |
| ECL | 0.130 / 0.225 | 0.148 / 0.242 | 0.164 / 0.261 | 0.201 / 0.297 | 0.161 / 0.256 |
| Traffic | 0.405 / 0.252 | 0.424 / 0.261 | 0.458 / 0.280 | 0.520 / 0.291 | 0.452 / 0.271 |
| Exchange | 0.082 / 0.198 | 0.187 / 0.307 | 0.331 / 0.414 | 0.856 / 0.698 | 0.364 / 0.404 |
| Solar | 0.173 / 0.232 | 0.194 / 0.247 | 0.228 / 0.263 | 0.228 / 0.265 | 0.206 / 0.252 |

| Dataset | 12 | 24 | 48 | 96 | Mean |
| --- | ---: | ---: | ---: | ---: | ---: |
| PEMS03 | 0.063 / 0.163 | 0.079 / 0.182 | 0.111 / 0.211 | 0.150 / 0.241 | 0.101 / 0.199 |
| PEMS04 | 0.069 / 0.165 | 0.078 / 0.176 | 0.092 / 0.191 | 0.107 / 0.209 | 0.086 / 0.185 |
| PEMS07 | 0.052 / 0.137 | 0.063 / 0.149 | 0.081 / 0.166 | 0.096 / 0.181 | 0.073 / 0.158 |
| PEMS08 | 0.071 / 0.159 | 0.093 / 0.179 | 0.129 / 0.200 | 0.185 / 0.220 | 0.119 / 0.190 |
<!-- /results -->

## Against the latest models

`results_gpu_v4.tsv` at the repository root holds three GPU runs of all 52 settings, seed 2021, look-back 96 (code
eaa137f): the defaults (`--des v4`), the daily cycle (`--des day`) and the attention over all variables
(`--des global`); [The GPU runs of the defaults](#the-gpu-runs-of-the-defaults) has what they decided. It also holds the
Weather runs of the two data rules (`sentinel`, `clock`; code 004ea82), and the `clock` rows again as the last rows of
`v4`, so that Weather is scored here with the data rules, today's defaults. The table gives the test MSE of the defaults
averaged over the four horizons of every dataset (96 to 720 steps; PEMS 12 to 96), against the averages reported with the
same look-back and horizons by TQNet and TimeFilter (ICML 2025), TimeMixer++ (ICLR 2025), OLinear (NeurIPS 2025), GTR
(ICLR 2026) and PhaseOT (a preprint of December 2026). The lowest value and the rank are taken over the 19 published
models of those papers' tables (`python scripts/compare_latest.py --file results_gpu_v4.tsv --des v4`; `--all` shows
every model, `--metric mae` the MAE):

| Dataset | DLTNet | TQNet | TimeFilter | TimeMixer++ | OLinear | GTR | PhaseOT * | Lowest | Change | Rank |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- | ---: | ---: |
| ETTh1 | 0.4366 | 0.441 | 0.420 | 0.419 | 0.424 | 0.439 | 0.4054 | 0.419 (TimeMixer++) | +4.2% | 7 of 20 |
| ETTh2 | 0.3757 | 0.378 | 0.364 | 0.339 | 0.367 | 0.372 | 0.3401 | 0.339 (TimeMixer++) | +10.8% | 12 of 20 |
| ETTm1 | 0.3748 | 0.377 | 0.377 | 0.369 | 0.374 | 0.367 | 0.3574 | 0.367 (GTR) | +2.1% | 4 of 20 |
| ETTm2 | 0.2753 | 0.277 | 0.272 | 0.269 | 0.270 | 0.268 | 0.269 | 0.266 (CycleNet) | +3.5% | 9 of 20 |
| Weather | 0.2435 | 0.242 | 0.239 | 0.226 | 0.237 | 0.239 | 0.2433 | 0.226 (TimeMixer++) | +7.8% | 11 of 20 |
| Exchange | 0.3641 |  |  | 0.357 | 0.355 |  |  | 0.333 (Fredformer) | +9.3% | 8 of 11 |
| ECL | 0.1606 | 0.164 | 0.158 | 0.165 | 0.159 | 0.166 | 0.1658 | 0.158 (TimeFilter) | +1.7% | 3 of 20 |
| Traffic | 0.4517 | 0.445 | 0.407 | 0.416 | 0.451 | 0.470 | 0.4572 | 0.407 (TimeFilter) | +11.0% | 10 of 20 |
| Solar | 0.2055 | 0.198 | 0.223 | 0.203 | 0.215 | 0.194 | 0.2271 | 0.194 (GTR) | +6.0% | 4 of 20 |
| PEMS03 | 0.1007 | 0.097 |  | 0.165 | 0.095 | 0.087 |  | 0.087 (GTR) | +15.7% | 4 of 16 |
| PEMS04 | 0.0864 | 0.091 |  | 0.136 | 0.091 | 0.087 |  | 0.087 (GTR) | -0.6% | 1 of 16 |
| PEMS07 | 0.0731 | 0.075 |  | 0.152 | 0.077 | 0.076 |  | 0.075 (TQNet) | -2.5% | 1 of 16 |
| PEMS08 | 0.1193 | 0.142 |  | 0.200 | 0.113 | 0.142 |  | 0.113 (OLinear) | +5.6% | 2 of 16 |

\* Preprint (mean of three runs), not in the lowest value and the rank. Sources:
[TQNet](https://arxiv.org/abs/2505.12917) (Table 2), [TimeFilter](https://arxiv.org/abs/2501.13041) (Tables 1 and 8),
[OLinear](https://arxiv.org/abs/2505.08550) (Table 15, also for TimeMixer++, Fredformer, Leddam, CARD and FilterNet),
[GTR](https://arxiv.org/abs/2602.10847) (Tables 1 and 2, also for RAFT, S-Mamba, CycleNet, SOFTS, TimeXer and the
older models) and [PhaseOT](https://arxiv.org/abs/2612.26795) (Table 1, also for DTAF).

- **Lowest** on two datasets: PEMS04 (0.0864 against GTR's 0.087) and PEMS07 (0.0731 against TQNet's 0.075); by the
  MAE also on PEMS08 (0.1895 against OLinear's 0.194).
- **Within 5%** on four: ECL (+1.7% against TimeFilter), ETTm1 (+2.1% against GTR), ETTm2 (+3.5% against CycleNet) and
  ETTh1 (+4.2% against TimeMixer++).
- **Behind** on seven: PEMS08 (+5.6% against OLinear, second of 16), Solar (+6.0% against GTR), Weather (+7.8% against
  TimeMixer++; +12.6% before the data rules), Exchange (+9.3% against Fredformer), ETTh2 (+10.8% against TimeMixer++),
  Traffic (+11.0% against TimeFilter) and PEMS03 (+15.7% against GTR).
- **PEMS at 12 to 48 steps.** TimeFilter reports PEMS only at these horizons. Averaged over them, DLTNet scores 0.084,
  0.080, 0.065 and 0.097 on PEMS03, PEMS04, PEMS07 and PEMS08, against TimeFilter's 0.084, 0.083, 0.071 and 0.083.
- **MAE** (`--metric mae`): lowest on PEMS04 (-2.0%), PEMS07 (-3.4%) and PEMS08 (-2.3%), 1% to 5% above the lowest on
  ETTh1, ETTm1, ETTm2, ECL and Exchange, and 5% to 16% above it on PEMS03, ETTh2, Traffic, Weather and Solar. OLinear
  has the lowest MAE on six datasets. On Traffic DLTNet ranks fifth on the MAE and tenth on the MSE: most of its errors
  are small, and a few are large.
- **Against the defaults before them** (the `fredf` rows of `results_gpu_v3b.tsv`: a daily cycle, 168 steps on ECL and
  Traffic and 1 on Exchange, and no lead-time weights), the mean test MSE of a dataset fell on Exchange (-26.8%),
  PEMS07 (-18.2%), ECL (-3.8%), PEMS08 (-1.9%), Traffic (-1.7%) and PEMS04 (-1.3%), and rose on PEMS03 (+3.4%), ETTm2
  (+2.8%), ETTm1 (+2.2%), Solar (+1.8%), ETTh1 and ETTh2 (+1.1%) and Weather (+0.5% as the file is; with the data rules it
  fell by 3.8%).

What the comparison can and cannot say:

- **One configuration against searches per dataset.** The papers choose the learning rate, the width, the batch size or
  the depth per dataset or per group of datasets: OLinear from three rates, three widths, four batch sizes and three
  depths; TimeFilter gives a table of settings per dataset; GTR picks the rate from three; TQNet uses one rate for ETT
  and one for the rest. DLTNet runs one configuration on every dataset.
- **One seed.** Two GPU runs of the third version (`results_gpu_v3.tsv` and the `v3` rows of `results_gpu_v3b.tsv`)
  differ by 2.0% per setting on the test split on average (0.4% at the median), and by 24% on Exchange at 720 steps.
  Differences of a few percent on one dataset are not settled by one run.
- **Copied numbers.** The other models' numbers come from the papers' tables; none was rerun here. Here the test split
  holds every window, as in TQNet and CycleNet; code that drops the last incomplete test batch scores a few windows
  fewer.
- **Where the gaps come from.** On PEMS04 and PEMS07, where DLTNet leads, the lead is that of the anchor and of the
  neighbours, not of the lags: the test MSE is 0.107 and 0.094 without the closed-form anchor, 0.092 and 0.077 without
  the neighbours, and 0.086 and 0.073 without the lags, as with them ([Ablation](#ablation)). On Traffic half of the gap
  to TimeFilter is that of the transfer: without it the MSE is 0.4296 instead of 0.4517. Traffic records its 862 sensors
  every hour, and 98% of the selected pairs peak at lag 0 (`python scripts/neighbour_check.py`): the delays between the
  sensors are shorter than a step, so the lags have nothing to add there, and the models that mix all variables
  (TimeFilter, SOFTS, S-Mamba) lead. On PEMS03 the validation and the test split disagree: the daily cycle is 11.7%
  worse on the first and 5.4% better on the second.
  The current defaults closed most of the gap of the long forecasts: on Exchange at 720 steps the trained model scores
  0.856 on the test split, against 1.345 before them (the anchor alone scored 0.836 there before them, OLinear 0.837);
  `scripts/shrink_check.py` at `kappa` 0 shows how much of it the lead-time weights make.

## Where the third version lags

`results_gpu_v3.tsv` at the repository root holds the GPU runs of the third version (code 1004d69, the defaults until
the frequency loss): all 52 settings, seed 2021, look-back 96. Below, the test MSE averaged over the four horizons,
against S-Mamba (the same loaders, seed 2021, on an RTX 4090) and TQNet (ICML 2025), a recent state-of-the-art model
reported with these settings (the averages of its Table 2, look-back 96):

| Dataset | DLTNet v3 | S-Mamba | Change | TQNet (paper) | Change |
| --- | ---: | ---: | ---: | ---: | ---: |
| ETTh1 | 0.431 | 0.459 | -6.0% | 0.441 | -2.3% |
| ETTh2 | 0.374 | 0.381 | -1.7% | 0.378 | -0.9% |
| ETTm1 | 0.373 | 0.399 | -6.4% | 0.377 | -1.1% |
| ETTm2 | 0.272 | 0.289 | -5.9% | 0.277 | -1.9% |
| Weather | 0.260 | 0.253 | +3.1% | 0.242 | +7.6% |
| Exchange | 0.622 | 0.364 | +71.2% | | |
| ECL | 0.171 | 0.172 | -0.6% | 0.164 | +4.0% |
| Traffic | 0.463 | 0.415 | +11.6% | 0.445 | +4.1% |
| Solar | 0.207 | 0.243 | -14.6% | 0.198 | +4.7% |
| PEMS03 | 0.096 | 0.134 | -28.7% | 0.097 | -1.1% |
| PEMS04 | 0.089 | 0.096 | -6.7% | 0.091 | -2.0% |
| PEMS07 | 0.088 | 0.091 | -2.9% | 0.075 | +17.9% |
| PEMS08 | 0.125 | 0.154 | -19.1% | 0.142 | -12.3% |

The settings furthest behind, with the test MSE of the anchor alone (closed form, `--train_epochs 0`):

| Setting | DLTNet v3 | S-Mamba | TQNet (paper) | Anchor alone |
| --- | ---: | ---: | ---: | ---: |
| Traffic 96 | 0.404 | 0.381 | 0.413 | 0.473 |
| Traffic 720 | 0.565 | 0.464 | 0.486 | 0.513 |
| ECL 720 | 0.231 | 0.204 | 0.201 | 0.209 |
| Weather 336 | 0.286 | 0.275 | 0.262 | 0.314 |
| Weather 720 | 0.371 | 0.354 | 0.344 | 0.388 |
| Exchange 336 | 0.372 | 0.330 | | 0.323 |
| Exchange 720 | 1.859 | 0.857 | | 0.836 |
| PEMS07 96 | 0.131 | 0.122 | 0.103 | 0.225 |

Four causes:

1. **The level of long forecasts.** On ECL and Traffic at 720 steps and on Exchange at 336 and 720, the trained model
   is worse on the test split than the anchor it starts from. `scripts/band_change.py` splits the change that the
   trained corrections make to the MSE over the frequency bins of the horizon (the orthonormal DFT, so the bins add up
   to the change). Bin 0 (DC) is the mean of the correction over the horizon: a shift of the forecast's level. On the
   checkpoints of the CPU tests it carries almost all of the change, where the corrections help and where they hurt
   (ECL and Traffic are too large for CPU runs):

   | Setting | Split | Change of the MSE | DC bin | Bins 1-2 | Bins 3 and up |
   | --- | --- | ---: | ---: | ---: | ---: |
   | ETTh2 720 | validation | +4.01% | +3.60% | +0.26% | +0.15% |
   | Exchange 720 | training | -32.38% | -25.88% | -5.21% | -1.29% |
   | Exchange 720 | test | +89.90% | +72.53% | +14.11% | +3.26% |
   | Weather 96 | validation | -10.13% | -7.97% | -1.97% | -0.19% |
   | ETTm1 96 | validation | -8.70% | -4.91% | -3.49% | -0.30% |

   The level that the training split teaches holds on the later splits of Weather and ETTm1. It does not hold on
   Exchange (exchange rates drift like a random walk) or on ETTh at 720 steps. Over a long horizon a level error enters
   every step of the MSE: a shift of one standard deviation doubles the MSE at any horizon, so the MSE rewards fitting
   the level of the training split. On ETTh1 and ETTh2 at 96 steps the checkpoints after 50 to 100 steps lower the
   validation MSE by 3.0% and 2.0% and raise the test MSE by 3.2% and 4.6%, mostly through the lowest bins; on ETTh2 the
   training MSE of that checkpoint is even 10.8% above the anchor's. There the validation split picks one of the early,
   noisy checkpoints. The shift comes from the window, not from constant terms: with the output biases of the MLP and
   the mixer set to zero, the trained model of Exchange at 720 steps is still 94.9% above the anchor on the test split.
2. **Weather's cycle.** The anchor's cycle is fixed on the standardised scale, and the daily cycle of Weather changes
   its amplitude with the season ([From the second to the third version](#from-the-second-to-the-third-version)).
   Without its cycle the anchor's test MSE falls at every horizon (0.292 against 0.314 at 336 steps, 0.364 against
   0.388 at 720), while its validation MSE rises (0.642 against 0.599 at 336, 0.762 against 0.723 at 720).
3. **Traffic's 862 sensors.** The corrections see 8 neighbours of every variable and one core token; S-Mamba and
   iTransformer mix all variables in every layer. Traffic is where S-Mamba leads at every horizon (+6% to +22%), and
   where the anchor is weakest (0.473 at 96 steps).
4. **PEMS07's normalisation.** The defaults use RevIN on every dataset; S-Mamba runs PEMS07 without normalisation, and
   so does the anchor best there (validation MSE 0.193 against 0.228 at 96 steps). [Normalisation](#normalisation) has
   why the method keeps one setting.

What the literature offers:

- **FreDF** ([Wang et al., ICLR 2025](https://arxiv.org/abs/2402.02399)): the MSE of a direct forecast treats the
  steps of the horizon as independent, while they are autocorrelated. FreDF mixes in the error of the forecast's
  frequency components, `(1 - b) MSE + b mean |F(e)|` with the DFT `F` of the error over the horizon (`b = 0.8` for
  ETTh1 in its code); it lowered iTransformer's average MSE by 9.6% on Weather, 3.4% on ECL and 1.6% on Traffic. The
  level is one of `H / 2 + 1` bins there, so the term weighs the level less the longer the horizon: a level error of
  one standard deviation adds 44%, 21% and 8% to it at 12, 96 and 720 steps, against about 100% to the MSE.
  `--freq_loss b` uses it in the forecast loss and in the auxiliary loss of the base forecast.
- **PRReg** ([Han et al., 2023](https://arxiv.org/abs/2304.05206)): channel-dependent models fit the training split
  better and drift more on later splits than channel-independent ones. PRReg predicts the residual from the last value
  and adds weight decay, tuned from 1e-6 to 1. The corrections of DLTNet are already residuals, of the anchor;
  `--weight_decay` adds AdamW's decoupled weight decay.
- **SAN** ([Liu et al., NeurIPS 2023](https://papers.neurips.cc/paper_files/paper/2023/file/2e19dab94882bc95ed094c4399cfda02-Paper-Conference.pdf))
  predicts the level of every slice of the horizon with a separate small model, and **FAN**
  ([Ye et al., NeurIPS 2024](https://arxiv.org/abs/2409.20371)) takes the dominant frequencies out of every window
  (Weather's changing cycle). Both change the normalisation; not tried here.
- **TQNet** ([Lin et al., ICML 2025](https://arxiv.org/abs/2505.12917)) uses one learning rate per dataset group (1e-3
  on ETT, 3e-3 elsewhere) and output dropout 0.5 on the small datasets; the method keeps one configuration.

<!-- freq -->
Tests of `--freq_loss 0.8` against the third version (the defaults then, with the MSE) on one CPU thread, seed 2021.
The validation MSE of the best checkpoint decides; the test MSE is shown for reference (development data). The
defaults of ETTh1, ETTh2 and Exchange at 336 steps and of ETTm2 and Weather at 720 are new runs; the others are those
of the tests above:

| Setting | Anchor | Defaults | `--freq_loss 0.8` | Change | Test: defaults | Test: `--freq_loss 0.8` |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| ETTh1 96 | 0.6894 | 0.6685 | 0.6714 | +0.43% | 0.3835 | 0.3736 |
| ETTh1 336 | 1.2691 | 1.2650 | 1.2645 | -0.04% | 0.4604 | 0.4590 |
| ETTh1 720 | 1.5360 | 1.5372 | 1.5398 | +0.17% | 0.4716 | 0.4831 |
| ETTh2 96 | 0.2062 | 0.2020 | 0.2010 | -0.49% | 0.2979 | 0.2912 |
| ETTh2 336 | 0.3520 | 0.3520 | 0.3538 | +0.51% | 0.4116 | 0.4104 |
| ETTh2 720 | 0.5943 | 0.6182 | 0.6136 | -0.74% | 0.4138 | 0.4140 |
| ETTm1 96 | 0.3928 | 0.3586 | 0.3545 | -1.15% | 0.3032 | 0.3056 |
| ETTm2 96 | 0.1191 | 0.1165 | 0.1151 | -1.21% | 0.1669 | 0.1697 |
| ETTm2 720 | 0.2814 | 0.2774 | 0.2771 | -0.10% | 0.3937 | 0.3878 |
| Exchange 96 | 0.1290 | 0.1249 | 0.1216 | -2.64% | 0.0826 | 0.0804 |
| Exchange 336 | 0.3834 | 0.3617 | 0.3604 | -0.34% | 0.3527 | 0.3373 |
| Exchange 720 | 1.0874 | 1.1100 | 1.2291 | +10.73% | 1.5876 | 1.3006 |
| Weather 96 | 0.4362 | 0.3920 | 0.3887 | -0.84% | 0.1672 | 0.1605 |
| Weather 720 | 0.7229 | 0.6841 | 0.6769 | -1.05% | 0.3721 | 0.3673 |
| PEMS08 96 † | 0.3424 | 0.2384 | 0.2365 | -0.79% | 0.2011 | 0.2003 |

† Six epochs (`--train_epochs 6`), checks after every epoch only (`--val_steps 0`).

- **Validation.** The validation MSE fell on 11 of the 15 settings, by 0.04% to 2.64%, and rose on 4. The mean change
  is +0.16% because of Exchange at 720 steps (+10.73%): with 41 validation windows, the checks of the defaults range
  from 1.11 to 1.57. Without that setting the mean is -0.59%. A step is kept for its mean validation change, so
  `--freq_loss` stayed off until the GPU test below.
- **Test** (development data). The test MSE fell on 11 of the 15 settings and by 2.2% on average: on Exchange by 2.7%
  to 18.1% (1.301 against 1.588 at 720 steps), on Weather by 4.0% at 96 steps (0.161 against 0.167; MAE 0.214 against
  0.223) and by 1.3% at 720. It rose on ETTm1 and ETTm2 at 96 steps (+0.8%, +1.7%), on ETTh1 at 720 (+2.4%) and on
  ETTh2 at 720 (+0.05%).
- **The level.** The frequency loss shrinks the level shift where it hurts and keeps it where it helps. On the test
  split of Exchange the DC bin's part of the change falls from +5.87% to +2.71% at 336 steps and from +72.53% to
  +43.38% at 720; on Weather at 96 steps it goes from -13.92% to -15.43%.
- **The GPU benchmark decides.** The settings furthest behind (ECL, Traffic, Solar, PEMS07) are too large for CPU runs,
  and their validation splits are the largest. Every result row now has the validation MSE, so both configurations can
  be compared over all 52 settings by the same rule: `--freq_loss 0.8` becomes the default if it lowers the mean
  validation MSE.

```bash
R="--device cuda --result_file results/results_gpu_v3b.tsv"
ARGS="$R --des v3" bash scripts/train_all.sh                       # the defaults, with the validation MSE in every row
ARGS="$R --des fredf --freq_loss 0.8" bash scripts/train_all.sh    # FreDF
python scripts/compare_runs.py --file results/results_gpu_v3b.tsv --base v3 --new fredf
```

**On the GPU** (`results_gpu_v3b.tsv`: both labels in one batch, code f0fe48b). The mean change of the settings of
every dataset, as `python scripts/compare_runs.py --file results_gpu_v3b.tsv --base v3 --new fredf` prints them:

| Dataset | Validation | Test | Dataset | Validation | Test |
| --- | ---: | ---: | --- | ---: | ---: |
| ETTh1 | +0.19% | +0.21% | Traffic | -0.38% | -0.62% |
| ETTh2 | -0.35% | -0.81% | Solar | -0.56% | -2.75% |
| ETTm1 | -0.12% | -0.49% | PEMS03 | +1.19% | -0.15% |
| ETTm2 | -0.40% | -1.14% | PEMS04 | -1.02% | -1.31% |
| Weather | -0.94% | -3.52% | PEMS07 | -2.51% | -0.20% |
| Exchange | +5.70% | -1.33% | PEMS08 | -1.15% | -1.99% |
| ECL | -2.57% | +1.44% | All 52 settings | -0.23% | -0.97% |

- **Validation.** The mean change over the 52 settings is -0.23% (lower on 36, median -0.43%), and -0.79% without
  Exchange at 720 steps, where the validation MSE rose by 28.7% (1.248 against 0.970, on 41 windows). By the rule,
  `--freq_loss 0.8` is the default since. The mean of the raw validation MSE rises instead (0.3294 against 0.3258),
  all of it from Exchange at 720 steps: the rule weighs every setting the same.
- **Test** (development data). The test MSE fell on 37 settings and by 0.97% on average, most on Weather and Solar; it
  rose on ECL (+7.9% at 720 steps) and ETTh1. A rerun of the same defaults (`results_gpu_v3.tsv` against the `v3`
  rows) changes it by -0.46% on average (0.00% without Exchange at 720 steps) and lowers it on 27 settings: the
  frequency loss moves the test MSE a little further than a rerun does, and more consistently.
- **Time.** 3.97 hours of training for the 52 settings, against 3.60 with the MSE.

The 52 settings of `results_gpu_v3.tsv` took 3.9 hours of training. `--weight_decay` (PRReg's regulariser) was not
tested: AdamW shrinks a weight by `lr x wd` per step (3e-4 at `wd = 0.1`), and on ETTh and Exchange the validation
picks checkpoints within the first few hundred steps.
<!-- /freq -->

## Long forecasts and all variables

Two of the causes of [Where the third version lags](#where-the-third-version-lags) get an option each: the level of
long forecasts (`--dn_shrink`, a default since) and the variables beyond the neighbours (`--dn_global`, off: it did not
help on the CPU tests).

### The corrections by lead time

On the GPU (the third version, in the table of the settings furthest behind above), the trained model is worse than
its anchor on the test split of Exchange at 336 and 720 steps and of ECL and Traffic at 720, and better at Weather 336
and 720, Traffic 96 and PEMS07 96. What separates them is `n = N / H`, the rows of the training split divided by the
horizon: how many horizons that do not overlap the corrections learn from. It is 7 to 26 where they hurt (Exchange 720:
7.4, Exchange 336: 15.8, Traffic 720: 17.1, ECL 720: 25.6) and 51 or more where they help (Weather 720: 51.2, Weather
336: 110, Traffic 96: 128, PEMS07 96: 176). Overlapping windows add few independent observations: a regression on
`h`-step changes has about `N / h` of them, and its errors at neighbouring horizons are nearly the same
([Valkanov, 2003](https://rady.ucsd.edu/_files/faculty-research/valkanov/long-horizon.pdf);
[Boudoukh, Richardson and Whitelaw, 2008](https://www.nber.org/papers/w11841)).

Within a horizon the CPU checkpoints of the frequency-loss tests show the same. The change of the test MSE that the
trained corrections make, by lead time (`python scripts/band_change.py` gives it by frequency instead):

| Setting | `n` | 1-24 | 25-48 | 49-96 | 97-192 | 193-336 | 337-720 | All |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Exchange 720 | 7.4 | +2.4% | +8.6% | +11.1% | +22.3% | +52.7% | +58.7% | +55.6% |
| ETTh1 720 | 12.0 | +0.0% | +0.8% | +2.8% | +2.1% | +5.1% | +7.9% | +6.0% |
| Exchange 336 | 15.8 | -0.4% | -2.7% | -2.9% | +1.5% | +6.4% | | +4.6% |
| ETTm2 720 | 48.0 | -0.8% | +2.9% | +0.2% | -1.2% | -2.1% | -1.9% | -1.7% |
| Weather 720 | 51.2 | -17.8% | -21.7% | -14.4% | -10.6% | -5.9% | -3.1% | -5.4% |

Where `n` is small the harm grows with the lead time. No one correction causes it. On the test split of Exchange at
720 steps the anchor scores 0.836, with the MLP and the mixer 0.840, with the transfer 1.344, and with all three 1.301;
on ETTh1 at 720 steps the mixer takes the anchor's 0.456 to 0.481; on Weather at 720 steps every correction helps
(0.388 for the anchor, 0.370 with the MLP and the mixer, 0.367 with all three).

### Shrinking the corrections by lead time (`--dn_shrink`)

`--dn_shrink kappa` multiplies the corrections at lead `h` (the forecast minus the linear map's) by

`w(h) = n / (n + kappa)`,  `n = N / h`,

the weight a normal prior gives the mean of `n` noisy observations when the noise variance is `kappa` times the prior
variance: the posterior mean of the correction. The weights act in validation and test, so a run chooses its checkpoint
on the forecast it is tested with. They do not act in training, where the output rows of every lead would only grow by
`1 / w(h)` to undo them. At `kappa = 15` and 720 steps `w` is 0.33 on Exchange, 0.44 on ETTh, 0.53 on Traffic, 0.63 on
ECL and 0.76 to 0.77 on ETTm, Weather and Solar; at 96 steps it is 0.79 on Exchange and 0.86 to 0.96 elsewhere. The
corrections, the neighbours and their lags with them, stay in every forecast.

Since training does not change, `scripts/shrink_check.py` applies the weights to finished runs: it loads their
checkpoints and scores them without the weights and with those of several `kappa`. On the 15 CPU checkpoints of the
frequency-loss tests (chosen without the weights; a run with them chooses its checkpoint on the weighted validation
MSE, which lowered it further in the runs below):

| `kappa` | Validation: mean change | Median | Lower on | Test: mean change | Lower on |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 3 | -0.39% | -0.03% | 14 of 15 | -1.13% | 15 of 15 |
| 5 | -0.54% | -0.06% | 14 | -1.57% | 15 |
| 10 | -0.73% | -0.11% | 13 | -2.20% | 15 |
| 15 | -0.80% | -0.09% | 13 | -2.53% | 14 |
| 20 | -0.83% | -0.08% | 10 | -2.73% | 14 |
| 30 | -0.81% | -0.08% | 10 | -2.95% | 14 |

- **Validation.** The mean change levels off from `kappa = 15`. Exchange at 720 steps carries most of it (-9.4% at
  `kappa = 15`, on 41 validation windows); without that setting the mean change is -0.10%, -0.13%, -0.18%, -0.19%,
  -0.17% and -0.11% for the six values, largest at 15. `kappa = 20` and 30 raise the validation MSE on 5 settings
  (Exchange at 96 and 336 steps among them), `kappa = 15` on 2 (Exchange 96 by 0.06%, ETTh2 96 by 0.09%). So
  `kappa = 15` is the default until the GPU test below decides: within 0.03 points of the largest mean change, the
  largest without Exchange at 720 steps, and lower on 13 of the 15 settings.
- **Test** (development data). The weights lower the test MSE of 14 of the 15 settings at `kappa = 15`: by 29% on
  Exchange at 720 steps (0.921 against 1.301; the anchor alone scores 0.836), by 2.9% on Exchange at 336 and ETTh1 at
  720, by 0.65% on Weather at 720 and by 0.03% to 0.56% on the others but PEMS08, where they raise it by 0.06%.

Runs with the weights (`--dn_shrink 15`) on the four settings where the corrections harm the test split most and on
Weather at 720 steps, where they help, against the runs without them (the defaults until now):

| Setting | Validation: without | With | Change | Test: without | With | Change |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Exchange 720 | 1.2291 | 1.1109 | -9.62% | 1.3006 | 0.8968 | -31.05% |
| ETTh1 720 | 1.5398 | 1.5269 | -0.84% | 0.4831 | 0.4783 | -1.00% |
| ETTh2 720 | 0.6136 | 0.6037 | -1.62% | 0.4140 | 0.4135 | -0.12% |
| Exchange 336 | 0.3604 | 0.3570 | -0.95% | 0.3373 | 0.3415 | +1.24% |
| Weather 720 | 0.6769 | 0.6752 | -0.25% | 0.3673 | 0.3633 | -1.11% |

The validation MSE fell on all five, by 2.66% on average. Choosing the checkpoint on the weighted validation MSE
lowers it further than the weights alone do (-0.84% against -0.29% on ETTh1 at 720 steps, -0.95% against -0.10% on
Exchange at 336, -0.25% against -0.15% on Weather at 720). The test MSE fell on four (on Weather at 720 steps from
0.367 to 0.363); on Exchange at 336 steps the run with the weights chose a later checkpoint, which scores 1.2% worse
there.

### All variables in the mixer (`--dn_global`)

The mixer lets every variable attend to its `k = 8` neighbours and one core token. On Traffic (862 sensors), where
S-Mamba leads at every horizon, several of the models ahead of DLTNet mix all variables in every layer (iTransformer,
S-Mamba, SOFTS, TimeFilter). `--dn_global 1` adds to every block, after the attention over the neighbours and their lags, an
attention of every variable over all variables, as in iTransformer (pre-norm and residual, with the block's heads). Its
output layer starts at zero and its weights are drawn without changing the others', so the model starts as the one
without it, and its neighbours and lags stay as they are. It costs `C^2` pairs per block (memory-efficient attention on
the GPU). Like every option it applies on every dataset, also where the `k` neighbours are already all the other
variables (ETT and Exchange).

<!-- global -->
Tests on one CPU thread, seed 2021, against the frequency-loss runs of the tests above (without `--dn_shrink`, so that
only the attention changes). The validation MSE of the best checkpoint decides; the test MSE is for reference. The
first runs started the attention's output layer at random, as iTransformer does; the option now starts it at zero:

| Setting | Variables | Validation: without | Random start | Zero start | Test: without | Random start | Zero start |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| PEMS08 96 † | 170 | 0.2365 | 0.2472 (+4.51%) | 0.2444 (+3.31%) | 0.2003 | 0.2087 (+4.19%) | 0.2028 (+1.24%) |
| Weather 96 | 21 | 0.3887 | 0.3885 (-0.04%) | 0.3889 (+0.06%) | 0.1605 | 0.1638 (+2.02%) | 0.1657 (+3.24%) |
| Weather 720 | 21 | 0.6769 | | 0.6836 (+0.99%) | 0.3673 | | 0.3726 (+1.43%) |
| ETTm1 96 | 7 | 0.3545 | 0.3598 (+1.51%) | 0.3597 (+1.48%) | 0.3056 | 0.3144 (+2.87%) | 0.3102 (+1.50%) |

† Six epochs, checks after every epoch only.

- **Validation.** The attention over all variables raised the validation MSE on PEMS08, on Weather at 720 steps and on
  ETTm1, with either start, and left it level on Weather at 96. On ETTm1 the 6 neighbours are already all the other
  variables, so the attention repeats what the neighbour attention sees, without the lags, and adds 1.5%.
- **PEMS08.** With the zero start it learns faster at first (validation MSE 0.255 against 0.277 after two epochs) and
  then more slowly: after six epochs neither its validation nor its training loss is lower (training loss 0.0999
  against 0.0980). The neighbours and the core token already carry what the other sensors add there, and the attention
  over all 170 costs 40% to 70% more time per epoch on one CPU thread.
- So `--dn_global` stays off. Traffic, ECL, Solar and PEMS07, where full attention could matter most, are too large for
  CPU runs; [The GPU runs of the defaults](#the-gpu-runs-of-the-defaults) test it on every dataset.
<!-- /global -->

## One cycle for every dataset

Until now the length of the cycle came from a table: a day of steps, and a week on ECL and Traffic, as CycleNet and
TQNet set it. A length chosen per dataset is a setting per dataset, so one rule replaces the table: every cycle covers
a week, shrunk toward the day by an estimate from the training split (`shrunk_cycle` in
`src/layers/DLTNet_anchor.py`):

- `d` is the mean of a variable at every phase of the day and `w` its mean at every phase of the week, on the
  standardised training split. `e = w - d` (with `d` repeated over the seven days) is how each day of the week differs
  from the average day.
- `b = clip(mean(e_odd e_even) / mean(e e), 0, 1)`, where `e_odd` and `e_even` are the same deviation measured on the
  odd and on the even weeks of the training split alone: the share of `e` that repeats from one half of the weeks to
  the other. It is the split-half reliability of `e`, the weight an empirical-Bayes estimate gives a mean measured with
  noise.
- The cycle of the variable is `d + b e`.

Where the days of the week differ, as on roads and in offices, `b` is near 1 and the cycle is the week (median over the
variables: 0.87 to 0.95 on PEMS, 0.95 on ECL, 0.99 on Traffic). Where they do not, as for the sun and the weather, it
is 0 for most variables, whose cycle is then the day (12 of 21 on Weather, 101 of 137 on Solar). On ETT it is about one
half. On the daily Exchange a day is one step, so `d` is the mean of the series, and `b` is 0 for 6 of the 8 rates.

The anchor alone (no training), by its validation MSE under each cycle (`python scripts/cycle_check.py --dataset all`).
The cycle used before is in bold; the change is that of the shrunk week against it:

| Setting | Day | Week | Shrunk week | Change | Share kept |
| --- | ---: | ---: | ---: | ---: | ---: |
| ETTh1 96 | **0.6894** | 0.6889 | 0.6867 | -0.38% | 0.46 |
| ETTh1 720 | **1.5360** | 1.5359 | 1.5345 | -0.09% | 0.46 |
| ETTh2 96 | **0.2062** | 0.2124 | 0.2085 | +1.13% | 0.53 |
| ETTh2 720 | **0.5943** | 0.6000 | 0.5967 | +0.40% | 0.53 |
| ETTm1 96 | **0.3928** | 0.3940 | 0.3919 | -0.23% | 0.51 |
| ETTm1 720 | **0.9708** | 0.9728 | 0.9700 | -0.09% | 0.51 |
| ETTm2 96 | **0.1191** | 0.1242 | 0.1209 | +1.56% | 0.56 |
| ETTm2 720 | **0.2814** | 0.2900 | 0.2853 | +1.36% | 0.56 |
| Weather 96 | **0.4362** | 0.4515 | 0.4374 | +0.28% | 0.00 |
| Weather 720 | **0.7229** | 0.7657 | 0.7300 | +0.97% | 0.00 |
| Exchange 96 | **0.1290** | 0.1291 | 0.1290 | +0.00% | 0.00 |
| Exchange 720 | **1.0874** | 1.0874 | 1.0874 | -0.00% | 0.00 |
| Solar 96 | **0.1649** | 0.1682 | 0.1650 | +0.05% | 0.00 |
| Solar 720 | **0.1924** | 0.1939 | 0.1923 | -0.01% | 0.00 |
| PEMS03 12 | **0.0721** | 0.0554 | 0.0545 | -24.52% | 0.95 |
| PEMS03 96 | **0.1972** | 0.0832 | 0.0822 | -58.33% | 0.95 |
| PEMS04 12 | **0.0819** | 0.0733 | 0.0708 | -13.57% | 0.87 |
| PEMS04 96 | **0.1955** | 0.1050 | 0.1037 | -46.93% | 0.87 |
| PEMS07 12 | **0.0695** | 0.0609 | 0.0597 | -14.20% | 0.95 |
| PEMS07 96 | **0.2277** | 0.1315 | 0.1296 | -43.07% | 0.95 |
| PEMS08 12 | **0.0913** | 0.0882 | 0.0855 | -6.38% | 0.90 |
| PEMS08 96 | **0.3424** | 0.2465 | 0.2473 | -27.78% | 0.90 |
| ECL 96 | 0.1698 | **0.1158** | 0.1157 | -0.08% | 0.95 |
| ECL 720 | 0.2122 | **0.1747** | 0.1746 | -0.07% | 0.95 |
| Traffic 96 | 0.5128 | **0.3895** | 0.3896 | +0.03% | 0.99 |
| Traffic 720 | 0.5071 | **0.4239** | 0.4239 | +0.02% | 0.99 |

- **The rule against the table before.** Over the 26 settings the anchor's validation MSE falls by 8.8% on average. It
  rises on 10 settings, on 4 of them by less than 0.06%, and by at most 1.6% (ETTm2 at 96 steps). PEMS gains most
  (-6% to -58%): the anchor's linear map sees only the window, at most 96 steps (8 hours) there, and no time stamps,
  so only the cycle can tell it the day of the week. ETTh2, ETTm2 and Weather lose 0.3% to 1.6%: the days of the week
  differ in their training year (a share of about one half on ETT), but less so in the validation months.
- **A day everywhere** (`--cycle_week 0`) keeps the table's numbers on 22 settings and raises the anchor's validation
  MSE on ECL and Traffic by 20% to 47%. On the test split, ECL at 96 steps: 0.194 against 0.143 with the week, Traffic
  at 96: 0.635 against 0.473, ECL at 720: 0.247 against 0.209, Traffic at 720: 0.617 against 0.513.
- **A week everywhere, not shrunk,** is noisy where the training split holds few weeks of a weak weekly pattern: +3.5%
  on Weather at 96 steps and +5.9% at 720, +1.0% to +4.3% on ETTh2 and ETTm2 against the day. On average against the
  day the plain week lowers the validation MSE by 11.2%, the shrunk week by 12.3%.
- Two other estimates of `b`, from the first half of the training weeks against the second and from the series less
  its mean over a moving week, changed the mean by less than 0.3 points (-12.31% and -12.09% against the day) and kept
  the losses on ETTh2, ETTm2 and Weather. The odd and the even weeks, the simplest, stay.

<!-- weekly -->
Trained runs on one CPU thread, seed 2021, with the defaults (`--dn_shrink 15`), against the same runs with the cycle
of before: the frequency-loss runs above, with `--dn_shrink 15` where they exist, otherwise without it and with the
weights applied afterwards by `scripts/shrink_check.py`. The validation MSE is that of the best checkpoint; the test MSE
is for reference. The share is the median over the variables:

| Setting | Share kept | Validation: before | Weekly | Change | Test: before | Weekly | Change |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| ETTh1 96 | 0.46 | 0.6712 | 0.6683 | -0.43% | 0.3724 | 0.3746 | +0.60% |
| ETTh1 720 | 0.46 | 1.5269 | 1.5302 | +0.22% | 0.4783 | 0.4856 | +1.52% |
| ETTh2 96 | 0.53 | 0.2012 | 0.2037 | +1.26% | 0.2901 | 0.2956 | +1.91% |
| ETTh2 720 | 0.53 | 0.6037 | 0.6063 | +0.44% | 0.4135 | 0.4177 | +1.02% |
| ETTm1 96 | 0.51 | 0.3539 | 0.3559 | +0.56% | 0.3043 | 0.3004 | -1.28% |
| ETTm2 96 | 0.56 | 0.1151 | 0.1171 | +1.74% | 0.1694 | 0.1719 | +1.44% |
| ETTm2 720 | 0.56 | 0.2771 | 0.2813 | +1.51% | 0.3875 | 0.3958 | +2.14% |
| Weather 96 | 0.00 | 0.3884 | 0.3897 | +0.34% | 0.1605 | 0.1624 | +1.20% |
| Exchange 96 | 0.00 | 0.1217 | 0.1216 | -0.01% | 0.0802 | 0.0828 | +3.19% |
| Exchange 720 | 0.00 | 1.1109 | 1.1418 | +2.78% | 0.8968 | 0.8407 | -6.25% |
| PEMS08 96 | 0.90 | 0.2364 | 0.2361 | -0.12% | 0.2005 | 0.1989 | -0.78% |

- **ETT.** The weekly part raises the validation MSE on six of the seven settings, by 0.2% to 1.7%, as the anchor alone
  predicted (ETTh1 at 96 steps: -0.4%).
- **Weather.** The share is 0 for 12 of the 21 variables, and the validation MSE rises by 0.3%, as the anchor's did.
- **PEMS08.** The week lowers the anchor's validation MSE by 28%, the trained model's by 0.1% (test: -0.8%). The trained
  corrections make up for the day's cycle: with it the model ends at 0.2365 after six epochs, with the week at 0.2361
  after one, and then the validation MSE rises while the training loss keeps falling (0.078 against 0.127 after two
  epochs). These runs check the validation MSE after every epoch only; the GPU runs check it every 50 steps.
- **Exchange.** The cycle is nearly zero (`b = 0` for 6 of the 8 rates), but the model now has one, and the layer that
  reads it changes the random start of the layers built after it: Exchange at 720 steps (41 validation windows) moves
  by +2.8% on the validation split and -6.3% on the test split from that alone.
- Over the 11 settings the validation MSE rises by 0.75% on average (lower on 3 of them); the test MSE rises by 0.43%.
  On these datasets the table had a day, and after training the week adds little there. The rule is the one way found to
  keep the week of ECL and Traffic, where a day costs the anchor 20% to 47%, without a setting per dataset; the CPU
  cannot train those, nor PEMS03, PEMS04 and PEMS07, in full. The GPU decides between the week and the day
  (`--cycle_week 0`), each the same on every dataset ([The GPU runs of the defaults](#the-gpu-runs-of-the-defaults)).
<!-- /weekly -->

## The GPU runs of the defaults

The batches planned here ran on all 52 settings (`results_gpu_v4.tsv`, code eaa137f), before the data rules became
defaults: Weather is as the file is in every number of this section (`--as_is`), and without it no decision changes
([Does Weather change the results](#does-weather-change-the-results-of-the-other-datasets)). By the validation rule, the
mean over the 52 settings of the relative change of the validation MSE:

| Batch | Against | Validation | Lower on | Test | Decision |
| --- | --- | ---: | ---: | ---: | --- |
| `v4`: the shrunk week and `--dn_shrink 15` | `fredf` of `results_gpu_v3b.tsv` | -1.98% | 27 of 52 | -1.40% | the defaults |
| `day`: `--cycle_week 0` | `v4` | +2.56% | 21 of 52 | +0.64% | the week stays |
| `global`: `--dn_global 1` | `v4` | +0.39% | 20 of 52 | -0.05% | stays off |

```bash
python scripts/compare_runs.py --file results_gpu_v4.tsv --new v4 --base_file results_gpu_v3b.tsv --base fredf --as_is
python scripts/compare_runs.py --file results_gpu_v4.tsv --base v4 --new day --as_is
python scripts/compare_runs.py --file results_gpu_v4.tsv --base v4 --new global --as_is
```

- **The week.** The daily cycle raises the validation MSE by 5% to 12% on ECL, Traffic, PEMS03 and PEMS07, where the
  share of the week kept is near 1, and lowers it by 1% to 2% on ETTh2, ETTm2 and Weather. With the week, the anchor
  alone is 19% to 44% lower on ECL, Traffic and PEMS than with the day, and within 2% of it elsewhere.
- **All variables.** The attention over all variables moves the validation MSE of every dataset by less than 2%; on the
  test split it lowers Traffic, ECL, Solar and Exchange by 1.1% to 2.0% and raises Weather by 1.5% and PEMS03 by 3.0%.
- **The corrections.** The trained model lowers the validation MSE of its anchor by 7.7% over the 52 settings (on 49 of
  them; 7.8% with the data rules, on the same 49): most on Solar (17.8%) and PEMS07 (16.8%), least on ETTh1 (1.3%) and
  ETTh2 (0.1%).
- **Cost.** The 52 settings of `v4` took 2.5 hours of training on one RTX 4090, validation included; `day` and `global`
  took 3.0 and 2.9 hours.

`kappa` stays at 15. On the checkpoints of `v4`, Weather with the data rules (`kappa_v4.tsv` in `results.zip`), the
weights lower the validation MSE by 0.37% on average at 15 and by 0.39% at 20, the lowest of the seven values; the test
MSE falls by 1.19% and 1.37%.

With today's runs of Weather, `day` and `global` change the validation MSE by +2.63% and +0.48% and the test MSE by
+0.64% and -0.07% ((c) and (j) of the [ablation](#ablation)): both decisions stand.

## The experiments of the paper

The paper (unforgettablerep/Mamba-DLT-paper) reports the `v4` rows as its main results. Its other experiments are
lists of jobs that `scripts/experiments.py` runs on a pool of GPUs, and `scripts/experiment_tables.py` turns their
result files into Markdown tables. The designs follow the experiment workflows of the paperlib framework (`main.zip` of
unforgettablerep/paperlib): an ablation that changes one part at a time against the full model, one hyperparameter at a
time at horizon 96, perturbations of the standardised test inputs of trained models (zero-shot), and its efficiency
protocol, whose records of eleven baselines stand beside DLTNet's. Where the claims of DLTNet need more, the designs go
further: the ablation runs on all 52 settings of the main results and also removes each of the two contributions as a
whole, and the robustness tests add perturbations that hit the neighbours and their lags.

```bash
python scripts/experiments.py ablation --gpus 0,1,2,3           # 18 variants, each on all 52 settings
python scripts/experiments.py robustness --gpus 0 --labels v4 abl_o abl_p    # no training: perturbed test windows
python scripts/experiments.py analysis --gpus 0                 # no training: kappa, the lag attention, the error by lead time
python scripts/experiments.py sensitivity --gpus 0,1 --para 2   # 5 options, horizon 96, 5 datasets
python scripts/experiments.py efficiency --gpus 0               # alone on its GPU
python scripts/experiments.py seeds --gpus 0,1                  # optional: v4 with the seeds 2022 to 2025

python scripts/experiment_tables.py ablation
python scripts/experiment_tables.py sensitivity
python scripts/experiment_tables.py robustness --labels v4 abl_o abl_p
python scripts/experiment_tables.py efficiency --baselines <paperlib>/output/efficiency/results_by_dataset
python scripts/experiment_tables.py kappa
python scripts/experiment_tables.py leads
python scripts/experiment_tables.py seeds
```

Every job is one process (`run.py` or a script of `scripts/`) on one GPU of `--gpus`, with `--para` jobs on a GPU at
a time; its log goes to `logs/<experiment>/`. A job whose rows are in its result file already is skipped, so a stopped
experiment resumes where it stopped (Ctrl-C or `kill` stops its running jobs too). A result on Weather from before the
data rules does not count and is computed again; the results of the other datasets stand, since the rules do not change
them. `--datasets`, `--variants`, `--params`, `--seeds` and `--labels` narrow an experiment, `--dry_run` prints its jobs
without running them, and `--data_dir` points at the data. The runs of `v4` and of the variants are read from
`results/results_gpu_v4.tsv` and `results/results_gpu_v5.tsv`, which start as copies of the files at the repository root
where there are none. Robustness and analysis load the checkpoints of the runs (`checkpoints/`), so they run on the
machine that trained them.

| Experiment | Training | Result file | Label of the rows |
| --- | --- | --- | --- |
| `ablation` | 52 runs per variant (`v4`: 2.5 hours on one GPU) | `results/results_gpu_v5.tsv`; (c) and (j): `results/results_gpu_v4.tsv` | `abl_<letter>`; `day`, `global` |
| `sensitivity` | one run per value and dataset (`v4` at 96 on the five: 9.0 minutes) | `results/sensitivity.tsv` | `sens_<option>_<value>`, `sens_default` |
| `robustness` | none: the checkpoints of the label | `results/robustness.tsv` | the label of the runs |
| `efficiency` | four runs at batch 16; the rest timing only | `results/efficiency.tsv` | the variant |
| `analysis` | none: the checkpoints of `v4`, by lead time also those of (p), (s), (o), (f), (h), (r) and (q) | `results/kappa_v4.tsv`, `results/attention_v4.tsv`, `results/leads.tsv` | the label of the runs |
| `seeds` | 52 runs per seed | `results/results_gpu_v4_seeds.tsv` | `v4` |

### What is left to run

Nothing in the paper waits for a run: `results.zip` holds all the experiments above except the optional seeds. Three
things would add to it, on one RTX 4090:

| Command | Jobs | What they are | GPU time |
| --- | ---: | --- | --- |
| `ablation --variants s` | 52 | (s), every lag at zero at once and the pairs kept: what the lags are worth together. (g), (h) and (q) take away one use of the lags at a time, and (p) takes the loss away with them | about 2.7 hours, as (p) |
| the baselines in the paperlib framework ([Efficiency](#efficiency)) | 4 scripts | their time and memory on the RTX 4090 | not measured |
| `seeds` | 208 | the configuration with four more seeds | about 10 hours |

`--dry_run` lists the jobs that are left at any time. After (s), `analysis` scores its error by lead time as well (one
job, about a minute).

### Ablation

Every variant changes one part of the configuration (the options of `run.py` below, every other option at its default)
and runs on all 52 settings. (o) and (p) take away each of the two contributions as a whole; the others take apart the
neighbours, the lags, the anchor and the training. (q) is the control of (m): does the lag-aligned loss need the lags,
or only the pairs? (r) is a lighter transfer that keeps its lags: one tap per pair, as (h), but at the peak lag. (s) puts
every lag at zero at once and keeps the pairs, in the loss too; it has not run yet. The launcher trains the variants in
the order of the table, so the ones the paper needs most finish first. (c) and (j) ran with the configuration, so their
rows are in its file, and (k) needs no training: the analysis gives it as `kappa` 0 on the checkpoints of `v4`
(`--variants k` trains it instead, with early stopping on the unshrunk validation MSE).

| Variant | Options | What it removes or changes |
| --- | --- | --- |
| (o) | `--dn_backbone ci --dn_transfer none` | the neighbours: no path between the variables, (e) and (f) together |
| (p) | `--dn_mixer_lags 0 --dn_transfer lag0 --lag_loss 0` | the lags: the neighbours at lag 0 in the mixer and the transfer and no lag-aligned loss, (g), (h) and (m) together; the neighbours are still those of the lagged correlations |
| (s) | `--dn_mixer_lags 0 --dn_transfer lag0 --lag_loss_lags zero` | the lags alone: every lag at zero in the mixer, the transfer and the loss, (g), (h) and (q) together; the pairs stay |
| (e) | `--dn_backbone ci` | the mixer: a channel-independent base, the transfer kept |
| (f) | `--dn_transfer none` | the lead-lag transfer |
| (i) | `--dlt_neighbours random` | the selection: as many neighbours, drawn at random |
| (j) | `--dn_global 1` | adds the attention over all variables: label `global` of `results_gpu_v4.tsv` |
| (g) | `--dn_mixer_lags 0` | the lags in the mixer: every neighbour in the bucket of lag 0 |
| (h) | `--dn_transfer lag0` | the lags in the transfer: every leader at lag 0 |
| (r) | `--dn_transfer shift` | the lag kernels of the transfer: one tap per pair, at its peak lag |
| (m) | `--lag_loss 0` | the lag-aligned loss |
| (q) | `--lag_loss_lags zero` | the lags in the lag-aligned loss: the same pairs at lag 0 |
| (a) | `--dn_anchor none` | the closed form: the cycle and the linear map learned from their initial values; the shrinkage is off with it |
| (b) | `--dn_anchor_lr 1` | the fixed anchor: trained with the rest |
| (c) | `--cycle_week 0` | the week: the daily cycle; label `day` of `results_gpu_v4.tsv` |
| (d) | `--dn_cycle 0` | the cycle |
| (k) | `--dn_shrink 0` | the shrinkage by lead time: `kappa` 0 on the checkpoints of `v4` (analysis) |
| (l) | `--freq_loss 0` | FreDF's loss: the MSE |
| (n) | `--dn_aux 0` | the supervision of the base forecast |

`python scripts/experiment_tables.py ablation` gives the test MSE per dataset and, against `v4`, the mean relative
change of the validation and of the test MSE over the settings both have, with its standard error over the datasets. It
leaves the Weather runs from before the data rules out and says which, so a variant that has not run again on Weather is
compared on the other 48 settings.

**Results** (`results_gpu_v5.tsv`; (c) and (j) `results_gpu_v4.tsv`, (k) `kappa_v4.tsv`). Every change is against `v4`,
the mean over the 52 settings ± its standard error over the 13 datasets (the horizons of a dataset share their data);
positive: worse without the part. The last two columns are the means over the datasets with few variables (ETT and
Exchange) and with many (the other eight):

| Variant | Validation | Lower on | Test | C ≤ 8: validation, test | C ≥ 21: validation, test |
| --- | ---: | ---: | ---: | ---: | ---: |
| (o) without the neighbours | +4.30% ± 1.18 | 11 of 52 | +4.26% ± 1.78 | +0.9%, -1.9% | +6.4%, +8.1% |
| (p) without the lags and the lag-aligned loss | +0.29% ± 0.55 | 20 of 52 | -0.32% ± 0.56 | -0.6%, -0.5% | +0.9%, -0.2% |
| (e) channel-independent base | +3.58% ± 0.96 | 8 of 52 | +4.30% ± 1.25 | +0.7%, -0.3% | +5.4%, +7.2% |
| (f) without the lead-lag transfer | -0.81% ± 0.36 | 32 of 52 | -1.39% ± 0.59 | -0.6%, -1.0% | -0.9%, -1.6% |
| (i) random neighbours | +0.30% ± 0.47 | 25 of 52 | -0.11% ± 0.46 | -0.5%, +0.0% | +0.8%, -0.2% |
| (j) with the attention over all variables | +0.48% ± 0.23 | 19 of 52 | -0.07% ± 0.37 | +0.2%, -0.6% | +0.7%, +0.3% |
| (g) the mixer without the lag embeddings | -0.09% ± 0.08 | 30 of 52 | -0.16% ± 0.12 | -0.2%, -0.2% | +0.0%, -0.1% |
| (h) the transfer at lag 0 | -0.69% ± 0.46 | 33 of 52 | -1.49% ± 0.60 | -0.4%, -0.5% | -0.9%, -2.1% |
| (r) the transfer with one tap per pair, at its peak lag | -0.78% ± 0.45 | 31 of 52 | -1.10% ± 0.70 | -0.4%, -0.0% | -1.0%, -1.8% |
| (m) without the lag-aligned loss | +1.27% ± 0.52 | 13 of 52 | +1.82% ± 0.52 | +0.2%, +0.8% | +2.0%, +2.4% |
| (q) the lag-aligned loss on the same pairs at lag 0 | +0.08% ± 0.09 | 26 of 52 | -0.07% ± 0.13 | +0.2%, +0.1% | +0.0%, -0.2% |
| (a) without the closed-form anchor | +8.30% ± 2.32 | 4 of 52 | +7.84% ± 2.49 | +1.9%, +2.5% | +12.3%, +11.2% |
| (b) the anchor trained with the rest | +1.12% ± 0.55 | 15 of 52 | +2.20% ± 0.93 | +0.3%, +0.5% | +1.6%, +3.2% |
| (c) the daily cycle | +2.63% ± 1.26 | 20 of 52 | +0.64% ± 1.48 | -0.6%, -1.6% | +4.6%, +2.1% |
| (d) without a cycle | +16.59% ± 6.40 | 4 of 52 | +12.76% ± 4.88 | +1.1%, +2.1% | +26.3%, +19.4% |
| (k) without the lead-time shrinkage | +0.38% ± 0.16 | 9 of 52 | +1.27% ± 0.44 | +0.7%, +1.7% | +0.2%, +1.0% |
| (l) the MSE instead of the frequency loss | +0.87% ± 0.84 | 15 of 52 | +1.57% ± 0.50 | -0.8%, +1.2% | +1.9%, +1.8% |
| (n) without the supervision of the base forecast | +0.15% ± 0.14 | 26 of 52 | +0.63% ± 0.31 | +0.1%, +0.8% | +0.2%, +0.6% |

- **The anchor carries most.** Without the cycle (d) the validation MSE rises by 16.6%, with the cycle and the linear map
  learned from their initial values (a) by 8.3%, and with the anchor trained along with the rest (b) by 1.1%.
- **The neighbours help where there are many variables.** Without them (o) the validation MSE rises by 6.4% on the
  datasets with 21 or more variables, on 31 of their 32 settings, and nearly all of it is the mixer's (e). On ETT and
  Exchange, with 7 and 8 variables, they make no clear difference.
- **Which neighbours matters little.** Random ones (i) do as well on average, but not on PEMS (+1.4% on validation, +1.0%
  on test). The core token, a mean of all variables that takes 32% to 51% of the attention on ECL, Traffic, Solar and
  PEMS, may be why. The attention over all variables (j) brings nothing on top.
- **The lag-aligned loss helps** (m): 1.3% on validation and 1.8% on test. FreDF's loss (l), the weights by lead time
  (k) and the supervision of the base forecast (n) add less.
- **The lags do not pay.** Three parts use them, and with every lag at zero none gets measurably worse: the mixer (g)
  -0.09% ± 0.08, the transfer (h) -0.69% ± 0.46, the loss (q) +0.08% ± 0.09 on validation. So the loss needs the pairs,
  not their lags: without it (m) the error is 1.19% ± 0.51 higher than with it at lag 0. Without the lags and the loss (p)
  the errors change by +0.29% ± 0.55 on validation and -0.32% ± 0.56 on test.
- **The transfer raises the error.** Without it (f) the validation MSE is 0.8% lower and the test MSE 1.4%. In place of
  the mixer it helps a little ((e) against (o): -0.64% ± 0.60 on validation); beside the mixer, which reads the same
  windows, it adds errors. Its seven kernels per pair do so, not the reading of the neighbours' moves as such: with one
  tap per pair it is level with no transfer, at the peak lag ((r) against (f): +0.04% ± 0.21) as at lag 0 ((h) against
  (f): +0.13% ± 0.22). Repairs of the kernels tried on the CPU on four settings (no gradient to the base forecast, a tenth
  of the learning rate, positive lags only) did not do as well as one tap per pair on average.
- **By the rule that chose the configuration**, (f) would replace it: of `v4`, (f), (h) and (r) it has the lowest mean
  validation MSE, with (r) and (h) level with it. Its mean rank in the comparison of the paper would be 3.8 by the MSE and
  3.6 by the MAE, instead of 4.2 and 4.1. The configuration was fixed before the ablation, and the paper examines the
  model with every use of the lags in it, so the defaults stay as they are; the paper gives the ranks of both.

**By lead time** (`leads.tsv` in `results.zip`; `python scripts/experiment_tables.py leads` has every variant, the test
split and all datasets). A lag of `d` steps shows what a leader has already done for the first `d` steps of a forecast
only, so the lags should help there if anywhere. The change of the validation MSE against `v4`, the mean ± its standard
error over the datasets: on the left the eight datasets with 21 or more variables, on the right the variables with a
neighbour that leads them by at least that many steps:

| Steps | (o) no neighbours | (h) transfer at lag 0 | (q) loss at lag 0 | (r) against (h) | Led: (o) | Led: (h) | Led: (q) | Led: (r) against (h) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | +3.6% ± 1.1 | -0.2% ± 0.2 | +0.2% ± 0.2 | +0.3% ± 0.4 | +1.8% ± 1.3 | -0.7% ± 0.6 | -0.4% ± 0.4 | +0.3% ± 0.3 |
| 2 | +4.0% ± 1.2 | -0.4% ± 0.3 | +0.1% ± 0.2 | +0.0% ± 0.2 | +1.6% ± 1.1 | -1.0% ± 0.5 | -0.4% ± 0.3 | +0.2% ± 0.2 |
| 3 | +4.4% ± 1.6 | -0.5% ± 0.4 | -0.1% ± 0.1 | -0.0% ± 0.1 | +2.0% ± 1.1 | -0.7% ± 0.5 | -0.2% ± 0.2 | +0.1% ± 0.2 |
| 4-6 | +5.4% ± 2.1 | -0.4% ± 0.5 | -0.1% ± 0.1 | -0.1% ± 0.1 | +2.7% ± 1.4 | -0.7% ± 0.6 | -0.2% ± 0.2 | +0.0% ± 0.2 |
| 7-12 | +6.7% ± 2.5 | -0.6% ± 0.8 | +0.0% ± 0.1 | -0.3% ± 0.2 | +3.4% ± 2.0 | -0.9% ± 0.9 | -0.1% ± 0.3 | -0.1% ± 0.3 |
| 13-24 | +7.7% ± 2.2 | -0.8% ± 1.1 | +0.1% ± 0.2 | -0.4% ± 0.2 | +4.6% ± 3.5 | -1.0% ± 1.3 | +0.1% ± 0.3 | -0.1% ± 0.3 |
| 25-48 | +8.6% ± 2.0 | -0.9% ± 1.3 | +0.1% ± 0.1 | -0.4% ± 0.4 | +7.0% ± 6.4 | -1.4% ± 2.0 | +0.0% ± 0.3 | +0.4% ± 0.5 |
| 49-96 | +7.5% ± 1.4 | -0.7% ± 0.6 | +0.3% ± 0.4 | -0.6% ± 0.5 |  |  |  |  |

- **The neighbours' gain grows with the lead time** instead of fading where the lags end, so it does not come from
  moves that have already been observed.
- **The lags do not help where they could.** Neither over all variables nor over the led ones does a zero lag raise the
  error by more than 0.3%, and the lag of the transfer alone, (r) against (h), changes it by at most 0.6%, up or down.
- **One exception.** Three radiation variables of Weather count as led by up to 47 steps, through a correlation of 0.1
  with the temperature of the logger. There the kernels over many lags do help: from step 7 on, the MSE is 3% to 5% higher
  on validation and 6% to 9% higher on test without the transfer. On PEMS08 the led variables do better without the lags:
  8% to 18% on validation from step 7 on with the transfer at lag 0.

### Hyperparameter sensitivity

One option at a time takes the values below, every other option staying at the configuration, at horizon 96 on ETTh1,
ETTm1, Weather, ECL and PEMS08 (7 to 321 variables, hourly to 5-minute data), with seed 2021 (`--seeds 2021 2022 2023`:
the mean and standard deviation over three). The first five options run by default and `--params all` adds the other
four. A value that gives the configuration on a dataset is not run again: `k` is at most `C - 1`, so on ETTh1 and
ETTm1 (`C = 7`) 8 and 16 are the configuration. A look-back of 48 runs with the largest lag 47, since the model needs
`L < T`. The table reports the change of the test and of the validation MSE against the configuration; the
configuration stays as it is, chosen before on validation data.

| Option | Values (configuration first) | What it varies |
| --- | --- | --- |
| `--dlt_k` | 8; 2, 4, 16 | the number of neighbours of a variable |
| `--dlt_L` | 48; 12, 24, 72 | the largest lag of the neighbours |
| `--d_model` | 256; 64, 128, 512 | the width of the base and the mixer |
| `--learning_rate` | 0.003; 0.0005, 0.001, 0.01 | the learning rate |
| `--seq_len` | 96; 48, 192, 336, 720 | the look-back |
| `--dn_blocks` | 2; 1, 3, 4 | the blocks of the mixer |
| `--lag_loss` | 0.5; 0, 0.25, 0.75 | the weight of the lag-aligned loss |
| `--freq_loss` | 0.8; 0, 0.5, 1 | the weight of the frequency term of FreDF's loss |
| `--dropout` | 0.1; 0, 0.2, 0.3 | the dropout |

`kappa` (`--dn_shrink`) needs no training: the analysis scores 0, 5, 10, 15, 20, 30 and 50 on the checkpoints of
`v4` (`python scripts/experiment_tables.py kappa`).

**Results** (`sensitivity.tsv` in `results.zip`, the first five options). The other values of `k`, `L`, `d_model` and the
learning rate change the mean validation MSE over the five datasets by -0.7% to +0.9%. The look-back matters more: 48
steps raise it by 2.7% (test +9.1%), 192 and 336 lower it by 2.6% and 3.4% (test -2.8% and -3.9%, most of it on PEMS08),
and 720 by 0.1%. The configuration keeps 96 steps, the look-back of the published results that it is compared with.

### Robustness

No training (`scripts/robustness_check.py`): the checkpoints of the runs of a label (`v4` by default; the labels
`abl_<letter>` from the ablation file) forecast every test window from its clean look-back window and from the window
perturbed, at four levels of each perturbation. The targets stay clean, and the errors are measured on the
standardised scale, as in training.

| Perturbation | Levels | What happens to the look-back window |
| --- | --- | --- |
| `noise` | sigma 0.1, 0.2, 0.3, 0.5 | Gaussian noise added to every standardised value: the robustness runs of the paperlib framework |
| `missing` | p 0.1, 0.2, 0.3, 0.5 | every value missing with probability p, filled with the last value observed before it |
| `outage` | p 0.1, 0.2, 0.3, 0.5 | every variable missing for the whole window with probability p (a failed sensor), filled with 0, its training mean |
| `delay` | s 1, 2, 4, 8 | the clock of every variable d steps behind, d drawn from 0 to s: the lags between the variables shift |

Outages and delays test the two contributions at their weak points: a model that reads its neighbours may forecast a
variable worse when a neighbour fails, and one that reads their lags may suffer when the clocks drift apart. Under an
outage the rows also give the MSE over the variables that did not fail against that of the clean windows on the same
values (`change_kept`): 0 for a channel-independent model such as (o). (o) and (p) are therefore the references for
`v4` (`--labels v4 abl_o abl_p`). The perturbations are drawn from generators seeded by the dataset, the horizon, the
perturbation and its level, not by the label, so every label is scored on the same perturbed windows.

**Results** (`robustness.tsv` in `results.zip`; the mean relative change of the test MSE over the 52 settings).

- `v4` is 3.7% better than (o), the model without the neighbours, on the clean windows, 3.4% under noise of sigma 0.2,
  2.5% with half of the values missing and 0.5% with clocks up to 8 steps behind. The advantage is gone when 30% of the
  variables fail (+0.1%), and under noise of sigma 0.5 `v4` is 2.0% worse.
- When a variable fails, those that did not fail get 0.9% (p 0.1) to 4.7% (p 0.5) worse with `v4`; (o) reads no other
  variable, so they stay as they are.
- (p), the model without the lags, is as robust as `v4`: within 0.8% of it at every level.

### Efficiency

`scripts/efficiency.py` measures on one GPU, in FP32, with nothing else running on it:

- **The protocol of the paperlib framework**: batch 16, 10 epochs (patience 10), seed 2023, on ETTm1 96, Weather 96,
  ECL 336 and PEMS08 12. DLTNet is trained and tested there as `run.py` does, every other option at the configuration,
  and then timed: its parameters, the time of a training step (the batch, the forward pass, the loss, the backward pass
  and the step, the mean over 100 steps after 20), the time of the forward pass of a test batch (synchronised, the
  first 5 test batches left out, as the framework does), the peak GPU memory in training and in inference, and the test
  MSE. The framework's records of Autoformer, DLinear, Flowformer, Informer, iTransformer, MMPD, PatchTST, S-Mamba,
  SimpleTM, TimeMixer and Transformer (`output/efficiency/results_by_dataset/` in `main.zip`) were timed on an RTX 4090
  D, on ETTm1, Weather and ECL; the GPU runs of this repository are on an RTX 4090, which has 128 streaming
  multiprocessors to the 4090 D's 114. On another GPU, time them again with the framework (from its root, `bash
  scripts/efficiency/legacy/Exp4_ETTm1.sh`, and `Exp3_Weather.sh`, `Exp2_ECL.sh` and `Exp1_PEMS08.sh`, which append to
  that folder), and pass the folder with `--baselines`.
- **The cost by the number of variables**: at batch 32 and horizon 96, timing only, PEMS07 and Traffic with their first
  100, 200 and 400 variables (`--n_vars`) and with all of them (883 and 862), for DLTNet and three variants: `global`
  (`--dn_global 1`: every mixer block also attends to all variables, as iTransformer does), `dense` (`--dlt_neighbours
  all`: every other variable a lagged neighbour) and `ci` (`--dn_backbone ci --dn_transfer none`: no path between the
  variables). The neighbour attention of DLTNet takes `C (k + 2)` pairs, against `C^2` for the attention over all
  variables; a setting that runs out of memory gets the status `oom`.

**Results** (`efficiency.tsv` in `results.zip`, RTX 4090). In the protocol of the framework a training step of DLTNet
takes 10.7 ms on ETTm1 96, 8.6 on Weather 96, 19.0 on ECL 336 and 12.8 on PEMS08 12. The baselines have not been timed on
this card yet. By the number of variables of PEMS07, a training step of 32 windows (Traffic is alike):

| `C` | DLTNet | `global` | `dense` | `ci` |
| ---: | ---: | ---: | ---: | ---: |
| 100 | 12.5 ms, 0.29 GB | 13.3 ms, 0.33 GB | 55.4 ms, 1.98 GB | 5.2 ms, 0.06 GB |
| 200 | 13.9 ms, 0.55 GB | 15.9 ms, 0.62 GB | 160.5 ms, 7.65 GB | 4.5 ms, 0.11 GB |
| 400 | 24.5 ms, 1.07 GB | 29.9 ms, 1.21 GB | out of memory | 6.0 ms, 0.19 GB |
| 883 | 50.3 ms, 2.32 GB | 67.8 ms, 2.63 GB | out of memory | 9.4 ms, 0.41 GB |

From 200 variables on, the time and the memory of DLTNet grow about linearly in `C`. The neighbours are not free: without
them (`ci`) a step takes a fifth of the time.

### Analysis and seeds

`analysis` runs `scripts/shrink_check.py` (the validation and test MSE of the checkpoints of `v4` at `kappa` 0, 5, 10,
15, 20, 30 and 50, without training again), `scripts/attention_check.py` (the attention of the mixer on the variable
itself, on the core token and on every lag bucket of its neighbours) and, on `v4` and the variants (p), (s), (o), (f),
(h), (r) and (q) that have been trained, `scripts/lead_check.py`: the validation and test MSE by lead time, over all
variables and over those with a neighbour that leads them by at least that many steps ([Ablation](#ablation) has the
results). `python scripts/experiment_tables.py leads` compares the variants with `v4`.
`seeds` trains the configuration on all 52 settings with the seeds 2022 to 2025, for the spread of the main results over
seeds.

Upload the result files under `results/` (`results_gpu_v4.tsv`, `results_gpu_v5.tsv`, `sensitivity.tsv`,
`robustness.tsv`, `efficiency.tsv`, `kappa_v4.tsv`, `attention_v4.tsv`, `leads.tsv` and, if run,
`results_gpu_v4_seeds.tsv`); any of them can come alone.

**Results** (`attention_v4.tsv` in `results.zip`). The core token takes 32% to 51% of the attention on ECL, Traffic,
Solar and PEMS, and at most 13% elsewhere. A neighbour with a lag gets 1.2 to 2.0 times the weight of a neighbour at lag 0
on eleven of the twelve datasets that have both (0.9 times on Solar), so the mixer does tell them apart; by (g) this does
not lower the error.

## Why the model changed

### From the first to the second version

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

Two further ideas were tried in the mixer of the second version and left off: the window mean and log standard
deviation in the tokens (`--dn_stats 1`, to show the level) and the time-mark tokens (`--dn_marks 1`). On ETTh1 at 720
steps the mixer with the cycle reached a test MSE of 0.780 with both, 0.575 with the marks alone, and 0.517 with
neither. (That choice went by the test split; the third version decides by the validation split only.)

Tests of the second version on one CPU thread (seed 2021, test MSE). The first version is `--dn_backbone ci --dn_cycle
0`, from `results/results.tsv`, or from `results_gpu.tsv` where marked *:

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

### From the second to the third version

The second version (the mixer and a learned cycle, trained from PyTorch's initialisation) still lost to a plain linear
forecaster on part of ETT. Fitted in closed form on the training split, the linear map with the cycle (the anchor) had a
lower validation MSE than the trained second version:

- ETTh2 at 96 steps: 0.206 against 0.225;
- ETTh2 at 720 steps: 0.594 against 0.681;
- ETTh1 at 720 steps: 1.536 against 1.621.

Its corrections fitted patterns of the training split that the validation split does not share. The third version
therefore starts from the anchor and trains only the corrections, which start at zero. Every step was kept for its mean
change of the validation MSE against the anchor. The runs used one CPU thread and seed 2021; Exchange at 720 steps has
only 41 validation windows:

| Setting | Anchor | Corrections from zero, fixed anchor | + warm-up | + checks every 50 steps (defaults) |
| --- | ---: | ---: | ---: | ---: |
| ETTh1 96 | 0.689 | +1.5% | +0.5% | -3.0% |
| ETTh1 720 | 1.536 | -0.7% | +1.4% | +0.1% |
| ETTh2 96 | 0.206 | +6.8% | +5.2% | -2.0% |
| ETTh2 720 | 0.594 | +5.6% | +5.8% | +4.0% |
| Exchange 720 | 1.087 | +23.0% | -7.2% | +2.1% |
| Mean | | +7.2% | +1.1% | +0.2% |

- **A fixed anchor.** Training the anchor's cycle and linear map with the rest made the validation MSE worse in every
  pair that was run: ETTh2 at 96 steps (+6.1% against +4.7% with the anchor fixed), ETTh2 at 720 steps (+8.1% against
  +7.0%), ETTh1 at 720 steps (+1.3% against +0.1%) and PEMS08 at 96 steps (0.272 against 0.264 after two epochs).
- **The warm-up.** Adam takes steps of about the learning rate from the first batch on, so the corrections, starting at
  zero, jumped in the first epoch. The warm-up keeps the first steps small.
- **Checks inside an epoch.** On ETTh1 and ETTh2 the best checkpoint comes after 50 to 100 steps of the first epoch,
  and on ETTm2 after 200. On Exchange it comes at the end of the first or third epoch, on ETTm1 in the fifth, and on
  PEMS08 the validation MSE still falls after six epochs.

<!-- tests -->
Tests of the third version (the defaults) on one CPU thread, seed 2021. The validation MSE decided every step; the
test MSE is shown for reference. Validation MSE of the anchor alone (epoch 0) and of the tested checkpoint:

| Setting | Anchor | Third version | Change | Best checkpoint |
| --- | ---: | ---: | ---: | --- |
| ETTh1 96 | 0.689 | 0.668 | -3.0% | epoch 1, step 100 |
| ETTh1 720 | 1.536 | 1.537 | +0.1% | epoch 1, step 50 |
| ETTh2 96 | 0.206 | 0.202 | -2.0% | epoch 1, step 50 |
| ETTh2 720 | 0.594 | 0.618 | +4.0% | epoch 1, step 50 |
| ETTm1 96 | 0.393 | 0.359 | -8.7% | epoch 5, step 900 |
| ETTm2 96 | 0.119 | 0.117 | -2.1% | epoch 1, step 200 |
| Exchange 96 | 0.129 | 0.125 | -3.2% | epoch 1 |
| Exchange 720 | 1.087 | 1.110 | +2.1% | epoch 3 |
| Weather 96 | 0.436 | 0.392 | -10.1% | epoch 7, step 300 |
| PEMS04 96 ‡ | 0.195 | 0.105 | -46.2% | epoch 4, step 150 |
| PEMS08 96 † | 0.342 | 0.238 | -30.4% | epoch 5 |

Test MSE of the anchor alone (`--train_epochs 0`), of the third version and of the earlier runs:

| Setting | Anchor | Third version | Change | Second version | S-Mamba |
| --- | ---: | ---: | ---: | ---: | ---: |
| ETTh1 96 | 0.372 | 0.383 | +3.2% | 0.390 | 0.389 |
| ETTh1 720 | 0.456 | 0.472 | +3.5% | 0.517 | 0.511 |
| ETTh2 96 | 0.285 | 0.298 | +4.6% | 0.306 | 0.296 |
| ETTh2 720 | 0.416 | 0.414 | -0.6% | 0.447 | 0.433 |
| ETTm1 96 | 0.336 | 0.303 | -9.8% | 0.308 | 0.332 |
| ETTm2 96 | 0.170 | 0.167 | -2.0% |  | 0.179 |
| Exchange 96 | 0.081 | 0.083 | +1.4% | 0.085 | 0.087 |
| Exchange 720 | 0.836 | 1.588 | +89.9% | 1.692 | 0.857 |
| Weather 96 | 0.210 | 0.167 | -20.3% | 0.156 | 0.168 |
| PEMS04 96 ‡ | 0.231 | 0.122 | -47.1% | 0.189 | 0.123 |
| PEMS08 96 † | 0.323 | 0.201 | -37.8% | 0.244 | 0.282 |

† At most six epochs (`--train_epochs 6`), with the validation MSE still falling, and checks after every epoch only
(`--val_steps 0`).
‡ At most six epochs (`--train_epochs 6`), with checks every 50 steps. A restart of the machine ended the run in its
fourth epoch, with the validation MSE still falling; the best checkpoint until then was tested.

- **Where the anchor is hard to beat.** On ETTh1 and ETTh2 the best checkpoints come after 50 to 100 steps, and the
  test MSE stays within 5% of the anchor's (-0.6% to +4.6%). The validation split picks these checkpoints; on the test
  split the anchor alone would have been better on three of the four settings. Even so, the third version is ahead of
  the second version on all four, and of S-Mamba on all but ETTh2 at 96 steps (0.298 against 0.296).
- **Where the neighbours help.** The corrections took 10% off the anchor's test MSE on ETTm1 at 96 steps, 38% on
  PEMS08 and 47% on PEMS04. On PEMS08 the third version is 18% below the second version and 29% below S-Mamba; on
  PEMS04 it is 35% below the second version and level with S-Mamba (0.122 against 0.123), which ran without
  normalisation there (see [Normalisation](#normalisation)).
- **Exchange at 720 steps.** The 41 validation windows chose a checkpoint of the third epoch, whose test MSE is twice
  the anchor's (1.588 against 0.836). The first and second versions did no better (1.494 and 1.692).
- **Weather.** On the test split the third version is 7% above the second version (0.167 against 0.156) and level with
  S-Mamba (0.168); on the validation split it is 2% above the second version (0.392 against 0.384). The anchor's cycle
  is fixed on the standardised scale, and Weather's daily cycle changes its amplitude with the season: the test split
  (October to December) lies furthest from the training split (January to September). Without its cycle, the anchor's
  validation MSE rises by 10% (0.482 against 0.436), but its test MSE falls by 7% (0.195 against 0.210).
- **Lead segments** (`--dn_lead 1`) gave the validation MSE of the defaults on ETTh1 and ETTh2 (within 0.3 points of
  change) and a higher one on PEMS08 at 96 steps (0.243 against 0.238 after six epochs; test MSE 0.203 against 0.201),
  at 1.4 to 1.6 times the time per epoch. They stay off.
- **Level statistics** (`--dn_stats 1`) show the model the level that RevIN takes out. They changed the validation MSE
  by -5.2% on ETTh1 at 96 steps and -13.0% at 720, +5.5% on ETTh2 at 96 and +1.4% at 720, -1.8% on Exchange at 96 and
  +37.6% at 720: +4.1% on average, against -0.4% for the defaults on the same settings. They stay off.
- **A cycle in the normalised window** (`--dn_ncycle`), CycleNet's, scales with the window's standard deviation. Fitted
  with the linear map in closed form (`fit`), it changed the anchor's validation MSE by -2.8% on Weather, -4.2% on
  ETTm1, +0.2% on ETTh1, +1.0% on ETTh2, 0.0% on ETTm2 and Solar, +1.2% on PEMS08 and +1.7% on PEMS04 at 96 steps. In
  place of the cycle on the standardised scale it raised PEMS08's by 40% and Solar's by 69%: a flat window, at night,
  gives it no amplitude to scale. After training, `fit` changed the validation MSE of the defaults by +0.8% on ETTh1,
  +1.4% on ETTh2, -0.3% on ETTm1 and -1.2% on Weather (test MSE 0.167, unchanged). `train`, a correction that starts at
  zero, changed it by -0.6% on Weather (test MSE 0.163) and +4.2% on PEMS08, and by at most 0.3% on the six other
  settings of the tables above: +0.5% on average. It stays off.
<!-- /tests -->

## Using the model in your own code

With the repository root on the Python path:

```python
from types import SimpleNamespace

from src.model.DLTNet import Model
from src.utils.losses import forecast_loss

configs = SimpleNamespace(
    seq_len=96, pred_len=96, enc_in=7,          # look-back, horizon, variables
    d_model=256, e_layers=1, dropout=0.1,       # width, hidden layers and dropout of the base MLP (and the mixer)
    use_norm=1, dn_anchor="probe",              # RevIN; start from the closed-form anchor
    dn_backbone="mixer", dn_blocks=2, dn_heads=4, dn_ff=0,
    dn_cycle=1, cycle_len=168, day_len=24,      # the cycle: a week of hourly data, shrunk toward a day by the anchor
    dn_transfer="basis", dn_parts="both", dn_dynamic=1, dn_aux=0.5, dn_train="joint", freq_loss=0.8,   # FreDF's loss
    dn_shrink=15,                               # the corrections by lead time, in eval mode (model.eval())
    dlt_k=8, dlt_L=48, dlt_dyn_dim=16, dlt_ccf_len=8000, dlt_neighbours="ccf", seed=2021)
model = Model(configs)
model.prepare(train_values)                    # [steps, variables], the scaled training split: the anchor and the neighbours
for p in model.anchor_parameters():            # the anchor stays fixed (--dn_anchor_lr 0)
    p.requires_grad_(False)
y = model(x, None, None, None, start=start)    # x [batch, seq_len, variables] -> [batch, pred_len, variables]
loss = forecast_loss(y, target, 0.8) + model.extra_loss(x, y, target)   # + dn_aux x the same loss of the base forecast
```

- **Training split.** `prepare` fits the anchor on `train_values` and assumes that its first row is step 0 of the
  series, the phase origin of `start`; a loader's `Windows` of the training split (`src/data_provider/data_loader.py`)
  can be passed instead and carries its offset.
- **Phase.** `start` [batch] is the step of the first value of every window since the start of the series, by the clock: a
  missing row counts (the loaders of `src/data_provider/data_loader.py` give it). The cycle is read at `start mod
  cycle_len`. With `dn_cycle=0` it is not needed.
- **Saved models.** The anchor, the neighbours, their lags and the number of training rows (for `dn_shrink`) are
  parameters and buffers of the model, so a saved `state_dict` carries them, and a loaded model needs no `prepare`.
  A checkpoint saved before `--dn_shrink` loads too, and needs `prepare` (or `model.n_train`) for the weights.
  Checkpoints of the second version load with `dn_anchor="none"`.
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
| `scripts/compare_runs.py` | two labels of a result file, setting by setting: the validation MSE first, then the test MSE (`--without` leaves datasets out, `--as_is` takes the Weather runs from before the data rules) |
| `scripts/band_change.py` | the change of the MSE that a run's corrections make, over the frequency bins of the horizon |
| `scripts/compare_latest.py` | the test results against those reported for the latest models (look-back 96) |
| `scripts/shrink_check.py` | the weights of `--dn_shrink` on finished runs, for several `kappa`, without training again |
| `scripts/cycle_check.py` | the anchor alone under the day, the week and the shrunk week of a dataset, on the validation split |
| `scripts/neighbour_check.py` | the neighbours, peak lags and weekly shares of every dataset, before training |
| `scripts/data_check.py` | the defects of the data files: repeated and missing time stamps, NaN, the values -9999 and their effect |
| `scripts/attention_check.py` | the attention of the mixer on every lag bucket on finished runs, without training again |
| `scripts/lead_check.py` | the error of finished runs by lead time, over all variables and over those that a neighbour leads, without training again |
| `scripts/experiments.py` | the experiments of the paper (ablation, sensitivity, robustness, efficiency, analysis, seeds) on a pool of GPUs |
| `scripts/experiment_tables.py` | the tables of those experiments, the efficiency beside the baselines of the paperlib framework |
| `scripts/robustness_check.py` | finished runs on perturbed look-back windows (noise, missing values, outages, delays), without training again |
| `scripts/efficiency.py` | parameters, the time of a training step and of inference, peak GPU memory; `--n_vars` for the scaling |
| `src/model/DLTNet.py` | the model, `Model(configs)` |
| `src/layers/DLTNet_anchor.py` | the anchor: the cycle and the linear map in closed form |
| `src/layers/DLTNet_layers.py` | the transfer: lag kernels, observed and predicted parts |
| `src/layers/DLTNet_mixer.py` | the neighbour mixer (`--dn_backbone mixer`) |
| `src/layers/DLTNet_mamba.py` | the Mamba-2 temporal path (`--dn_backbone mamba`) and the cycles |
| `src/layers/DLT_layers.py` | the neighbour selection (`select_neighbours`) |
| `src/data_provider/data_loader.py` | datasets, splits, scaling and windows |
| `src/exp/exp_forecast.py` | training (joint or two-stage), validation and test |
| `src/utils/losses.py` | the lag-aligned residual loss and the forecast loss (FreDF's; the MSE with `--freq_loss 0`) |
| `src/configs/` | the options of `run.py` |
| `results/results.tsv` | one row per run |
| `results_gpu.tsv`, `results_gpu_v3.tsv` | the GPU runs of the first and the third version |
| `results_gpu_v3b.tsv` | GPU runs of the third version again (`v3`) and of the defaults before the current ones (`fredf`) |
| `results_gpu_v4.tsv` | GPU runs of the current defaults (`v4`; on Weather its last rows are those of `clock`), the daily cycle (`day`), all variables (`global`) and Weather under the data rules (`sentinel`: the first, `clock`: both); of a setting the last row counts |
| `results_gpu_v5.tsv` | GPU runs of the other variants of the ablation (`abl_<letter>`), 52 settings each; of a setting the last row counts |
| `results.zip` | the files of `results/` of 23 December 2026: the GPU runs from the third version on, the curve of `kappa`, the attention, the error by lead time, the sensitivity, the robustness and the efficiency |

## Notes

- **Many variables.** Above 64 variables the transfer takes the neighbours one slot at a time. Its backward pass
  recomputes the gathered sources instead of storing them, which keeps training memory near that of a single copy.
  ECL, Traffic, Solar and PEMS run this way; the results match the direct computation up to float32 rounding.
- **CPU time.** Without the checks inside an epoch, an epoch of the mixer on one CPU thread takes about 30 s on ETTh1,
  4 minutes on Weather at 96 steps and 10 minutes on PEMS08: three to four times the channel-independent base
  (`--dn_backbone ci`). The checks every 50 steps (`--val_steps 50`) add a pass over the validation split each time:
  on ETTm1, with 11,425 validation windows, an epoch takes 170 s instead of 95 s. The Mamba-2 path
  (`--dn_backbone mamba`) costs about three times the mixer on datasets with many variables. Use a GPU for ECL,
  Traffic, Solar and PEMS.
- **The anchor's fit** takes seconds on ETT and a few minutes on the largest datasets. It uses at most 2 million
  training windows times variables; beyond that it takes every n-th window (`MAX_ROWS` in
  `src/layers/DLTNet_anchor.py`).
- **Reproducibility.** Runs on one CPU thread (`--threads 1`) are deterministic: rerunning a setting gives the same
  numbers.
