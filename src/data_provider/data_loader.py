"""Benchmark datasets of run.py: reading, splits, standardisation and forecast windows.

The files sit under --data_dir in the layout of Time-Series-Library (scripts/download_data.sh fetches them; a file
directly in --data_dir is found too). The protocol is that of the iTransformer and S-Mamba loaders. Splits by rows:
ETT 12 / 4 / 4 months; Weather, ECL, Traffic, Exchange and Solar 7:1:2; PEMS 6:2:2. The validation and test splits
start seq_len rows early, the look-back of their first window, except on PEMS, whose windows lie inside each split.
Every variable is standardised with the mean and standard deviation of the training split, and the metrics are
reported on that scale. The files with time stamps (ETT, Weather, ECL, Traffic, Exchange) also give the time marks of
the iTransformer and S-Mamba code (timeF features at their default frequency h: hour of day, day of week, day of month,
day of year, each scaled to [-0.5, 0.5]); Solar and PEMS have none, as there. The cycle of every dataset is one week
of steps (cycle_steps), shrunk toward one day (day_steps) by the model (src/layers/closed_form.py), or with --cycle_week 0
one day: the same rule everywhere. Two rules, on by default, handle the defects of the Weather file and change no other
file: the values -9999 are missing values (--fill_sentinel), and the phase of a row comes from its time stamp
(--clock_phase).
"""
import os
import warnings

import numpy as np
import pandas as pd
import torch
from sklearn.preprocessing import StandardScaler
from torch.utils.data import DataLoader, Dataset

LONG = (96, 192, 336, 720)
SHORT = (12, 24, 48, 96)
SPLITS = ("train", "val", "test")

# name: (file under the data directory, split rule, (rows, variables) of the published file, horizons of the benchmark)
DATASETS = {
    "ETTh1": ("ETT-small/ETTh1.csv", "ETT_hour", (17420, 7), LONG),
    "ETTh2": ("ETT-small/ETTh2.csv", "ETT_hour", (17420, 7), LONG),
    "ETTm1": ("ETT-small/ETTm1.csv", "ETT_minute", (69680, 7), LONG),
    "ETTm2": ("ETT-small/ETTm2.csv", "ETT_minute", (69680, 7), LONG),
    "Weather": ("weather/weather.csv", "ratio_712", (52696, 21), LONG),
    "ECL": ("electricity/electricity.csv", "ratio_712", (26304, 321), LONG),
    "Traffic": ("traffic/traffic.csv", "ratio_712", (17544, 862), LONG),
    "Exchange": ("exchange_rate/exchange_rate.csv", "ratio_712", (7588, 8), LONG),
    "Solar": ("Solar/solar_AL.txt", "ratio_712", (52560, 137), LONG),
    "PEMS03": ("PEMS/PEMS03.npz", "ratio_622", (26208, 358), SHORT),
    "PEMS04": ("PEMS/PEMS04.npz", "ratio_622", (16992, 307), SHORT),
    "PEMS07": ("PEMS/PEMS07.npz", "ratio_622", (28224, 883), SHORT),
    "PEMS08": ("PEMS/PEMS08.npz", "ratio_622", (17856, 170), SHORT),
}


SENTINEL = -9999.0             # the missing-value code of the Weather file (--fill_sentinel); no other benchmark file holds it
RULED = ("Weather",)           # the files that the two data rules change (scripts/data_check.py finds no defect in the others)

# minutes between two steps of every dataset (a property of its file)
MINUTES = {"ETTh1": 60, "ETTh2": 60, "ETTm1": 15, "ETTm2": 15, "Weather": 10, "ECL": 60, "Traffic": 60, "Exchange": 1440,
           "Solar": 10, "PEMS03": 5, "PEMS04": 5, "PEMS07": 5, "PEMS08": 5}


def day_steps(dataset):
    """the steps of one day of a dataset (1 on daily data)"""
    return max(1, 1440 // MINUTES[dataset])


def cycle_steps(dataset, week=True):
    """the cycle of a dataset, the same rule on every dataset: one week, in steps, which the model shrinks toward one day
    (src/layers/closed_form.py shrunk_cycle); week False: one day"""
    return 7 * day_steps(dataset) if week else day_steps(dataset)


def data_file(name, data_dir):
    rel = DATASETS[name][0]
    for path in (os.path.join(data_dir, rel), os.path.join(data_dir, os.path.basename(rel))):
        if os.path.exists(path):
            return path
    raise FileNotFoundError("{}: {} is not under {} (bash scripts/download_data.sh fetches it)".format(name, rel, data_dir))


def read_values(path):
    """[rows, variables] float64 of a data file: a CSV with the date first (the target OT moved last, as the loaders of
    Time-Series-Library do), the Solar text file, or a PEMS .npz (key data; feature 0, the traffic flow)"""
    if path.endswith(".npz"):
        data = np.load(path, allow_pickle=False)["data"]
        return (data[:, :, 0] if data.ndim == 3 else data).astype(np.float64)
    if path.endswith(".txt"):
        return pd.read_csv(path, header=None).values.astype(np.float64)
    df = pd.read_csv(path)
    cols = [c for c in df.columns[1:] if c != "OT"] + (["OT"] if "OT" in df.columns else [])
    return df[cols].values.astype(np.float64)


def read_marks(path):
    """time marks [rows, 4] float32 of a CSV file (its first column, the date): hour of day, day of week, day of month,
    day of year, each scaled to [-0.5, 0.5] (timeF features of frequency h); [rows, 0] for files without time stamps"""
    if not path.endswith(".csv"):
        rows = len(np.load(path, allow_pickle=False)["data"]) if path.endswith(".npz") else len(pd.read_csv(path, header=None))
        return np.zeros((rows, 0), dtype=np.float32)
    d = pd.DatetimeIndex(pd.to_datetime(pd.read_csv(path, usecols=[0]).iloc[:, 0]))
    marks = [d.hour / 23.0 - 0.5, d.dayofweek / 6.0 - 0.5, (d.day - 1) / 30.0 - 0.5, (d.dayofyear - 1) / 365.0 - 0.5]
    return np.stack([np.asarray(m, dtype=np.float64) for m in marks], axis=1).astype(np.float32)


def read_steps(path, dataset, rows):
    """the step of each of the rows since the first, from its time stamp (--clock_phase): its row number, but in a file
    whose stamps miss or repeat some (Weather lacks 9 and repeats 1); the row numbers in a file without time stamps"""
    if not path.endswith(".csv"):
        return np.arange(rows)
    d = pd.to_datetime(pd.read_csv(path, usecols=[0]).iloc[:, 0])
    return np.round((d - d.iloc[0]) / pd.Timedelta(minutes=MINUTES[dataset])).astype(np.int64).values


def split_spans(rule, n, seq_len):
    """[(first row, end row)] of the training, validation and test splits"""
    if rule in ("ETT_hour", "ETT_minute"):
        month = 30 * 24 * (4 if rule == "ETT_minute" else 1)
        ends = [12 * month, 16 * month, 20 * month]
    elif rule == "ratio_712":
        ends = [int(n * 0.7), n - int(n * 0.2), n]
    elif rule == "ratio_622":                          # PEMS: the windows of every split lie inside it
        ends = [int(0.6 * n), int(0.8 * n), n]
        return [(0, ends[0]), (ends[0], ends[1]), (ends[1], ends[2])]
    else:
        raise ValueError("unknown split rule {}".format(rule))
    return [(0, ends[0]), (ends[0] - seq_len, ends[1]), (ends[1] - seq_len, ends[2])]


def fill_missing(values, train_end, note="WARNING: {} missing values filled from earlier rows"):
    """Missing values (NaN; the benchmark files have none) from earlier rows only: the last observation before them, and
    before the first observation of a variable its mean over the training rows; prints note with their number"""
    missing = np.isnan(values)
    if not missing.any():
        return values
    filled = pd.DataFrame(values).ffill().to_numpy(copy=True)           # a copy: pandas may hand out a read-only view
    lead = np.isnan(filled)
    if lead.any():
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            mean = np.nan_to_num(np.nanmean(values[:train_end], axis=0), nan=0.0)
        filled = np.where(lead, mean[None, :], filled)
    print(note.format(int(missing.sum())))
    return filled


class Windows(Dataset):
    """The forecast windows of one split: x the seq_len steps before a forecast, y its pred_len steps ([steps, variables]),
    m the time marks of the seq_len steps ([steps, marks]; no columns without time stamps), s the step of the first step
    of x since the start of the series, its phase in the cycle of the dataset: the steps since the first time stamp
    (steps, from --clock_phase), or without steps its row (offset + i)."""

    def __init__(self, values, seq_len, pred_len, marks=None, offset=0, steps=None):
        self.values = values                                   # float64 [rows, variables], standardised
        self.data = torch.from_numpy(values.astype(np.float32))
        self.marks = torch.from_numpy(marks if marks is not None else np.zeros((len(values), 0), dtype=np.float32))
        self.seq_len, self.pred_len, self.offset = seq_len, pred_len, offset
        self.steps = np.asarray(steps) if steps is not None else offset + np.arange(len(values))

    def __len__(self):
        return max(0, len(self.values) - self.seq_len - self.pred_len + 1)

    def __getitem__(self, i):
        j = i + self.seq_len
        return self.data[i:j], self.data[j:j + self.pred_len], self.marks[i:j], int(self.steps[i])


def load_splits(args):
    """{split: Windows} of args.dataset (with --n_vars N > 0, its first N variables); sets args.enc_in, the number of
    variables, args.cycle_len, the steps of the cycle, and args.day_len, those of a day. With --fill_sentinel the values
    -9999 are missing values, filled after the standardisation, whose statistics stay those of the benchmark; with
    --clock_phase the phase of a row in the cycle comes from its time stamp."""
    path = data_file(args.dataset, args.data_dir)
    _, rule, shape, _ = DATASETS[args.dataset]
    values = read_values(path)
    marks = read_marks(path)
    if values.shape != shape:
        print("WARNING: {} has {} rows x {} variables, the published file {} x {}".format(path, *values.shape, *shape))
    if getattr(args, "n_vars", 0) > 0:                                 # --n_vars N: the first N variables only
        values = values[:, :args.n_vars]
    spans = split_spans(rule, len(values), args.seq_len)
    values = fill_missing(values, spans[0][1])
    scaled = StandardScaler().fit(values[:spans[0][1]]).transform(values)
    sentinel = values == SENTINEL
    if getattr(args, "fill_sentinel", 1) and sentinel.any():           # the statistics above keep them: the benchmark's scale
        scaled = fill_missing(np.where(sentinel, np.nan, scaled), spans[0][1], "{} values -9999 filled from earlier rows (--fill_sentinel 1)")
    steps = read_steps(path, args.dataset, len(values)) if getattr(args, "clock_phase", 1) else np.arange(len(values))
    args.enc_in = values.shape[1]
    week = bool(getattr(args, "cycle_week", 1))
    args.cycle_len = getattr(args, "cycle_len", 0) or cycle_steps(args.dataset, week)   # --cycle_len rebuilds a run made before
    args.day_len = day_steps(args.dataset)
    splits = {name: Windows(scaled[a:b], args.seq_len, args.pred_len, marks[a:b], a, steps[a:b]) for name, (a, b) in zip(SPLITS, spans)}
    print("{}: {} variables, {} time marks; windows: {}".format(args.dataset, args.enc_in, marks.shape[1],
                                                                ", ".join("{} {}".format(s, len(d)) for s, d in splits.items())))
    return splits


def make_loader(dataset, batch_size, train, num_workers=0):
    """training: shuffled, the last incomplete batch dropped; validation and test: every window, in order"""
    return DataLoader(dataset, batch_size=batch_size, shuffle=train, drop_last=train, num_workers=num_workers)
