"""The defects of the benchmark files: repeated and missing time stamps, NaN, the missing-value code -9999 and where it
lies, what it does to the training statistics of its variables, and the training windows that hold it. Nothing is
trained; run.py handles the defects by default (--fill_sentinel, --clock_phase; README, The Weather file).

    python scripts/data_check.py                        every dataset, one line each, and the details of its defects
    python scripts/data_check.py --dataset Weather

Reads the files under --data_dir as run.py does (src/data_provider/data_loader.py: the variables in the order of the
model, OT last, and the splits of split_spans with a look-back of --seq_len) and prints; writes nothing. Takes seconds
per dataset and about a minute for all of them.
"""
import argparse
import os
import sys

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from src.data_provider.data_loader import DATASETS, MINUTES, SENTINEL, data_file, read_steps, read_values, split_spans  # noqa: E402

SPLIT_NAMES = ("train", "val", "test")


def columns(path, C):
    """the names of the variables in the order of read_values (OT last)"""
    if not path.endswith(".csv"):
        return [str(c) for c in range(C)]
    head = pd.read_csv(path, nrows=0).columns
    return [c for c in head[1:] if c != "OT"] + (["OT"] if "OT" in head else [])


def split_of(rows, ends):
    """the split of every row: 0 train, 1 val, 2 test (ends: the end row of each)"""
    return np.searchsorted(np.asarray(ends), rows, side="right")


def check(name, data_dir, T):
    path = data_file(name, data_dir)
    _, rule, _, horizons = DATASETS[name]
    values = read_values(path)
    n, C = values.shape
    ends = [b for _, b in split_spans(rule, n, T)]
    names = columns(path, C)
    stamps = pd.to_datetime(pd.read_csv(path, usecols=[0]).iloc[:, 0]) if path.endswith(".csv") else None
    steps = read_steps(path, name, n)
    sentinel = values == SENTINEL
    gaps = np.flatnonzero(np.diff(steps) > 1) + 1                      # the first row after every gap
    repeats = np.flatnonzero(np.diff(steps) == 0) + 1                  # the second row of every repeated stamp
    missing = int((np.diff(steps)[gaps - 1] - 1).sum()) if len(gaps) else 0
    by_split = np.bincount(split_of(np.flatnonzero(sentinel.any(1)), ends), minlength=3)
    print("{}: {} rows x {} variables; NaN {}; -9999 {} ({} rows: {} train, {} val, {} test); {}".format(
        name, n, C, int(np.isnan(values).sum()), int(sentinel.sum()), int(sentinel.any(1).sum()), *by_split,
        "no time stamps" if stamps is None else "time stamps repeated {}, missing {}".format(len(repeats), missing)))
    if stamps is not None and (len(repeats) or len(gaps)):
        print("  stamps from {} to {}, one every {} minutes".format(stamps.iloc[0], stamps.iloc[-1], MINUTES[name]))
        for r in repeats:
            same = np.array_equal(values[r - 1], values[r], equal_nan=True)
            print("  repeated stamp {}: rows {} and {} ({} values), {}".format(
                stamps.iloc[r], r - 1, r, "the same" if same else "different", SPLIT_NAMES[split_of(r, ends)]))
        for r in gaps:
            print("  {} missing stamps between {} and {} (rows {} and {}), {}".format(
                int(steps[r] - steps[r - 1] - 1), stamps.iloc[r - 1], stamps.iloc[r], r - 1, r, SPLIT_NAMES[split_of(r, ends)]))
        lag = steps - np.arange(n)                                         # the clock's steps since the first row minus the row number
        for k, (a, b) in enumerate(zip([0] + ends[:-1], ends)):
            vals, counts = np.unique(lag[a:b], return_counts=True)
            print("  {} rows {}-{} ({} to {}), the steps since the first stamp minus the row number: {}".format(
                SPLIT_NAMES[k], a, b - 1, stamps.iloc[a], stamps.iloc[b - 1],
                ", ".join("{:+d} in {:.1%} of the rows".format(int(v), c / (b - a)) for v, c in zip(vals, counts))))
    if sentinel.any():
        train = values[:ends[0]]
        for c in np.flatnonzero(sentinel.any(0)):
            bad = np.flatnonzero(sentinel[:, c])
            clean = train[train[:, c] != SENTINEL, c]
            mu, sd, mu0, sd0 = train[:, c].mean(), train[:, c].std(), clean.mean(), clean.std()
            at = list(stamps.iloc[bad]) if stamps is not None else list(bad)
            where = "at {}".format(at[0]) if len(bad) == 1 else "from {} to {}".format(at[0], at[-1])
            print("  {}: {} {} {}; training mean {:.3f} and std {:.3f}, without them {:.3f} and {:.3f} (std x{:.1f}): -9999 lies at "
                  "{:.2f} standard units, and an error of the variable weighs 1/{:.3g} of its weight without them".format(
                      names[c], len(bad), "value -9999" if len(bad) == 1 else "values -9999", where, mu, sd, mu0, sd0, sd / sd0,
                      (SENTINEL - mu) / sd, (sd / sd0) ** 2))
        bad_row = np.concatenate([[0], np.cumsum(sentinel[:ends[0]].any(1))])
        for H in horizons:
            s = np.arange(ends[0] - T - H + 1)
            in_x, in_y = bad_row[s + T] > bad_row[s], bad_row[s + T + H] > bad_row[s + T]
            print("  training windows of T {} and H {}: {}, with -9999 in the window {} ({:.1%}), in the horizon {} ({:.1%}), "
                  "in either {} ({:.1%})".format(T, H, len(s), int(in_x.sum()), in_x.mean(), int(in_y.sum()), in_y.mean(),
                                                  int((in_x | in_y).sum()), (in_x | in_y).mean()))


def main():
    parser = argparse.ArgumentParser(description="the defects of the benchmark files")
    parser.add_argument("--dataset", default="all", help="a dataset of src/data_provider/data_loader.py, or all")
    parser.add_argument("--data_dir", default=os.path.join(ROOT, "data"))
    parser.add_argument("--seq_len", type=int, default=96, help="look-back of the windows")
    args = parser.parse_args()
    for name in list(DATASETS) if args.dataset == "all" else [args.dataset]:
        check(name, args.data_dir, args.seq_len)


if __name__ == "__main__":
    main()
