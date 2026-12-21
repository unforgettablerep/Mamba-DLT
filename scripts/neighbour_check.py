"""The neighbours, their peak lags and the weekly shares of every dataset, as DLTNet fixes them on the training split
before training (nothing is trained here).

    python scripts/neighbour_check.py --out neighbours.tsv            every dataset
    python scripts/neighbour_check.py --dataset PEMS08

For every dataset: the share of the selected pairs in every lag bucket of the mixer (src/layers/DLTNet_mixer.py
lag_buckets: lag 0, 1, 2-3, 4-7, 8-15, 16-31, 32-48 steps), the share with a peak lag above 0, the mean peak lag in
minutes, the mean |CCF| of the selected pairs at their peak lag, and the quartiles and the mean over the variables of
the share b of the weekly deviation that the anchor keeps (src/layers/DLTNet_anchor.py shrunk_cycle). The neighbours
are those of src/layers/DLT_layers.py select_neighbours with the defaults of run.py (k = min(8, C - 1), L = 48, the
last 8000 training steps).

Reads the datasets under --data_dir as run.py does. Prints one line per dataset and, with --out, writes the rows to that
tab-separated file (replacing it). Takes seconds on ETT and a few minutes on Traffic and PEMS07 on one CPU thread.
"""
import argparse
import os
import sys

import numpy as np
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from run import parse_args  # noqa: E402
from src.data_provider.data_loader import DATASETS, MINUTES, load_splits  # noqa: E402
from src.layers.DLT_layers import abs_ccf, diff_standardise, select_neighbours  # noqa: E402
from src.layers.DLTNet_anchor import shrunk_cycle  # noqa: E402
from src.layers.DLTNet_mixer import lag_buckets, n_lag_buckets  # noqa: E402

BUCKETS = ("lag0", "lag1", "lag2_3", "lag4_7", "lag8_15", "lag16_31", "lag32_48")
COLUMNS = ("dataset", "variables", "minutes", "k", "pairs") + BUCKETS + ("nonzero", "lag_minutes", "ccf",
                                                                          "b_q1", "b_median", "b_q3", "b_mean")


def check(dataset, data_dir):
    args = parse_args(["--dataset", dataset, "--data_dir", data_dir])
    tr = load_splits(args)["train"]
    train = np.asarray(tr.values, dtype=np.float64)
    C = train.shape[1]
    k = max(0, min(args.dlt_k, C - 1))
    L = args.dlt_L
    idx, lag = select_neighbours(train, k, L, args.dlt_ccf_len)
    if n_lag_buckets(L) != len(BUCKETS):
        raise SystemExit("--dlt_L {} gives {} lag buckets, this script names {}".format(L, n_lag_buckets(L), len(BUCKETS)))
    share = torch.bincount(lag_buckets(lag).flatten(), minlength=len(BUCKETS)).double() / lag.numel()
    x = diff_standardise(train, args.dlt_ccf_len, "cpu")             # |CCF| of every selected pair at its peak lag
    peak = torch.zeros(idx.shape, dtype=torch.float64)
    for tau in range(L + 1):
        at = lag == tau
        if at.any():
            peak[at] = torch.gather(abs_ccf(x, tau), 1, idx)[at]
    _, b = shrunk_cycle(train, tr.offset, args.cycle_len, args.day_len)
    b = np.full(C, np.nan) if b is None else b
    row = {"dataset": dataset, "variables": C, "minutes": MINUTES[dataset], "k": k, "pairs": int(lag.numel()),
           "nonzero": float((lag > 0).double().mean()), "lag_minutes": float(lag.double().mean()) * MINUTES[dataset],
           "ccf": float(peak.mean()), "b_q1": float(np.percentile(b, 25)), "b_median": float(np.median(b)),
           "b_q3": float(np.percentile(b, 75)), "b_mean": float(b.mean())}
    row.update({name: float(v) for name, v in zip(BUCKETS, share)})
    return row


def main():
    parser = argparse.ArgumentParser(description="the neighbours, peak lags and weekly shares of every dataset")
    parser.add_argument("--dataset", default="all", help="a dataset of src/data_provider/data_loader.py, or all")
    parser.add_argument("--data_dir", default=os.path.join(ROOT, "data"))
    parser.add_argument("--out", default="", help="write the rows to this tab-separated file")
    opts = parser.parse_args()
    names = list(DATASETS) if opts.dataset == "all" else [opts.dataset]
    rows = []
    for name in names:
        row = check(name, opts.data_dir)
        rows.append(row)
        print("{dataset}: {variables} variables, k {k}; peak lag above 0 for {:.0%} of the pairs (mean {lag_minutes:.0f} "
              "minutes), mean |CCF| {ccf:.3f}; weekly share b: median {b_median:.2f}, mean {b_mean:.2f}".format(
                  row["nonzero"], **row), flush=True)
    if opts.out:
        with open(opts.out, "w") as f:
            f.write("\t".join(COLUMNS) + "\n")
            for row in rows:
                f.write("\t".join(str(row[c]) for c in COLUMNS) + "\n")


if __name__ == "__main__":
    main()
