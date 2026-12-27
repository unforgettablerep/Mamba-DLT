"""The neighbours and the weekly shares of every dataset, as CloCo fixes them on the training split before training
(nothing is trained here).

    python scripts/neighbour_check.py --out neighbours.tsv            every dataset
    python scripts/neighbour_check.py --dataset PEMS08
    python scripts/neighbour_check.py --neighbours diff               the other rule of --dn_neighbours

For every dataset: how closely the variables move together, by the measure that chooses the neighbours, the absolute
correlation inside the look-back windows (src/layers/neighbours.py; k = min(8, C - 1), the last 8000 training
steps): its mean over the variables for the closest neighbour (corr_first), for the k-th (corr_last), for all k
(corr_mean) and for all other variables (corr_all; what k variables drawn at random would have on average); the share of
the neighbours that are copies (copies): the first differences have a correlation above COPY with those of the variable
itself or of a closer neighbour, so that they tell nothing new (the PEMS files hold sensors with the same series); the
number of variables that repeat one week (repeats): without its plain weekly cycle, less than REPEAT of the standard
deviation of the training split is left (PEMS sensors that were filled in, not measured), and their share among the
neighbours of the other variables (repeats_chosen); and the quartiles and the mean over the variables of the share b of the
weekly deviation that the cycle keeps (src/layers/closed_form.py shrunk_cycle).

Reads the datasets under --data_dir as run.py does. Prints one line per dataset and, with --out, writes the rows to that
tab-separated file (replacing it). Takes seconds per dataset, and up to a minute on Traffic and PEMS07.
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
from src.layers.closed_form import cycle_means, residual, shrunk_cycle  # noqa: E402
from src.layers.neighbours import closeness, select_neighbours  # noqa: E402

COPY = 0.9999                                                          # |correlation| of the differences above which two variables count as copies
REPEAT = 0.02                                                          # the standard deviation left without the weekly cycle (1 with it) below which a variable repeats one week
COLUMNS = ("dataset", "variables", "minutes", "k", "corr_first", "corr_last", "corr_mean", "corr_all", "copies", "repeats", "repeats_chosen",
           "b_q1", "b_median", "b_q3", "b_mean")


def copies(corr, idx):
    """the share of the neighbours idx [C, k], the closest first, that are copies of the variable or of a closer neighbour"""
    own = torch.arange(len(idx), device=idx.device)[:, None]
    group = torch.cat([own, idx], dim=1)                               # [C, 1 + k]: the variable, then its neighbours
    pairs = corr[group[:, :, None], group[:, None, :]] > COPY           # [C, 1 + k, 1 + k]
    return float(torch.tril(pairs, diagonal=-1).any(2)[:, 1:].double().mean())


def check(dataset, data_dir, mode):
    args = parse_args(["--dataset", dataset, "--data_dir", data_dir])
    tr = load_splits(args)["train"]
    train = np.asarray(tr.values, dtype=np.float64)
    C = train.shape[1]
    k = max(0, min(args.dn_k, C - 1))
    cycle, b = shrunk_cycle(train, tr.steps, args.cycle_len, args.day_len)
    rule = dict(max_len=args.dn_corr_len, seq_len=args.seq_len, cycle=cycle, steps=tr.steps)
    corr, idx = closeness(train, mode, **rule), select_neighbours(train, k, mode, **rule)
    chosen = torch.gather(corr, 1, idx)                                # [C, k], the closest first
    repeats = residual(train, tr.steps, cycle_means(train, tr.steps, args.cycle_len)).std(0) < REPEAT
    b = np.full(C, np.nan) if b is None else b
    return {"dataset": dataset, "variables": C, "minutes": MINUTES[dataset], "k": k,
            "corr_first": float(chosen[:, 0].mean()), "corr_last": float(chosen[:, -1].mean()), "corr_mean": float(chosen.mean()),
            "corr_all": float((corr.sum() - corr.diagonal().sum()) / (C * (C - 1))), "copies": copies(closeness(train, "diff", args.dn_corr_len), idx),
            "repeats": int(repeats.sum()), "repeats_chosen": float(repeats[idx.numpy()][~repeats].mean()),
            "b_q1": float(np.percentile(b, 25)), "b_median": float(np.median(b)), "b_q3": float(np.percentile(b, 75)), "b_mean": float(b.mean())}


def main():
    parser = argparse.ArgumentParser(description="the neighbours and the weekly shares of every dataset")
    parser.add_argument("--dataset", default="all", help="a dataset of src/data_provider/data_loader.py, or all")
    parser.add_argument("--neighbours", default="window", choices=("window", "diff"), help="the rule of --dn_neighbours that chooses them")
    parser.add_argument("--data_dir", default=os.path.join(ROOT, "data"))
    parser.add_argument("--out", default="", help="write the rows to this tab-separated file")
    opts = parser.parse_args()
    names = list(DATASETS) if opts.dataset == "all" else [opts.dataset]
    rows = []
    for name in names:
        row = check(name, opts.data_dir, opts.neighbours)
        rows.append(row)
        print("{dataset}: {variables} variables, k {k}; |correlation|: closest neighbour {corr_first:.3f}, k-th {corr_last:.3f}, "
              "mean {corr_mean:.3f}, all other variables {corr_all:.3f}; copies among the neighbours {copies:.1%}; {repeats} variables repeat one week, "
              "{repeats_chosen:.1%} of the neighbours of the others; weekly share b: median {b_median:.2f}, mean {b_mean:.2f}".format(**row), flush=True)
    if opts.out:
        with open(opts.out, "w") as f:
            f.write("\t".join(COLUMNS) + "\n")
            for row in rows:
                f.write("\t".join(str(row[c]) for c in COLUMNS) + "\n")


if __name__ == "__main__":
    main()
