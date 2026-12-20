"""The anchor alone (src/layers/DLTNet_anchor.py: the cycle and the linear map in closed form, no training) under three
cycles of a dataset, by its MSE on the validation split (standardised scale): the day, the week, and the week shrunk
toward the day, which the model uses (shrunk_cycle). With it, the median over the variables of the share of the weekly
deviation that is kept.

    python scripts/cycle_check.py --dataset PEMS08 --pred_len 12 96
    python scripts/cycle_check.py --dataset all --out cycles.tsv     every dataset, at its shortest and longest horizon

Reads the datasets under --data_dir as run.py does; prints one line per setting and, with --out, appends it to that
tab-separated file. Takes seconds per setting on ETT and up to a few minutes on Traffic.
"""
import argparse
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from run import parse_args
from src.data_provider.data_loader import DATASETS, load_splits
from src.layers.DLTNet_anchor import cycle_means, fit, mse, residual, shrunk_cycle, stride_for

COLUMNS = ("dataset", "pred_len", "day_len", "cycle_len", "day", "week", "shrunk", "share")


def validation_mse(train, val, train_offset, val_offset, T, H, cycle):
    """the validation MSE of the anchor's linear map, fitted on the training split without this cycle"""
    r = residual(train, train_offset, cycle)
    weights = fit(r, T, H, True, stride_for(len(r), r.shape[1], T, H))
    rv = residual(val, val_offset, cycle)
    return mse(rv, T, H, True, weights, stride_for(len(rv), rv.shape[1], T, H))


def check(dataset, pred_len, data_dir):
    args = parse_args(["--dataset", dataset, "--pred_len", str(pred_len), "--data_dir", data_dir])
    splits = load_splits(args)
    tr, va = splits["train"], splits["val"]
    train, val = np.asarray(tr.values, dtype=np.float64), np.asarray(va.values, dtype=np.float64)
    D, W = args.day_len, args.cycle_len
    shrunk, share = shrunk_cycle(train, tr.offset, W, D)
    cycles = {"day": cycle_means(train, tr.offset, D) if D > 1 else None, "week": cycle_means(train, tr.offset, W), "shrunk": shrunk}
    row = {"dataset": dataset, "pred_len": pred_len, "day_len": D, "cycle_len": W}
    for name, cycle in cycles.items():
        row[name] = validation_mse(train, val, tr.offset, va.offset, args.seq_len, pred_len, cycle)
    row["share"] = float(np.median(share)) if share is not None else float("nan")
    return row


def main():
    parser = argparse.ArgumentParser(description="the anchor under the day, the week and the shrunk week")
    parser.add_argument("--dataset", default="all", help="a dataset of src/data_provider/data_loader.py, or all")
    parser.add_argument("--pred_len", type=int, nargs="*", default=[], help="horizons (default: the shortest and longest)")
    parser.add_argument("--data_dir", default=os.path.join(ROOT, "data"))
    parser.add_argument("--out", default="", help="append the rows to this tab-separated file")
    args = parser.parse_args()
    names = list(DATASETS) if args.dataset == "all" else [args.dataset]
    for name in names:
        horizons = DATASETS[name][3]
        for H in args.pred_len or (horizons[0], horizons[-1]):
            row = check(name, H, args.data_dir)
            print("{dataset} {pred_len}: day {day:.4f}, week {week:.4f}, shrunk week {shrunk:.4f} ({:+.2f}% against the day; "
                  "share of the week kept {share:.2f})".format(100 * (row["shrunk"] / row["day"] - 1), **row), flush=True)
            if args.out:
                new = not os.path.exists(args.out)
                with open(args.out, "a") as f:
                    if new:
                        f.write("\t".join(COLUMNS) + "\n")
                    f.write("\t".join(str(row[c]) for c in COLUMNS) + "\n")


if __name__ == "__main__":
    main()
