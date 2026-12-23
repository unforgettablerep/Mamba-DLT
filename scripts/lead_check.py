"""The error of finished runs by lead time, without training again: at which lead times do the neighbours help?

    python scripts/lead_check.py --file results/v6/main.tsv --des v6 --device cuda --out results/v6/leads.tsv
    python scripts/lead_check.py --file results/v6/ablation.tsv --des no_neighbours --device cuda --out results/v6/leads.tsv
    python scripts/lead_check.py --file results/v6/ablation.tsv --des no_mixer --dataset PEMS03 PEMS08 --splits val

Reads the result rows of the label --des (the last row of every setting), rebuilds every run from the arguments in its
row, loads its best checkpoint (src/exp/finished.py) and gives the MSE of the validation and of the test split in bands
of the lead time h (BANDS). A run whose checkpoint is missing is named and left out. Prints a line per setting and split
and, with --out, appends one row per setting, split and band to that tab-separated file, and skips the settings whose
run it holds already (test_mse is the test MSE of the run in its result row). `python scripts/experiment_tables.py leads`
compares the labels.
"""
import argparse
import os
import sys
import time

import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from src.data_provider.data_loader import make_loader  # noqa: E402
from src.exp.finished import add_run_options, checkpoint_path, chosen_runs, load_run, run_args  # noqa: E402
from src.utils.results import LABEL, code_version, read_rows, same_run, write_result  # noqa: E402

BANDS = ((1, 1), (2, 2), (3, 3), (4, 6), (7, 12), (13, 24), (25, 48), (49, 96), (97, 192), (193, 336), (337, 720))    # first, last lead
SPLITS = ("val", "test")
COLUMNS = ("time", "label", "dataset", "seq_len", "pred_len", "split", "first", "last", "mse", "test_mse", "code")


def bands(pred_len):
    return [(a, min(b, pred_len)) for a, b in BANDS if a <= pred_len]


@torch.no_grad()
def lead_mse(exp, split, batch):
    """[H]: the mean squared error of every lead time over the windows and variables of a split"""
    total, count = 0, 0
    for x, y, m, s in make_loader(exp.data[split], batch, False, 0):
        out = exp.model(x.to(exp.device), m.to(exp.device), None, None, start=s.to(exp.device))
        total = total + ((out - y.to(exp.device)) ** 2).mean(dim=2).sum(dim=0).double().cpu()
        count += len(x)
    return total / count


def scored(path, runs, splits):
    """{(label, dataset, pred_len, split)} of the rows at path that score the runs ({(dataset, pred_len): result row})"""
    out = set()
    for r in read_rows(path):
        run = runs.get((r["dataset"], int(r["pred_len"])))
        if run and r["label"] == run["des"] and r["split"] in splits and same_run(r["test_mse"], run["mse"]):
            out.add((r["label"], r["dataset"], int(r["pred_len"]), r["split"]))
    return out


def main():
    parser = argparse.ArgumentParser(description="the error of finished runs by lead time")
    add_run_options(parser, os.path.join(ROOT, "results", LABEL, "main.tsv"))
    parser.add_argument("--splits", nargs="+", default=list(SPLITS), choices=SPLITS)
    parser.add_argument("--out", default="", help="TSV that gets the rows (appended)")
    opts = parser.parse_args()
    code = code_version(ROOT)
    rows = chosen_runs(opts)
    done = scored(opts.out, rows, opts.splits) if opts.out else set()
    missing = []
    for key in sorted(rows):
        row = rows[key]
        splits = [s for s in opts.splits if (row["des"],) + key + (s,) not in done]
        if not splits:
            continue
        args = run_args(row, opts)
        if not os.path.exists(checkpoint_path(args)):
            missing.append("{} {} {}".format(row["des"], *key))
            continue
        exp = load_run(args)
        for split in splits:
            se = lead_mse(exp, split, opts.batch)
            table = [(a, b, float(se[a - 1:b].mean())) for a, b in bands(len(se))]
            print("{} {} {} {}: ".format(row["des"], *key, split) + ", ".join(
                "{} {:.4f}".format(a if a == b else "{}-{}".format(a, b), mse) for a, b, mse in table), flush=True)
            if opts.out:
                stamp = time.strftime("%Y-%m-%d %H:%M:%S")
                for a, b, mse in table:
                    write_result(opts.out, {"time": stamp, "label": row["des"], "dataset": key[0], "seq_len": args.seq_len, "pred_len": key[1],
                                            "split": split, "first": a, "last": b, "mse": mse, "test_mse": row["mse"], "code": code}, COLUMNS)
    if missing:
        print("no checkpoint, left out: " + ", ".join(missing))


if __name__ == "__main__":
    main()
