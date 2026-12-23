"""The error of finished runs by lead time, without training again: where do the neighbours and their lags help?

    python scripts/lead_check.py --file results/results_gpu_v4.tsv --des v4 --device cuda --out results/leads.tsv
    python scripts/lead_check.py --file results/results_gpu_v5.tsv --des abl_p --device cuda --out results/leads.tsv
    python scripts/lead_check.py --file results/results_gpu_v5.tsv --des abl_f --dataset PEMS03 PEMS08 --splits val

When a variable follows a neighbour by d steps, the moves of the neighbour that matter have been observed up to the lead
time d and have to be forecast beyond it. So the lags can help at short lead times only, and an MSE over the whole
horizon hides it. This script reads the result rows of the label --des (the last row of every setting), rebuilds every
run from the arguments in its row, loads its best checkpoint (as scripts/shrink_check.py does) and gives the MSE of the
validation and of the test split in bands of the lead time h (BANDS), over

- mse: all variables;
- mse_led: the variables with a leader at that lead, a neighbour whose peak lag is at least h, so that its move that
  matters lies in the look-back window; led is their share of the errors of the band;
- mse_rest: the other variables.

The neighbours and peak lags are those of the configuration (the lagged correlations of the training split) for every
label, also for a variant that does not use them, so that all labels are compared on the same errors. A run whose
checkpoint is missing is named and left out. Prints a line per setting and split and, with --out, appends one row per
setting, split and band to that tab-separated file, and skips the settings whose run it holds already (test_mse is the
test MSE of the run in its result row). `python scripts/experiment_tables.py leads` compares the labels.
"""
import argparse
import os
import sys
import time

import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "scripts"))

from attention_check import run_args  # noqa: E402
from shrink_check import finished  # noqa: E402
from src.data_provider.data_loader import make_loader  # noqa: E402
from src.exp.exp_forecast import Experiment, checkpoint_name  # noqa: E402
from src.layers.DLT_layers import select_neighbours  # noqa: E402
from src.utils.results import code_version, read_rows, same_run, write_result  # noqa: E402

BANDS = ((1, 1), (2, 2), (3, 3), (4, 6), (7, 12), (13, 24), (25, 48), (49, 96), (97, 192), (193, 336), (337, 720))    # first, last lead
SPLITS = ("val", "test")
COLUMNS = ("time", "label", "dataset", "seq_len", "pred_len", "split", "first", "last", "mse", "led", "mse_led", "mse_rest", "test_mse", "code")


def bands(pred_len):
    return [(a, min(b, pred_len)) for a, b in BANDS if a <= pred_len]


def largest_lags(exp):
    """[C]: the largest peak lag among the neighbours of every variable, those of the configuration"""
    args = exp.args
    k = max(1, min(args.dlt_k, args.enc_in - 1))
    _, lag = select_neighbours(exp.data["train"].values, k, args.dlt_L, args.dlt_ccf_len, mode="ccf", seed=args.seed)
    return lag.max(dim=1).values.cpu()


@torch.no_grad()
def squared_errors(exp, split, batch):
    """[H, C]: the mean squared error of every lead and variable over the windows of a split"""
    total, count = 0, 0
    for x, y, m, s in make_loader(exp.data[split], batch, False, 0):
        out = exp.model(x.to(exp.device), m.to(exp.device), None, None, start=s.to(exp.device))
        total = total + ((out - y.to(exp.device)) ** 2).sum(dim=0).double().cpu()
        count += len(x)
    return total / count


def summary(se, lags):
    """[(first, last, mse, led, mse_led, mse_rest)] over the bands of the lead, from the errors se [H, C]"""
    leads = torch.arange(1, se.shape[0] + 1)
    led = leads[:, None] <= lags[None, :]                              # [H, C]: a leader of the variable is observed at that lead
    out = []
    for a, b in bands(se.shape[0]):
        e, w = se[a - 1:b], led[a - 1:b]
        n = int(w.sum())
        out.append((a, b, float(e.mean()), n / w.numel(), float(e[w].mean()) if n else None, float(e[~w].mean()) if n < w.numel() else None))
    return out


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
    parser.add_argument("--file", default=os.path.join(ROOT, "results", "results.tsv"))
    parser.add_argument("--des", required=True, help="label of the runs (fnmatch pattern)")
    parser.add_argument("--dataset", nargs="+", default=None, help="only these datasets")
    parser.add_argument("--splits", nargs="+", default=list(SPLITS), choices=SPLITS)
    parser.add_argument("--checkpoints", default="", help="directory of the checkpoints (default: the runs' own)")
    parser.add_argument("--data_dir", default="", help="directory of the data (default: the runs' own)")
    parser.add_argument("--device", default="auto")
    parser.add_argument("--batch", type=int, default=64)
    parser.add_argument("--out", default="", help="TSV that gets the rows (appended)")
    opts = parser.parse_args()
    code = code_version(ROOT)
    rows = finished(opts.file, opts.des)
    if opts.dataset:
        rows = {k: v for k, v in rows.items() if k[0] in opts.dataset}
    if not rows:
        raise SystemExit("no rows with --des '{}' in {}".format(opts.des, opts.file))
    done = scored(opts.out, rows, opts.splits) if opts.out else set()
    missing, lags = [], {}
    for key in sorted(rows):
        row = rows[key]
        splits = [s for s in opts.splits if (row["des"],) + key + (s,) not in done]
        if not splits:
            continue
        args = run_args(row, opts)
        path = os.path.join(args.checkpoints, checkpoint_name(args))
        if not os.path.exists(path):
            missing.append("{} {} {}".format(row["des"], *key))
            continue
        exp = Experiment(args)
        exp.model.load_state_dict(torch.load(path, map_location=exp.device))
        exp.model.eval()
        if key[0] not in lags:
            lags[key[0]] = largest_lags(exp)
        for split in splits:
            table = summary(squared_errors(exp, split, opts.batch), lags[key[0]])
            print("{} {} {} {}: ".format(row["des"], *key, split) + ", ".join(
                "{} {:.4f}".format(a if a == b else "{}-{}".format(a, b), mse) for a, b, mse, *_ in table), flush=True)
            if opts.out:
                stamp = time.strftime("%Y-%m-%d %H:%M:%S")
                for a, b, mse, led, mse_led, mse_rest in table:
                    write_result(opts.out, {"time": stamp, "label": row["des"], "dataset": key[0], "seq_len": args.seq_len, "pred_len": key[1],
                                            "split": split, "first": a, "last": b, "mse": mse, "led": led, "mse_led": mse_led,
                                            "mse_rest": mse_rest, "test_mse": row["mse"], "code": code}, COLUMNS)
    if missing:
        print("no checkpoint, left out: " + ", ".join(missing))


if __name__ == "__main__":
    main()
