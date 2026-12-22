"""The lead-time weights of --dn_shrink on finished runs, without training again.

    python scripts/shrink_check.py --file results_gpu_v3b.tsv --des fredf
    python scripts/shrink_check.py --file results_gpu_v3b.tsv --des fredf --kappa 5 10 20 --device cuda
    python scripts/shrink_check.py --file dev.tsv --des 'q8_*' --checkpoints dev/ckpt     a label pattern (fnmatch)
    python scripts/shrink_check.py --file results/results_gpu_v4.tsv --des v4 --kappa 5 10 15 20 30 50 --out results/kappa_v4.tsv
    python scripts/shrink_check.py --file results/results_gpu_v4.tsv --des v4 --dataset Weather     only these datasets

Reads the result rows of the label --des (the last row of every setting), rebuilds every run from the arguments in its
row, loads its best checkpoint (from the run's --checkpoints, or from --checkpoints) and scores it on the validation and
the test split without the weights and with the weights of every --kappa: the corrections (the forecast minus the
anchor's) times n / (n + kappa) at lead h, n = training rows / h. The weights act in validation and test only, so the
training of a run is the same with and without them; a run with them picks its checkpoint on the weighted validation
MSE, which can only lower that MSE further than shown here. Prints the MSE without the weights and the change with each
kappa for every setting, then the mean changes (the validation decides). With --out it also appends one row per setting
and kappa (0: without the weights) to that tab-separated file: the curve of kappa, and at kappa 0 the ablation without the
lead-time shrinkage on the same checkpoints.
"""
import argparse
import csv
import fnmatch
import os
import sys
import time

import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from run import parse_args  # noqa: E402
from src.data_provider.data_loader import make_loader  # noqa: E402
from src.exp.exp_forecast import Experiment, checkpoint_name  # noqa: E402
from src.utils.results import code_version, stored_args, write_result  # noqa: E402

COLUMNS = ("time", "label", "dataset", "seq_len", "pred_len", "kappa", "val_mse", "test_mse", "code")


def finished(path, pattern):
    """{(dataset, pred_len): row} of the rows whose label matches the pattern, the last one per setting"""
    out = {}
    with open(path, newline="") as f:
        for row in csv.DictReader(f, delimiter="\t"):
            if fnmatch.fnmatchcase(row.get("des", ""), pattern):
                out[(row["dataset"], int(row["pred_len"]))] = row
    return out


def run_args(row, opts):
    """the arguments of a finished run, from its result row (options of run.py only), on --device"""
    known = vars(parse_args(["--dataset", row["dataset"]]))
    argv = []
    for key, value in stored_args(row).items():
        if key in known and value is not None:
            argv += ["--" + key, str(int(value) if isinstance(value, bool) else value)]
    args = parse_args(argv)
    if args.dn_anchor != "probe":
        raise SystemExit("{} {}: --dn_shrink needs --dn_anchor probe".format(row["dataset"], row["pred_len"]))
    args.device = opts.device
    args.checkpoints = opts.checkpoints or args.checkpoints
    args.data_dir = opts.data_dir or args.data_dir
    return args


@torch.no_grad()
def score(model, data, kappas, device, batch):
    """MSE of the split for every kappa (0: without the weights)"""
    se, count = dict.fromkeys(kappas, 0.0), 0
    for x, y, m, s in make_loader(data, batch, False, 0):
        x, y, m, s = x.to(device), y.to(device), m.to(device), s.to(device)
        for kappa in kappas:
            model.shrink = kappa
            se[kappa] += float(((model(x, m, None, None, start=s) - y) ** 2).sum())
        count += y.numel()
    return {kappa: v / count for kappa, v in se.items()}


def main():
    parser = argparse.ArgumentParser(description="the lead-time weights of --dn_shrink on finished runs")
    parser.add_argument("--file", default=os.path.join(ROOT, "results", "results.tsv"))
    parser.add_argument("--des", required=True, help="label of the runs (fnmatch pattern)")
    parser.add_argument("--dataset", nargs="+", default=None, help="only these datasets")
    parser.add_argument("--kappa", type=float, nargs="+", default=[5.0, 10.0, 20.0])
    parser.add_argument("--checkpoints", default="", help="directory of the checkpoints (default: the runs' own)")
    parser.add_argument("--data_dir", default="", help="directory of the data (default: the runs' own)")
    parser.add_argument("--device", default="auto")
    parser.add_argument("--batch", type=int, default=64)
    parser.add_argument("--out", default="", help="TSV that gets one row per setting and kappa (appended)")
    opts = parser.parse_args()
    code = code_version(ROOT)
    rows = finished(opts.file, opts.des)
    if opts.dataset:
        rows = {k: v for k, v in rows.items() if k[0] in opts.dataset}
    if not rows:
        raise SystemExit("no rows with --des '{}' in {}".format(opts.des, opts.file))
    kappas = [0.0] + sorted(opts.kappa)
    print("{:<10}{:>5}  {:>9} {:>9}  ".format("dataset", "H", "val", "test") + "  ".join("kappa {:g}: val / test".format(k).rjust(26) for k in kappas[1:]))
    changes = {k: ([], []) for k in kappas[1:]}
    for key in sorted(rows):
        args = run_args(rows[key], opts)
        exp = Experiment(args)
        model = exp.model
        model.load_state_dict(torch.load(os.path.join(args.checkpoints, checkpoint_name(args)), map_location=exp.device))
        if not float(model.n_train) > 0:                               # a checkpoint saved before --dn_shrink: count the training rows
            train = exp.data["train"]
            model.n_train.fill_(float(getattr(train, "values", getattr(train, "data_x", None)).shape[0]))
        model.eval()
        val, test = (score(model, exp.data[split], kappas, exp.device, opts.batch) for split in ("val", "test"))
        cells = []
        for k in kappas[1:]:
            dv, dt = 100 * (val[k] / val[0.0] - 1), 100 * (test[k] / test[0.0] - 1)
            changes[k][0].append(dv)
            changes[k][1].append(dt)
            cells.append("{:+8.2f}% / {:+8.2f}%".format(dv, dt).rjust(26))
        print("{:<10}{:>5}  {:>9.4f} {:>9.4f}  ".format(key[0], key[1], val[0.0], test[0.0]) + "  ".join(cells), flush=True)
        if opts.out:
            stamp = time.strftime("%Y-%m-%d %H:%M:%S")
            for k in kappas:
                write_result(opts.out, {"time": stamp, "label": rows[key]["des"], "dataset": key[0], "seq_len": args.seq_len,
                                        "pred_len": key[1], "kappa": k, "val_mse": val[k], "test_mse": test[k], "code": code}, COLUMNS)
    for k in kappas[1:]:
        dv, dt = changes[k]
        print("kappa {:g}: mean change over {} settings: validation {:+.2f}% (lower on {}), test {:+.2f}%".format(
            k, len(dv), sum(dv) / len(dv), sum(d < 0 for d in dv), sum(dt) / len(dt)))


if __name__ == "__main__":
    main()
