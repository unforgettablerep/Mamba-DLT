"""The lead-time weights of --dn_shrink on finished runs, without training again.

    python scripts/shrink_check.py --file results/v6/main.tsv --des v6 --device cuda
    python scripts/shrink_check.py --file results/v6/main.tsv --des v6 --kappa 5 10 15 20 30 50 --out results/v6/kappa.tsv
    python scripts/shrink_check.py --file results/v6/main.tsv --des v6 --kappa 15 --out results/v6/kappa_mae.tsv --device cuda
    python scripts/shrink_check.py --file results/v6/main.tsv --des v6 --dataset Weather     only these datasets
    python scripts/shrink_check.py --file dev.tsv --des 'q8_*' --checkpoints dev/ckpt         a label pattern (fnmatch)

Reads the result rows of the label --des (the last row of every setting), rebuilds every run from the arguments in its
row, loads its best checkpoint (from the run's --checkpoints, or from --checkpoints) and scores it on the validation and
the test split without the weights and with the weights of every --kappa: the corrections (the forecast minus the
closed form's) times n / (n + kappa) at lead h, n = training rows / h. The weights act in validation and test only, so the
training of a run is the same with and without them; a run with them picks its checkpoint on the weighted validation
MSE, which can only lower that MSE further than shown here. Prints the MSE without the weights and the change with each
kappa for every setting, then the mean changes (the validation decides). With --out it also appends one row per setting
and kappa (0: without the weights) with the MSE and the MAE of both splits to that tab-separated file: the curve of kappa,
and at kappa 0 the ablation without the lead-time shrinkage on the same checkpoints. A file begun before 27 December 2026
(the uploaded kappa.tsv) has no columns for the MAE and gets none: name a new file for them, as in the third command.
"""
import argparse
import os
import sys
import time

import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from src.data_provider.data_loader import make_loader  # noqa: E402
from src.exp.finished import add_run_options, chosen_runs, load_run, run_args  # noqa: E402
from src.utils.results import LABEL, code_version, write_result  # noqa: E402

COLUMNS = ("time", "label", "dataset", "seq_len", "pred_len", "kappa", "val_mse", "val_mae", "test_mse", "test_mae", "code")


@torch.no_grad()
def score(model, data, kappas, device, batch):
    """MSE and MAE of the split, two dicts over kappa (0: without the weights)"""
    se, ae, count = dict.fromkeys(kappas, 0.0), dict.fromkeys(kappas, 0.0), 0
    for x, y, m, s in make_loader(data, batch, False, 0):
        x, y, m, s = x.to(device), y.to(device), m.to(device), s.to(device)
        for kappa in kappas:
            model.shrink = kappa
            error = model(x, m, None, None, start=s) - y
            se[kappa] += float((error ** 2).sum())
            ae[kappa] += float(error.abs().sum())
        count += y.numel()
    return tuple({kappa: v / count for kappa, v in total.items()} for total in (se, ae))


def main():
    parser = argparse.ArgumentParser(description="the lead-time weights of --dn_shrink on finished runs")
    add_run_options(parser, os.path.join(ROOT, "results", LABEL, "main.tsv"))
    parser.add_argument("--kappa", type=float, nargs="+", default=[5.0, 10.0, 20.0])
    parser.add_argument("--out", default="", help="TSV that gets one row per setting and kappa (appended)")
    opts = parser.parse_args()
    code = code_version(ROOT)
    rows = chosen_runs(opts)
    kappas = [0.0] + sorted(opts.kappa)
    print("{:<10}{:>5}  {:>9} {:>9}  ".format("dataset", "H", "val", "test") + "  ".join("kappa {:g}: val / test".format(k).rjust(26) for k in kappas[1:]))
    changes = {k: ([], []) for k in kappas[1:]}
    for key in sorted(rows):
        args = run_args(rows[key], opts)
        if args.dn_closed_form != "probe":
            raise SystemExit("{} {}: --dn_shrink needs --dn_closed_form probe".format(*key))
        exp = load_run(args)
        (val, val_mae), (test, test_mae) = (score(exp.model, exp.data[split], kappas, exp.device, opts.batch) for split in ("val", "test"))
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
                                        "pred_len": key[1], "kappa": k, "val_mse": val[k], "val_mae": val_mae[k], "test_mse": test[k],
                                        "test_mae": test_mae[k], "code": code}, COLUMNS)
    for k in kappas[1:]:
        dv, dt = changes[k]
        print("kappa {:g}: mean change over {} settings: validation {:+.2f}% (lower on {}), test {:+.2f}%".format(
            k, len(dv), sum(dv) / len(dv), sum(d < 0 for d in dv), sum(dt) / len(dt)))


if __name__ == "__main__":
    main()
