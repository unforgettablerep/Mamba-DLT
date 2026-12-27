"""The test errors on the PEMS sensors that were measured and on those that were filled in, of finished runs and of other models.

    python scripts/measured_sensors.py --device cuda --out results/v6/measured.tsv
    python scripts/measured_sensors.py --device cuda --others checkpoints/official --out results/v6/measured.tsv

At every step of the test split, some sensors of the PEMS files have the value of one week before (21 of 358 on PEMS03, 27
of 307 on PEMS04, 177 of 883 on PEMS07, 34 of 170 on PEMS08): they were filled in, not measured. A weekly cycle forecasts
most of them, those that repeat over the whole file, without error, and a daily one does not, so a lead over other models
on PEMS may come from them. This script splits the test errors.

Rebuilds the finished runs with the labels --des, all seeds, from their last result rows and their best checkpoints
(src/exp/finished.py) and forecasts every test window; the MSE of all sensors must be that of the result row. --others is a
directory with the files of scripts/record_run.py, the errors of official implementations by window and variable. Their
test splits can begin some steps earlier than ours (GTR: by the look-back) but end with the file, so the last windows are
the same: only these count, after their truth has been compared with ours. Prints the means over the horizons and the
seeds and, with --out, writes a row per run to that tab-separated file (written anew): windows, sensors, filled (their
number) and mse and mae of all sensors, of the measured and of the filled ones.
"""
import argparse
import glob
import os
import re
import sys

import numpy as np
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from src.data_provider.data_loader import DATASETS, cycle_steps, data_file, make_loader, read_values, split_spans  # noqa: E402
from src.exp.finished import checkpoint_path, load_run, run_args  # noqa: E402
from src.utils.results import LABEL, present, read_rows, same_run  # noqa: E402

RESULTS = os.path.join(ROOT, "results", LABEL)
PEMS = ("PEMS03", "PEMS04", "PEMS07", "PEMS08")
COLUMNS = ("model", "dataset", "pred_len", "seed", "windows", "sensors", "filled", "mse", "mae",
           "mse_measured", "mae_measured", "mse_filled", "mae_filled")


def filled_sensors(values, first, week):
    """[C] bool: the sensors that have the value of one week before at every step from the row first on"""
    return (values[first:] == values[first - week:len(values) - week]).all(axis=0)


def groups(mse, mae, filled):
    """the errors [C] of the sensors, averaged over all, the measured and the filled ones"""
    out = {"sensors": len(mse), "filled": int(filled.sum()), "mse": mse.mean(), "mae": mae.mean()}
    for name, chosen in (("measured", ~filled), ("filled", filled)):
        out["mse_" + name], out["mae_" + name] = mse[chosen].mean(), mae[chosen].mean()
    return out


@torch.no_grad()
def errors(exp, batch):
    """(windows, MSE [C], MAE [C]) of a run over its test windows, standardised"""
    n, mse, mae = 0, 0.0, 0.0
    for x, y, m, s in make_loader(exp.data["test"], batch, False, 0):
        e = (exp.model(x.to(exp.device), m.to(exp.device), None, None, start=s.to(exp.device)) - y.to(exp.device)).double()
        n, mse, mae = n + len(e), mse + (e ** 2).mean(dim=1).sum(dim=0), mae + e.abs().mean(dim=1).sum(dim=0)
    return n, (mse / n).cpu().numpy(), (mae / n).cpu().numpy()


def runs(files, labels, datasets):
    """the last result row of every (label, dataset, horizon, seed) in the files"""
    rows = {}
    for path in files:
        for r in read_rows(path) if os.path.exists(path) else ():
            if present(r.get("des", "")) in labels and r["dataset"] in datasets:
                rows[present(r["des"]), r["dataset"], int(r["pred_len"]), r["seed"]] = r
    return dict(sorted(rows.items()))


def main():
    parser = argparse.ArgumentParser(description="test errors on the measured and on the filled sensors of PEMS")
    parser.add_argument("--file", nargs="+", default=[os.path.join(RESULTS, f) for f in ("main.tsv", "ablation.tsv", "seeds.tsv")], help="result files of the runs")
    parser.add_argument("--des", nargs="*", default=[LABEL, "self_only"], help="labels of the runs")
    parser.add_argument("--dataset", nargs="+", default=list(PEMS), choices=PEMS)
    parser.add_argument("--others", default="", help="directory of the files of scripts/record_run.py")
    parser.add_argument("--seq_len", type=int, default=96, help="look-back of the runs and of the others")
    parser.add_argument("--checkpoints", default="", help="directory of the checkpoints (default: the runs' own)")
    parser.add_argument("--data_dir", default="", help="directory of the data (default: the runs' own, for --others data/)")
    parser.add_argument("--device", default="auto")
    parser.add_argument("--batch", type=int, default=64)
    parser.add_argument("--out", default="", help="TSV that gets a row per run (written anew)")
    opts = parser.parse_args()

    data, rows = {}, []

    def truth(dataset):
        """(standardised test split, filled sensors) of a dataset"""
        if dataset not in data:
            values = read_values(data_file(dataset, opts.data_dir or os.path.join(ROOT, "data")))
            spans = split_spans(DATASETS[dataset][1], len(values), opts.seq_len)
            train = values[:spans[0][1]]
            scale = train.std(axis=0)
            data[dataset] = ((values[spans[2][0]:] - train.mean(axis=0)) / np.where(scale > 0, scale, 1.0),
                             filled_sensors(values, spans[2][0], cycle_steps(dataset)))
        return data[dataset]

    def add(model, dataset, horizon, seed, n, mse, mae):
        row = dict(model=model, dataset=dataset, pred_len=horizon, seed=seed, windows=n, **groups(mse, mae, truth(dataset)[1]))
        rows.append(row)
        print("{model} {dataset} {pred_len} seed {seed}: {windows} windows, MSE {mse:.4f}; {filled} of {sensors} sensors filled in: MSE {mse_filled:.4f}, "
              "the measured ones {mse_measured:.4f}".format(**row), flush=True)

    for (label, dataset, horizon, seed), result in runs(opts.file, opts.des, opts.dataset).items():
        args = run_args(result, opts)
        if not os.path.exists(checkpoint_path(args)):
            print("{} {} {} seed {}: no checkpoint {}, left out".format(label, dataset, horizon, seed, checkpoint_path(args)))
            continue
        n, mse, mae = errors(load_run(args), opts.batch)
        if not same_run(float(mse.mean()), result["mse"]):
            print("WARNING: MSE {:.5f}, but the result row has {}; is the checkpoint that of another run?".format(mse.mean(), result["mse"]))
        add(label, dataset, horizon, seed, n, mse, mae)

    for path in sorted(glob.glob(os.path.join(opts.others, "*.npz"))) if opts.others else ():
        name = re.fullmatch(r"(.+)_(PEMS0\d)_(\d+)_s(\w+)\.npz", os.path.basename(path))
        if not name or name.group(2) not in opts.dataset:
            continue
        model, dataset, horizon, seed = name.group(1), name.group(2), int(name.group(3)), name.group(4)
        series = truth(dataset)[0]
        n = len(series) - opts.seq_len - horizon + 1
        with np.load(path, allow_pickle=False) as f:
            mse, mae, first = f["mse"], f["mae"], f["first"]
        if len(first) < n or np.abs(first[-n:] - series[opts.seq_len:opts.seq_len + n]).max() > 1e-3:
            print("{}: its last {} windows are not ours, left out".format(path, n))
            continue
        print("{} {} {}: {} windows with MSE {:.4f}, the last {} are ours".format(model, dataset, horizon, len(mse), mse.mean(dtype=np.float64), n))
        add(model, dataset, horizon, seed, n, mse[-n:].mean(axis=0, dtype=np.float64), mae[-n:].mean(axis=0, dtype=np.float64))

    print("\nmean over the horizons and the seeds: MSE of all sensors | the measured ones | those filled in")
    for dataset in opts.dataset:
        for model in dict.fromkeys(r["model"] for r in rows):
            mine = [r for r in rows if r["model"] == model and r["dataset"] == dataset]
            horizons = sorted({r["pred_len"] for r in mine})
            if mine:
                means = [np.mean([np.mean([r[k] for r in mine if r["pred_len"] == h]) for h in horizons]) for k in ("mse", "mse_measured", "mse_filled")]
                print("  {} {:14s} {:.4f} | {:.4f} | {:.4f}  ({} horizons, {} runs)".format(dataset, model, *means, len(horizons), len(mine)))
    if opts.out and rows:
        os.makedirs(os.path.dirname(os.path.abspath(opts.out)), exist_ok=True)
        with open(opts.out, "w") as f:
            f.write("\t".join(COLUMNS) + "\n")
            for r in rows:
                f.write("\t".join("{:.8g}".format(r[c]) if isinstance(r[c], float) else str(r[c]) for c in COLUMNS) + "\n")
        print("wrote " + opts.out)


if __name__ == "__main__":
    main()
