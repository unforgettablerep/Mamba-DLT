"""The closed-form forecaster alone (src/layers/closed_form.py: the cycle and the linear map, no training) under three cycles
of a dataset, by its MSE on the validation split (standardised scale): the day, the week, and the week shrunk toward the
day, which the model uses (shrunk_cycle). With it, the median over the variables of the share of the weekly deviation that
is kept, and the test MSE and MAE of the forecaster as the model uses it (with the shrunk week): the forecast that the
corrections start from.

    python scripts/cycle_check.py --dataset PEMS08 --pred_len 12 96
    python scripts/cycle_check.py --dataset all --horizons all --out closed_form.tsv       every dataset at its four horizons
    python scripts/cycle_check.py --dataset Weather --fill_sentinel 0 --clock_phase 0      without the data rules of run.py
    python scripts/cycle_check.py --dataset PEMS03 --pred_len 12 --by_day 2018-09-01       the test MSE of every calendar day

Reads the datasets under --data_dir as run.py does and scores every window of a split, as run.py does; prints one line
per setting and, with --out, appends it to that tab-separated file. With --by_day, the date of the first row of a file that
starts at midnight, it also prints the test MSE of the day and of the shrunk week by the calendar day of the forecast step:
the days that a weekly cycle gets wrong, such as holidays. Takes seconds per setting on ETT and a few minutes on Traffic
and PEMS07.
"""
import argparse
import datetime
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from run import parse_args
from src.data_provider.data_loader import DATASETS, load_splits
from src.layers.closed_form import cycle_means, features, fit, residual, row_steps, shrunk_cycle, stride_for, windows

COLUMNS = ("dataset", "pred_len", "day_len", "cycle_len", "day", "week", "shrunk", "share", "test_mse", "test_mae")


def linear_map(train, T, H, cycle):
    """the linear map [T + 1, H] of the closed-form forecaster, fitted on the training split (src/data_provider/data_loader.py
    Windows) without this cycle"""
    r = residual(np.asarray(train.values, dtype=np.float64), train.steps, cycle)
    return fit(r, T, H, True, stride_for(len(r), r.shape[1], T, H))


def errors(split, T, H, cycle, weights):
    """(MSE, MAE) of the closed-form forecaster with this cycle and linear map over every window and variable of a split"""
    r = residual(np.asarray(split.values, dtype=np.float64), split.steps, cycle)
    squared, absolute, count = 0.0, 0.0, 0
    for x, y, _, _ in windows(r, 0, T, H, 1, 1):
        f, mu, sd = features(x, True)
        e = (f @ weights) * sd + mu - y                                 # the cycle is the same in the forecast and in the target
        squared += float((e ** 2).sum())
        absolute += float(np.abs(e).sum())
        count += e.size
    return squared / count, absolute / count


def errors_by_day(split, T, H, cycle, weights, D, first_day):
    """{date: MSE} of the closed-form forecaster with this cycle and linear map over the forecast steps of every calendar day of a
    split, the last entry (None) over all of them; first_day: the date of the first row of the series"""
    r = residual(np.asarray(split.values, dtype=np.float64), split.steps, cycle)
    C, squared, count, first = r.shape[1], np.zeros(len(r)), np.zeros(len(r)), 0
    for x, y, _, _ in windows(r, 0, T, H, 1, 1):
        f, mu, sd = features(x, True)
        e = (((f @ weights) * sd + mu - y) ** 2).reshape(-1, C, H).sum(1)                   # [windows, H]
        rows = first + np.arange(len(e))[:, None] + T + np.arange(H)
        np.add.at(squared, rows, e)
        np.add.at(count, rows, C)
        first += len(e)
    day = row_steps(split.steps, len(r)) // D
    out = {first_day + datetime.timedelta(days=int(d)): squared[day == d].sum() / count[day == d].sum() for d in np.unique(day) if count[day == d].any()}
    out[None] = squared.sum() / count.sum()
    return out


def print_by_day(dataset, pred_len, data_dir, first_day, rules=()):
    args = parse_args(["--dataset", dataset, "--pred_len", str(pred_len), "--data_dir", data_dir, *rules])
    splits = load_splits(args)
    train, T, D = splits["train"], args.seq_len, args.day_len
    values = np.asarray(train.values, dtype=np.float64)
    cycles = (cycle_means(values, train.steps, D), shrunk_cycle(values, train.steps, args.cycle_len, D)[0])
    day, week = (errors_by_day(splits["test"], T, pred_len, c, linear_map(train, T, pred_len, c), D, first_day) for c in cycles)
    for d in day:
        print("  {}: day {:.4f}, shrunk week {:.4f} ({:+.1f}%)".format(d.strftime("%Y-%m-%d %a") if d else "all test windows", day[d], week[d], 100 * (week[d] / day[d] - 1)))


def check(dataset, pred_len, data_dir, rules=()):
    args = parse_args(["--dataset", dataset, "--pred_len", str(pred_len), "--data_dir", data_dir, *rules])
    splits = load_splits(args)
    train = splits["train"]
    values = np.asarray(train.values, dtype=np.float64)
    T, D, W = args.seq_len, args.day_len, args.cycle_len
    shrunk, share = shrunk_cycle(values, train.steps, W, D)
    cycles = {"day": cycle_means(values, train.steps, D) if D > 1 else None, "week": cycle_means(values, train.steps, W), "shrunk": shrunk}
    row = {"dataset": dataset, "pred_len": pred_len, "day_len": D, "cycle_len": W}
    for name, cycle in cycles.items():
        weights = linear_map(train, T, pred_len, cycle)
        row[name] = errors(splits["val"], T, pred_len, cycle, weights)[0]
    row["test_mse"], row["test_mae"] = errors(splits["test"], T, pred_len, cycle, weights)      # the last: the shrunk week
    row["share"] = float(np.median(share)) if share is not None else float("nan")
    return row


def main():
    parser = argparse.ArgumentParser(description="the closed-form forecaster under the day, the week and the shrunk week")
    parser.add_argument("--dataset", default="all", help="a dataset of src/data_provider/data_loader.py, or all")
    parser.add_argument("--pred_len", type=int, nargs="*", default=[], help="horizons (default: those of --horizons)")
    parser.add_argument("--horizons", default="ends", choices=("ends", "all"), help="the shortest and the longest horizon of a dataset, or all four")
    parser.add_argument("--data_dir", default=os.path.join(ROOT, "data"))
    parser.add_argument("--out", default="", help="append the rows to this tab-separated file")
    parser.add_argument("--by_day", type=datetime.date.fromisoformat, default=None, metavar="YYYY-MM-DD",
                        help="also the test MSE by calendar day; the date of the first row (at midnight)")
    parser.add_argument("--fill_sentinel", type=int, default=1, help="as in run.py")
    parser.add_argument("--clock_phase", type=int, default=1, help="as in run.py")
    args = parser.parse_args()
    rules = ["--fill_sentinel", str(args.fill_sentinel), "--clock_phase", str(args.clock_phase)]
    names = list(DATASETS) if args.dataset == "all" else [args.dataset]
    for name in names:
        horizons = DATASETS[name][3]
        for H in args.pred_len or (horizons if args.horizons == "all" else (horizons[0], horizons[-1])):
            row = check(name, H, args.data_dir, rules)
            print("{dataset} {pred_len}: day {day:.4f}, week {week:.4f}, shrunk week {shrunk:.4f} ({:+.2f}% against the day; "
                  "share of the week kept {share:.2f}); test MSE {test_mse:.4f}, MAE {test_mae:.4f}".format(
                      100 * (row["shrunk"] / row["day"] - 1), **row), flush=True)
            if args.by_day:
                print_by_day(name, H, args.data_dir, args.by_day, rules)
            if args.out:
                new = not os.path.exists(args.out)
                with open(args.out, "a") as f:
                    if new:
                        f.write("\t".join(COLUMNS) + "\n")
                    f.write("\t".join(str(row[c]) for c in COLUMNS) + "\n")


if __name__ == "__main__":
    main()
