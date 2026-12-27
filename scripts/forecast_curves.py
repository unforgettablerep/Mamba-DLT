"""Real forecasts of finished runs side by side, on test windows that a rule picks: the data of the paper's figure of forecasts.

    python scripts/forecast_curves.py --device cuda --out results/v6/curves.tsv
    python scripts/forecast_curves.py --file runs.tsv --checkpoints ckpt --other iTransformer=official_s2021_test.npy --out curves.tsv

Two labels name the runs of one setting (--dataset, --pred_len; default: PEMS08, 24): the model (--des) and the control
that reads no other series (--control). Both are rebuilt from their last result rows and their best checkpoints
(src/exp/finished.py) and forecast every test window. --other NAME=FILE puts the forecasts of another model beside them: a
.npy array [windows, H, C] on the standardised scale, all test windows in order, as scripts/record_run.py --forecasts
writes it from an official implementation. Its test split may begin earlier than ours (that of GTR does on PEMS, by the
look-back): both end with the file, so of more windows the last ones count.

No window is picked by eye. Every pair of a test window and a measured variable has a gain, the MSE of the control minus
that of the model; the pairs are ordered by it, and the one at each of --quantiles is taken: by default 0.99, where reading
other series helped, and 0.01, where it hurt as clearly. One more pair is the average case: the one on which the MSE of
every model is nearest to its average over these pairs (the least sum of squared log ratios). Left out are the variables
that have the value of one week before at every step of the test split: they were filled in, not measured (PEMS;
scripts/measured_sensors.py). Prints the test errors of every model, which must be those of the result rows, and the MSE
of every model on the chosen pairs. With --out, writes the curves to that tab-separated file: a row per pair and step
(lead 1 to H: the horizon; 0 and below: the look-back) with the true value and the forecasts in the unit of the data file;
pick is the quantile, or average.
"""
import argparse
import os
import sys

import numpy as np
import torch
from sklearn.preprocessing import StandardScaler

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from src.data_provider.data_loader import DATASETS, cycle_steps, data_file, make_loader, read_values, split_spans  # noqa: E402
from src.exp.finished import checkpoint_path, finished, load_run, run_args  # noqa: E402
from src.utils.results import LABEL, same_run  # noqa: E402
sys.path.insert(0, os.path.join(ROOT, "scripts"))
from measured_sensors import filled_sensors  # noqa: E402

RESULTS = os.path.join(ROOT, "results", LABEL)


def last_row(files, label, setting):
    """the last result row of a label for a setting (dataset, pred_len) in the files"""
    rows = [row for row in (finished(path, label).get(setting) for path in files) if row]
    if not rows:
        raise SystemExit("no row with --des '{}' for {} {} in {}".format(label, *setting, ", ".join(files)))
    return rows[-1]


@torch.no_grad()
def forecast(exp, batch):
    """[windows, H, C]: the forecasts of all test windows, standardised"""
    return np.concatenate([exp.model(x.to(exp.device), m.to(exp.device), None, None, start=s.to(exp.device)).cpu().numpy()
                           for x, y, m, s in make_loader(exp.data["test"], batch, False, 0)])


def pair_errors(out, series, seq_len):
    """(MSE, MAE), each [windows, C]: the errors of forecasts [windows, H, C] by window and variable; series [rows, C]
    holds the test split with the look-back of its first window"""
    mse, mae = np.empty((len(out), out.shape[2])), np.empty((len(out), out.shape[2]))
    for i, u in enumerate(out):
        e = u.astype(np.float64) - series[i + seq_len:i + seq_len + len(u)]
        mse[i], mae[i] = (e ** 2).mean(axis=0), np.abs(e).mean(axis=0)
    return mse, mae


def picks(errors, gain, quantiles):
    """{name: (window, variable)}: the pairs at the quantiles of the gain, equal gains in the order of the pairs, and the
    average case; errors {model: MSE [windows, C]}, gain [windows, C]"""
    order = np.argsort(gain, axis=None, kind="stable")
    flat = {"{:g}".format(q): order[round(q * (len(order) - 1))] for q in quantiles}
    flat["average"] = np.argmin(sum(np.log(np.maximum(e, 1e-12) / e.mean()) ** 2 for e in errors.values()))
    return {name: tuple(int(i) for i in np.unravel_index(j, gain.shape)) for name, j in flat.items()}


def main():
    parser = argparse.ArgumentParser(description="real forecasts of finished runs on test windows that a rule picks")
    parser.add_argument("--file", nargs="+", default=[os.path.join(RESULTS, f) for f in ("main.tsv", "ablation.tsv")], help="result files of the runs")
    parser.add_argument("--des", default=LABEL, help="label of the model")
    parser.add_argument("--control", default="self_only", help="label of the control")
    parser.add_argument("--dataset", default="PEMS08", choices=sorted(DATASETS))
    parser.add_argument("--pred_len", type=int, default=24)
    parser.add_argument("--other", nargs="*", default=[], metavar="NAME=FILE", help="forecasts of other models, .npy [windows, H, C], standardised")
    parser.add_argument("--quantiles", type=float, nargs="+", default=[0.99, 0.01], help="of the gain over the control")
    parser.add_argument("--checkpoints", default="", help="directory of the checkpoints (default: the runs' own)")
    parser.add_argument("--data_dir", default="", help="directory of the data (default: the runs' own)")
    parser.add_argument("--device", default="auto")
    parser.add_argument("--batch", type=int, default=64)
    parser.add_argument("--out", default="", help="TSV that gets the curves (written anew)")
    opts = parser.parse_args()

    setting, outs, args, series = (opts.dataset, opts.pred_len), {}, None, None
    for label in (opts.des, opts.control):
        row = last_row(opts.file, label, setting)
        args = run_args(row, opts)
        if not os.path.exists(checkpoint_path(args)):
            raise SystemExit("no checkpoint {}".format(checkpoint_path(args)))
        exp = load_run(args)
        outs[label], series = forecast(exp, opts.batch), exp.data["test"].values
        mse, mae = (float(e.mean()) for e in pair_errors(outs[label], series, args.seq_len))
        print("{} {} {}: test MSE {:.5f}, MAE {:.5f} (result row: {:.5f}, {:.5f})".format(label, *setting, mse, mae, float(row["mse"]), float(row["mae"])))
        if not same_run(mse, row["mse"]):
            print("WARNING: these are not the errors of the result row; is the checkpoint that of another run?")
    for name, path in (item.split("=", 1) for item in opts.other):
        out = np.load(path, allow_pickle=False)
        ours = outs[opts.des].shape
        if out.shape[1:] != ours[1:] or len(out) < ours[0]:
            raise SystemExit("{}: {} has the shape {}, the test windows give {}".format(name, path, out.shape, ours))
        outs[name] = out = out[-ours[0]:]
        print("{} {} {}: test MSE {:.5f}, MAE {:.5f}".format(name, *setting, *(float(e.mean()) for e in pair_errors(out, series, args.seq_len))))

    values = read_values(data_file(opts.dataset, args.data_dir))
    spans = split_spans(DATASETS[opts.dataset][1], len(values), args.seq_len)
    measured = np.flatnonzero(~filled_sensors(values, spans[2][0], cycle_steps(opts.dataset)))
    errors = {name: pair_errors(out, series, args.seq_len)[0][:, measured] for name, out in outs.items()}
    gain = errors[opts.control] - errors[opts.des]
    pairs = {name: (i, c, int(measured[c])) for name, (i, c) in picks(errors, gain, opts.quantiles).items()}
    print("{} pairs of a window and one of {} measured variables (of {}); {} has the lower MSE on {:.1f}% of them; mean MSE {}".format(
        gain.size, len(measured), values.shape[1], opts.des, 100 * (gain > 0).mean(), ", ".join("{} {:.4f}".format(n, e.mean()) for n, e in errors.items())))
    for name, (i, c, variable) in pairs.items():
        print("{}: window {}, variable {}: gain {:+.4f}; MSE {}".format(
            name, i, variable, gain[i, c], ", ".join("{} {:.4f}".format(n, e[i, c]) for n, e in errors.items())))
    if opts.out:
        scale = StandardScaler().fit(values[:spans[0][1]])
        os.makedirs(os.path.dirname(os.path.abspath(opts.out)), exist_ok=True)
        with open(opts.out, "w") as f:
            f.write("\t".join(["dataset", "pred_len", "pick", "window", "variable", "lead", "true"] + list(outs)) + "\n")
            for name, (i, _, c) in pairs.items():
                for lead in range(1 - args.seq_len, opts.pred_len + 1):
                    cells = [series[i + args.seq_len + lead - 1, c]] + [out[i, lead - 1, c] if lead > 0 else None for out in outs.values()]
                    cells = ["" if v is None else "{:.6g}".format(v * scale.scale_[c] + scale.mean_[c]) for v in cells]
                    f.write("\t".join([opts.dataset, str(opts.pred_len), name, str(i), str(c), str(lead)] + cells) + "\n")
        print("wrote " + opts.out)


if __name__ == "__main__":
    main()
