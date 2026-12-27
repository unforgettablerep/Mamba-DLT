"""The test errors of an official implementation by window and variable, without a change to its code.

    cd GTR && python ~/Mamba-DLT/scripts/record_run.py --name GTR --out ~/Mamba-DLT/checkpoints/official run.py --is_training 1 ...

Runs the script behind the options (run.py) with everything after it as its arguments, in the current directory, as
`python run.py ...` would. In the repositories that descend from the Time-Series-Library (GTR, TQNet, CycleNet, OLinear,
iTransformer, ...), the test function hands the forecasts and the truth of all test windows, [windows, H, C], to
metric(pred, true) of utils/metrics.py. This script wraps that function, whose result stays the same, and writes to
<out>/<name>_<data>_<H>_s<seed>.npz, for the call with the most windows (of several, the first one): mse and mae
[windows, C], the errors by window and variable, and first [windows, C], the truth at the first lead time, by which
scripts/measured_sensors.py finds the same windows in its own data. For the horizons of --forecasts (24, or 24,96) it also
writes the forecasts, <name>_<data>_<H>_s<seed>.npy [windows, H, C], for scripts/forecast_curves.py --other. The names of
the data, the horizon and the seed come from --data_path, --pred_len and --seed, --random_seed or --fix_seed of the
arguments. np.Inf, which NumPy 2 removed and GTR's early stopping uses, is np.inf again.
"""
import argparse
import os
import runpy
import sys

import numpy as np


def option(argv, *names):
    """the value of the first of the options that argv has, as --name value or --name=value"""
    for name in names:
        for i, arg in enumerate(argv):
            if arg == "--" + name and i + 1 < len(argv):
                return argv[i + 1]
            if arg.startswith("--" + name + "="):
                return arg.split("=", 1)[1]
    return None


def recorder(metric, path, forecasts):
    """metric, writing the errors by window and variable of the call with the most windows to path"""
    most = [0]

    def wrapped(pred, true, *args, **kwargs):
        if getattr(pred, "ndim", 0) == 3 and pred.shape == getattr(true, "shape", None) and len(pred) > most[0]:
            most[0] = len(pred)
            mse, mae = (np.empty((len(pred), pred.shape[2]), dtype=np.float32) for _ in range(2))
            for i in range(0, len(pred), 64):
                e = np.asarray(pred[i:i + 64], dtype=np.float64) - np.asarray(true[i:i + 64], dtype=np.float64)
                mse[i:i + 64], mae[i:i + 64] = (e ** 2).mean(axis=1), np.abs(e).mean(axis=1)
            np.savez(path + ".npz", mse=mse, mae=mae, first=np.asarray(true[:, 0], dtype=np.float32), pred_len=pred.shape[1])
            if forecasts:
                np.save(path + ".npy", np.asarray(pred, dtype=np.float32))
            print("record_run.py: {} windows, {} steps, {} variables; MSE {:.5f}, MAE {:.5f}; wrote {}.npz{}".format(
                *pred.shape, float(mse.mean(dtype=np.float64)), float(mae.mean(dtype=np.float64)), path, " and .npy" if forecasts else ""), flush=True)
        return metric(pred, true, *args, **kwargs)

    return wrapped


def main():
    parser = argparse.ArgumentParser(description="runs an official implementation and records its test errors by window and variable")
    parser.add_argument("--name", required=True, help="name of the model in the files")
    parser.add_argument("--out", required=True, help="directory of the files")
    parser.add_argument("--forecasts", default="", help="comma-separated horizons whose forecasts of all test windows are written too")
    parser.add_argument("script", help="the script to run, in the current directory (run.py)")
    parser.add_argument("arguments", nargs=argparse.REMAINDER, help="its arguments")
    opts = parser.parse_args()
    argv = opts.arguments
    data, horizon, seed = option(argv, "data_path"), option(argv, "pred_len"), option(argv, "seed", "random_seed", "fix_seed")
    if data is None or horizon is None:
        raise SystemExit("the arguments of {} have no --data_path or no --pred_len".format(opts.script))
    out = os.path.abspath(opts.out)
    os.makedirs(out, exist_ok=True)
    path = os.path.join(out, "{}_{}_{}_s{}".format(opts.name, os.path.splitext(os.path.basename(data))[0], horizon, seed or "default"))

    if not hasattr(np, "Inf"):
        np.Inf = np.inf
    sys.path[0] = os.getcwd()                                           # as for `python run.py`: the modules of the official code
    import utils.metrics as official                                    # before run.py imports the name metric from it
    official.metric = recorder(official.metric, path, horizon in opts.forecasts.split(","))
    sys.argv = [opts.script] + argv
    runpy.run_path(opts.script, run_name="__main__")


if __name__ == "__main__":
    main()
