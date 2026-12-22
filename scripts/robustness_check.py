"""DLTNet on perturbed look-back windows, on finished runs, without training again (zero-shot robustness).

    python scripts/robustness_check.py --file results/results_gpu_v4.tsv --des v4 --device cuda --out results/robustness.tsv
    python scripts/robustness_check.py --file results/results_gpu_v4.tsv --des v4 --dataset ETTm1 --modes noise --noise 0.1 0.3
    python scripts/robustness_check.py --file results/results_gpu_v5.tsv --des abl_e --device cuda --out results/robustness.tsv

Reads the result rows of the label --des (the last row of every setting), rebuilds every run from the arguments in its
row and loads its best checkpoint (as scripts/shrink_check.py does). Every window of the test split is then forecast from
its clean look-back window and from the window perturbed in each --modes at each level; the targets stay clean, and the
errors are measured on the standardised scale, as in training. The modes:
- noise: Gaussian noise of standard deviation sigma added to every value (--noise; the protocol of the robustness runs
  of the paperlib framework, which train once on clean data and add the noise to the standardised test inputs);
- missing: every value missing with probability p (--missing), filled with the last value observed before it in the
  window (leading gaps: the first observed value; a variable with none observed: 0, its training mean);
- outage: every variable missing for the whole window with probability p (--outage), a failed sensor, filled with 0;
  mse_kept is the MSE over the variables that did not fail and clean_kept the MSE of the clean windows over the same
  values: a channel-independent model forecasts them as well as from clean windows (change_kept 0);
- delay: the clock of every variable behind by d steps, d drawn uniformly from 0..s (--delay): its window shows the
  values of d steps earlier (the first d steps repeat its first value), so the lags between the variables are off.
Each window draws its own perturbation. The draws come from generators seeded by --seed, the dataset, the horizon, the
mode and the level, not by the label, so that runs of different labels (DLTNet and its ablation variants) are scored on
the same perturbed windows when --batch is the same. Prints one line per setting and mode; with --out appends one row
per setting, mode and level (mode clean: the clean windows) to that tab-separated file, and skips the settings it holds
already for the run (the clean MSE of its rows is the test MSE of the run; rows of an earlier run of the setting do not
count).
"""
import argparse
import os
import sys
import time
import zlib

import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "scripts"))

from attention_check import run_args  # noqa: E402
from shrink_check import finished  # noqa: E402
from src.data_provider.data_loader import make_loader  # noqa: E402
from src.exp.exp_forecast import Experiment, checkpoint_name  # noqa: E402
from src.utils.results import code_version, read_rows, same_run, write_result  # noqa: E402

MODES = ("noise", "missing", "outage", "delay")
LEVELS = {"noise": (0.1, 0.2, 0.3, 0.5), "missing": (0.1, 0.2, 0.3, 0.5), "outage": (0.1, 0.2, 0.3, 0.5), "delay": (1, 2, 4, 8)}
COLUMNS = ("time", "label", "dataset", "seq_len", "pred_len", "mode", "level", "mse", "mae", "clean_mse", "change", "mse_kept",
           "clean_kept", "change_kept", "seed", "batch", "code")


def last_observed(x, missing):
    """x [B, T, C] with the missing values (a boolean mask of its shape) replaced by the last value observed before them in
    the window; leading gaps by the first observed value; a variable with none observed by 0"""
    B, T, C = x.shape
    t = torch.arange(T, device=x.device).view(1, T, 1).expand(B, T, C)
    seen = ~missing
    last = torch.where(seen, t, torch.full_like(t, -1)).cummax(dim=1).values                    # last seen step <= t
    nxt = torch.where(seen, t, torch.full_like(t, T)).flip(1).cummin(dim=1).values.flip(1)      # first seen step >= t
    src = torch.where(last >= 0, last, nxt)
    out = torch.gather(x, 1, src.clamp(max=T - 1))
    return torch.where(src >= T, torch.zeros_like(out), out)


def perturb(x, mode, level, gen):
    """(the perturbed windows x [B, T, C], the mask of the failed variables [B, 1, C] or None); the draws come from the
    CPU generator gen, so that they do not depend on the device"""
    B, T, C = x.shape
    if mode == "noise":
        return x + level * torch.randn(x.shape, generator=gen).to(x.device), None
    if mode == "missing":
        return last_observed(x, (torch.rand(x.shape, generator=gen) < level).to(x.device)), None
    if mode == "outage":
        failed = (torch.rand((B, 1, C), generator=gen) < level).to(x.device)
        return x.masked_fill(failed, 0.0), failed
    if mode == "delay":
        d = torch.randint(0, int(level) + 1, (B, 1, C), generator=gen).to(x.device)
        t = torch.arange(T, device=x.device).view(1, T, 1)
        return torch.gather(x, 1, (t - d).clamp(min=0).expand(B, T, C)), None
    raise ValueError("unknown mode {}".format(mode))


def generator(seed, dataset, pred_len, mode, level):
    """a CPU generator for one setting, mode and level, the same for every label"""
    key = "{}|{}|{}|{:g}".format(dataset, pred_len, mode, level)
    return torch.Generator().manual_seed(seed + zlib.crc32(key.encode()) % (2 ** 31))


@torch.no_grad()
def score(model, data, cases, device, batch, seed, dataset, pred_len):
    """{(mode, level): (mse, mae, mse_kept, clean_kept)} over the windows of data; (clean, 0) the clean windows; the kept
    values (outage): the variables that did not fail, perturbed and clean"""
    gens = {case: generator(seed, dataset, pred_len, *case) for case in cases}
    sums = {case: [0.0, 0.0, 0.0, 0.0, 0] for case in [("clean", 0.0)] + list(cases)}  # squared, absolute; kept: squared, clean, count
    count = 0
    for x, y, m, s in make_loader(data, batch, False, 0):
        x, y, m, s = x.to(device), y.to(device), m.to(device), s.to(device)
        count += y.numel()
        clean = None
        for case in sums:                                                  # the clean windows first
            xp, failed = (x, None) if case[0] == "clean" else perturb(x, case[0], case[1], gens[case])
            e = model(xp, m, None, None, start=s) - y
            clean = e if clean is None else clean
            acc = sums[case]
            acc[0] += float((e ** 2).sum())
            acc[1] += float(e.abs().sum())
            if failed is not None:
                keep = (~failed).expand_as(e)
                acc[2] += float((e[keep] ** 2).sum())
                acc[3] += float((clean[keep] ** 2).sum())
                acc[4] += int(keep.sum())
    return {case: (v[0] / count, v[1] / count, v[2] / v[4] if v[4] else None, v[3] / v[4] if v[4] else None) for case, v in sums.items()}


def scored(path, runs, seed, batch):
    """{(label, dataset, pred_len, mode, level)} of the rows of the file at path that score the runs ({(dataset, pred_len):
    result row}); a row of an earlier run of the setting is told by its clean MSE, which is not the test MSE of the run"""
    out = set()
    for r in read_rows(path):
        run = runs.get((r["dataset"], int(r["pred_len"])))
        if run and r["label"] == run["des"] and r["seed"] == str(seed) and r["batch"] == str(batch) and same_run(r["clean_mse"], run["mse"]):
            out.add((r["label"], r["dataset"], int(r["pred_len"]), r["mode"], float(r["level"])))
    return out


def main():
    parser = argparse.ArgumentParser(description="DLTNet on perturbed look-back windows (finished runs, no training)")
    parser.add_argument("--file", default=os.path.join(ROOT, "results", "results.tsv"))
    parser.add_argument("--des", required=True, help="label of the runs (fnmatch pattern)")
    parser.add_argument("--dataset", nargs="+", default=None, help="only these datasets")
    parser.add_argument("--modes", nargs="+", default=list(MODES), choices=MODES)
    for mode in MODES:
        parser.add_argument("--" + mode, type=float, nargs="+", default=list(LEVELS[mode]),
                            help="levels of {} (default {})".format(mode, " ".join("{:g}".format(v) for v in LEVELS[mode])))
    parser.add_argument("--seed", type=int, default=2021, help="seed of the perturbations")
    parser.add_argument("--checkpoints", default="", help="directory of the checkpoints (default: the runs' own)")
    parser.add_argument("--data_dir", default="", help="directory of the data (default: the runs' own)")
    parser.add_argument("--device", default="auto")
    parser.add_argument("--batch", type=int, default=64)
    parser.add_argument("--out", default="", help="TSV that gets the rows (appended)")
    opts = parser.parse_args()
    rows = finished(opts.file, opts.des)
    if opts.dataset:
        rows = {k: v for k, v in rows.items() if k[0] in opts.dataset}
    if not rows:
        raise SystemExit("no rows with --des '{}' in {}".format(opts.des, opts.file))
    cases = [(mode, float(level)) for mode in opts.modes for level in getattr(opts, mode)]
    done = scored(opts.out, rows, opts.seed, opts.batch) if opts.out else set()
    code = code_version(ROOT)
    for key in sorted(rows):
        row = rows[key]
        label = row["des"]
        if all((label, key[0], key[1], mode, level) in done for mode, level in cases):
            print("{} {} {}: in {} already".format(label, *key, opts.out))
            continue
        args = run_args(row, opts)
        exp = Experiment(args)
        model = exp.model
        model.load_state_dict(torch.load(os.path.join(args.checkpoints, checkpoint_name(args)), map_location=exp.device))
        model.eval()
        res = score(model, exp.data["test"], cases, exp.device, opts.batch, opts.seed, key[0], key[1])
        clean = res[("clean", 0.0)]
        print("{} {} {}: clean test MSE {:.4f}".format(label, key[0], key[1], clean[0]))
        for mode in opts.modes:
            cells = ["{:g}: {:+.1f}%".format(level, 100 * (res[(mode, level)][0] / clean[0] - 1)) for m, level in cases if m == mode]
            if mode == "outage":
                cells += ["kept {:g}: {:+.1f}%".format(level, 100 * (res[(mode, level)][2] / res[(mode, level)][3] - 1))
                          for m, level in cases if m == mode]
            print("  {:<8}".format(mode) + "  ".join(cells), flush=True)
        if opts.out:
            stamp = time.strftime("%Y-%m-%d %H:%M:%S")
            for case, (mse, mae, kept, clean_kept) in res.items():
                write_result(opts.out, {"time": stamp, "label": label, "dataset": key[0], "seq_len": args.seq_len, "pred_len": key[1],
                                        "mode": case[0], "level": case[1], "mse": mse, "mae": mae, "clean_mse": clean[0],
                                        "change": 100 * (mse / clean[0] - 1), "mse_kept": kept, "clean_kept": clean_kept,
                                        "change_kept": 100 * (kept / clean_kept - 1) if kept is not None else None,
                                        "seed": opts.seed, "batch": opts.batch, "code": code}, COLUMNS)


if __name__ == "__main__":
    main()
