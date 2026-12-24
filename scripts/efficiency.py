"""The cost of CloCo: parameters, the time of a training step, the inference latency and the peak GPU memory.

    python scripts/efficiency.py --dataset Traffic --pred_len 96 --device cuda --out results/v6/efficiency.tsv
    python scripts/efficiency.py --dataset PEMS07 --pred_len 96 --device cuda --n_vars 100 200 400 0 --variant default global ci
    python scripts/efficiency.py --dataset ECL --pred_len 336 --device cuda --fit 1 -- --batch_size 16 --train_epochs 10 --patience 10 --seed 2023

Arguments after -- go to run.py; its defaults are the configuration of the paper. For every --variant and every
--n_vars (0: all the variables of the dataset) the script builds the model on the dataset as run.py does and measures,
in FP32 and on one device:
- params: all parameters (as the result rows of run.py count them); trainable: those the optimizer updates (the
  closed-form forecaster stays fixed);
- prepare_s: the selection of the neighbours and the fit of the closed-form forecaster on the training split, done once
  before training;
- train_ms: the mean time of a training step (the batch from the loader, the forward pass, the loss with its frequency and
  pair terms, the backward pass and the optimizer step), over --iters steps after --warmup steps, CUDA-synchronised;
  epoch_s: train_ms times the steps of an epoch (the validations not included);
- infer_ms: the mean time of the forward pass of one test batch on the device, CUDA-synchronised, over the test batches
  but the first 5 (--infer_batches: at most that many);
- train_mb, infer_mb: the peak GPU memory allocated during the training steps (the framework: the same peak, taken
  over every 100 steps and averaged) and during the inference.
With --fit 1 the model is first trained and tested as run.py does (mse, mae, val_mse, epochs, train_secs; checkpoint
label eff_<variant>), and timed after. The variants: default, the configuration; global, with the attention over all
variables in every mixer block (--dn_global 1, quadratic in the variables, as iTransformer's); dense, with every other
variable a neighbour (--dn_neighbours all); ci, without the neighbours: neither the mixer nor the pair loss (--dn_backbone
ci --pair_loss 0).

The protocol follows the efficiency runs of the paperlib framework (main.zip, scripts/efficiency: FP32, batch 16, 10
epochs, seed 2023, one model at a time on an otherwise idle GPU; the training time per step, the forward latency without
the first 5 test batches, the peak allocated memory), so that its records of the baselines can stand beside these rows
(python scripts/experiment_tables.py efficiency --baselines). A measurement that runs out of GPU memory gets the status
oom. Appends one row per measurement to --out.
"""
import argparse
import os
import sys
import time

import torch
import torch.nn as nn

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from run import parse_args  # noqa: E402
from src.data_provider.data_loader import make_loader  # noqa: E402
from src.exp.exp_forecast import Experiment  # noqa: E402
from src.utils.results import LABEL, code_version, present, write_result  # noqa: E402
from src.utils.tools import seed_everything  # noqa: E402

VARIANTS = {
    "default": [],
    "global": ["--dn_global", "1"],
    "dense": ["--dn_neighbours", "all"],
    "ci": ["--dn_backbone", "ci", "--pair_loss", "0"],
}
OOM = getattr(torch.cuda, "OutOfMemoryError", RuntimeError)          # torch < 1.13: a RuntimeError that says so
COLUMNS = ("time", "label", "dataset", "seq_len", "pred_len", "n_vars", "batch_size", "device", "gpu", "params", "trainable",
           "prepare_s", "steps", "train_ms", "epoch_s", "train_mb", "infer_ms", "infer_mb", "mse", "mae", "val_mse", "epochs",
           "train_secs", "status", "code", "args")


def batches(loader):
    """the batches of loader, again from the start when it is exhausted"""
    while True:
        yield from loader


def measure(args, opts, row):
    """fills row with the measurements of the model of args"""
    seed_everything(args.seed)
    exp = Experiment(args)
    net, device = exp.model, exp.device
    cuda = device.type == "cuda"

    def sync():
        if cuda:
            torch.cuda.synchronize()

    row.update(n_vars=args.enc_in, params=exp.n_params, device=device.type, gpu=torch.cuda.get_device_name(device) if cuda else "")
    if opts.fit:
        exp.train()
        row.update(exp.test(), **{k: exp.info.get(k) for k in ("val_mse", "epochs", "train_secs")})
    sync()
    t0 = time.perf_counter()
    optimizer = exp.setup()
    sync()
    row["prepare_s"] = time.perf_counter() - t0
    row["trainable"] = sum(p.numel() for p in net.parameters() if p.requires_grad)
    loader = make_loader(exp.data["train"], args.batch_size, True, args.num_workers)
    row["steps"] = len(loader)
    criterion = nn.MSELoss()
    net.train()
    it, times = batches(loader), []
    if cuda:
        torch.cuda.reset_peak_memory_stats(device)
    for i in range(opts.warmup + opts.iters):
        sync()
        t = time.perf_counter()
        x, y, m, s = next(it)
        exp.train_step(x, y, m, s, optimizer, criterion)
        sync()
        if i >= opts.warmup:
            times.append(time.perf_counter() - t)
    row["train_ms"] = 1000 * sum(times) / len(times)
    row["epoch_s"] = row["train_ms"] * row["steps"] / 1000
    if cuda:
        row["train_mb"] = torch.cuda.max_memory_allocated(device) / 2 ** 20
    optimizer.zero_grad(set_to_none=True)                              # the inference holds the model alone
    del optimizer
    net.eval()
    test = make_loader(exp.data["test"], args.test_batch_size or args.batch_size, False, args.num_workers)
    skip = min(5, max(0, len(test) - 1))
    if cuda:
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(device)
    times = []
    with torch.no_grad():
        for j, (x, y, m, s) in enumerate(test):
            if opts.infer_batches and j >= skip + opts.infer_batches:
                break
            x, m, s = x.to(device), m.to(device), s.to(device)
            sync()
            t = time.perf_counter()
            net(x, m, None, None, start=s)
            sync()
            if j >= skip:
                times.append(time.perf_counter() - t)
    row["infer_ms"] = 1000 * sum(times) / len(times) if times else None
    if cuda:
        row["infer_mb"] = torch.cuda.max_memory_allocated(device) / 2 ** 20
    row["status"] = "ok"


def main():
    argv = sys.argv[1:]
    extra = argv[argv.index("--") + 1:] if "--" in argv else []
    argv = argv[:argv.index("--")] if "--" in argv else argv
    parser = argparse.ArgumentParser(description="the cost of CloCo: parameters, training step, inference latency, memory")
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--pred_len", type=int, default=96)
    parser.add_argument("--variant", nargs="+", type=present, default=["default"], choices=list(VARIANTS))
    parser.add_argument("--n_vars", type=int, nargs="+", default=[0], help="the first N variables only (0: all)")
    parser.add_argument("--fit", type=int, default=0, help="1: train and test first (run.py), then time")
    parser.add_argument("--warmup", type=int, default=20, help="training steps before the timed ones")
    parser.add_argument("--iters", type=int, default=100, help="timed training steps")
    parser.add_argument("--infer_batches", type=int, default=0, help="at most this many timed test batches (0: all but the first 5)")
    parser.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda"])
    parser.add_argument("--data_dir", default="")
    parser.add_argument("--label", default="", help="the label of the rows (default: the variant)")
    parser.add_argument("--out", default=os.path.join(ROOT, "results", LABEL, "efficiency.tsv"))
    opts = parser.parse_args(argv)
    code = code_version(ROOT)
    for variant in opts.variant:
        for n in opts.n_vars:
            run_argv = ["--dataset", opts.dataset, "--pred_len", str(opts.pred_len), "--device", opts.device, "--n_vars", str(n)]
            run_argv += (["--data_dir", opts.data_dir] if opts.data_dir else []) + VARIANTS[variant] + extra
            args = parse_args(run_argv)
            if "--des" not in extra:
                args.des = "eff_" + variant
            if args.threads > 0:
                torch.set_num_threads(args.threads)
            row = {"time": time.strftime("%Y-%m-%d %H:%M:%S"), "label": opts.label or variant, "dataset": opts.dataset,
                   "seq_len": args.seq_len, "pred_len": opts.pred_len, "n_vars": n, "batch_size": args.batch_size,
                   "device": opts.device, "code": code, "args": vars(args)}
            try:
                measure(args, opts, row)
            except OOM as err:
                if "out of memory" not in str(err).lower():
                    raise
                row["status"] = "oom"
            write_result(opts.out, row, COLUMNS)
            print("{} {} H{} C{}: {} | params {} | prepare {} s | train {} ms/step, {} MB | infer {} ms/batch, {} MB".format(
                row["label"], opts.dataset, opts.pred_len, row.get("n_vars"), row["status"], row.get("params"),
                fmt(row.get("prepare_s"), 2), fmt(row.get("train_ms"), 2), fmt(row.get("train_mb"), 0), fmt(row.get("infer_ms"), 2),
                fmt(row.get("infer_mb"), 0)), flush=True)
            if torch.cuda.is_available():
                torch.cuda.empty_cache()


def fmt(value, digits):
    return "-" if value is None else "{:.{}f}".format(value, digits)


if __name__ == "__main__":
    main()
