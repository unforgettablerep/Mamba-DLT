"""The attention of DLTNet's neighbour mixer on finished runs, without training again.

    python scripts/attention_check.py --file results/results_gpu_v4.tsv --des v4 --device cuda --out attention_v4.tsv
    python scripts/attention_check.py --file dev.tsv --des 'q8_*' --checkpoints dev/ckpt --split val
    python scripts/attention_check.py --file results/results_gpu_v4.tsv --des v4 --dataset Weather --out attention_v4.tsv

Reads the result rows of the label --des (the last row of every setting), rebuilds every run from the arguments in its
row and loads its best checkpoint (as scripts/shrink_check.py does). On the windows of --split (default: test), it
records the attention weights of every mixer block (src/layers/DLTNet_mixer.py MixerBlock, before dropout) and averages
them over the windows, the variables, the heads and the blocks: the weight that a variable gives to itself, to its
neighbours of every lag bucket (lag 0, 1, 2-3, 4-7, 8-15, 16-31, 32-48 steps) and to the core token, which sum to 1.
Beside every bucket's weight it gives the bucket's share of the neighbours, so that the two can be compared: a bucket
whose weight exceeds its share is attended more than its count of neighbours alone would give. Prints one line per
setting and, with --out, writes the rows to that tab-separated file, in place of its rows of the same settings; test_mse
is the test MSE of the run in its result row, which tells the runs of a setting apart. Runs without the mixer
(--dn_backbone ci) are skipped.
"""
import argparse
import os
import sys

import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "scripts"))

from run import parse_args  # noqa: E402
from shrink_check import finished  # noqa: E402
from src.data_provider.data_loader import make_loader  # noqa: E402
from src.exp.exp_forecast import Experiment, checkpoint_name  # noqa: E402
from src.utils.results import read_rows, stored_args  # noqa: E402

BUCKETS = ("lag0", "lag1", "lag2_3", "lag4_7", "lag8_15", "lag16_31", "lag32_48")
COLUMNS = ("dataset", "pred_len", "self", "core") + BUCKETS + tuple("share_" + b for b in BUCKETS) + ("test_mse",)


def run_args(row, opts):
    """the arguments of a finished run, from its result row (options of run.py only), on --device"""
    known = vars(parse_args(["--dataset", row["dataset"]]))
    argv = []
    for key, value in stored_args(row).items():
        if key in known and value is not None:
            argv += ["--" + key, str(int(value) if isinstance(value, bool) else value)]
    args = parse_args(argv)
    args.device = opts.device
    args.checkpoints = opts.checkpoints or args.checkpoints
    args.data_dir = opts.data_dir or args.data_dir
    return args


@torch.no_grad()
def attention(model, data, device, batch):
    """{name: mean weight} over the windows of data, and the share of the neighbours in every bucket"""
    nb = model.mixer.n_buckets
    if nb != len(BUCKETS):
        raise SystemExit("--dlt_L gives {} lag buckets, this script names {}".format(nb, len(BUCKETS)))
    total = torch.zeros(nb + 2, dtype=torch.float64)                   # the buckets, the variable itself, the core
    seen = {"count": 0, "share": None}

    def record(a, bucket):                                             # a [B, C, heads, 1 + k + G], bucket [C, 1 + k]
        n = bucket.shape[1]
        w = a.double().mean(dim=2).cpu()                               # mean over the heads: [B, C, 1 + k + G]
        b = bucket.cpu()
        total[:nb + 1].index_add_(0, b.flatten(), w[..., :n].sum(0).flatten())
        total[nb + 1] += float(w[..., n:].sum())
        seen["count"] += w.shape[0] * w.shape[1]
        if seen["share"] is None:
            seen["share"] = torch.bincount(b[:, 1:].flatten(), minlength=nb).double() / b[:, 1:].numel()

    for block in model.mixer.blocks:
        block.on_attention = record
    for x, y, m, s in make_loader(data, batch, False, 0):
        model(x.to(device), m.to(device), None, None, start=s.to(device))
    for block in model.mixer.blocks:
        block.on_attention = None
    mean = total / seen["count"]
    out = {"self": float(mean[nb]), "core": float(mean[nb + 1])}
    out.update({name: float(mean[i]) for i, name in enumerate(BUCKETS)})
    out.update({"share_" + name: float(seen["share"][i]) for i, name in enumerate(BUCKETS)})
    return out


def main():
    parser = argparse.ArgumentParser(description="the attention of the neighbour mixer on finished runs")
    parser.add_argument("--file", default=os.path.join(ROOT, "results", "results.tsv"))
    parser.add_argument("--des", required=True, help="label of the runs (fnmatch pattern)")
    parser.add_argument("--dataset", nargs="+", default=None, help="only these datasets")
    parser.add_argument("--split", default="test", choices=("train", "val", "test"))
    parser.add_argument("--checkpoints", default="", help="directory of the checkpoints (default: the runs' own)")
    parser.add_argument("--data_dir", default="", help="directory of the data (default: the runs' own)")
    parser.add_argument("--device", default="auto")
    parser.add_argument("--batch", type=int, default=64)
    parser.add_argument("--out", default="", help="write the rows to this tab-separated file (its rows of other settings stay)")
    opts = parser.parse_args()
    rows = finished(opts.file, opts.des)
    if opts.dataset:
        rows = {k: v for k, v in rows.items() if k[0] in opts.dataset}
    if not rows:
        raise SystemExit("no rows with --des '{}' in {}".format(opts.des, opts.file))
    results = []
    for key in sorted(rows):
        args = run_args(rows[key], opts)
        if args.dn_backbone == "ci":
            print("{} {}: no mixer (--dn_backbone ci), skipped".format(*key))
            continue
        exp = Experiment(args)
        model = exp.model
        model.load_state_dict(torch.load(os.path.join(args.checkpoints, checkpoint_name(args)), map_location=exp.device))
        model.eval()
        row = {"dataset": key[0], "pred_len": key[1], "test_mse": rows[key]["mse"]}
        row.update(attention(model, exp.data[opts.split], exp.device, opts.batch))
        results.append(row)
        print("{dataset} {pred_len}: itself {self:.3f}, core {core:.3f}; neighbours ".format(**row) + ", ".join(
            "{} {:.3f} ({:.0%} of them)".format(b, row[b], row["share_" + b]) for b in BUCKETS if row["share_" + b] > 0), flush=True)
    if opts.out:
        table = {(r["dataset"], int(r["pred_len"])): r for r in read_rows(opts.out) + results}
        with open(opts.out, "w") as f:
            f.write("\t".join(COLUMNS) + "\n")
            for key in sorted(table):
                f.write("\t".join(str(table[key].get(c, "")) for c in COLUMNS) + "\n")


if __name__ == "__main__":
    main()
