"""The attention of DLTNet's neighbour mixer on finished runs, without training again.

    python scripts/attention_check.py --file results/v6/main.tsv --des v6 --device cuda --out results/v6/attention.tsv
    python scripts/attention_check.py --file results/v6/main.tsv --des v6 --dataset Weather --split val

Reads the result rows of the label --des (the last row of every setting), rebuilds every run from the arguments in its
row and loads its best checkpoint (src/exp/finished.py). On the windows of --split (default: test), it records the
attention weights of every mixer block (src/layers/DLTNet_mixer.py MixerBlock, before dropout) and averages them over
the windows, the variables, the heads and the blocks: the weight that a variable gives to itself (self), to the core
token (core) and to its neighbours, all of them (neighbours) and one by one, the most correlated first (n1 to n8);
self, core and neighbours sum to 1. Equal weights would give each of the k + 2 tokens 1 / (k + 2) (equal). Prints one
line per setting and, with --out, writes the rows to that tab-separated file, in place of its rows of the same settings;
test_mse is the test MSE of the run in its result row, which tells the runs of a setting apart. Runs without the mixer
(--dn_backbone ci) are skipped.
"""
import argparse
import os
import sys

import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from src.data_provider.data_loader import make_loader  # noqa: E402
from src.exp.finished import add_run_options, chosen_runs, load_run, run_args  # noqa: E402
from src.utils.results import LABEL, read_rows  # noqa: E402

RANKS = tuple("n{}".format(i) for i in range(1, 9))                    # the neighbours of a variable, the most correlated first
COLUMNS = ("dataset", "pred_len", "self", "core", "neighbours", "equal") + RANKS + ("test_mse",)


@torch.no_grad()
def attention(model, data, device, batch):
    """{name: mean weight} over the windows of data"""
    k = model.k if model.mixer.use_neighbours else 0
    if k > len(RANKS):
        raise SystemExit("--dn_k gives {} neighbours, this script names {}".format(k, len(RANKS)))
    total, count = 0, 0

    def record(a):                                                     # a [B, C, heads, 1 + k + G]
        nonlocal total, count
        total = total + a.double().mean(dim=2).sum(dim=(0, 1)).cpu()
        count += a.shape[0] * a.shape[1]

    for block in model.mixer.blocks:
        block.on_attention = record
    for x, y, m, s in make_loader(data, batch, False, 0):
        model(x.to(device), m.to(device), None, None, start=s.to(device))
    for block in model.mixer.blocks:
        block.on_attention = None
    w = (total / count).tolist()
    out = {"self": w[0], "core": sum(w[1 + k:]), "neighbours": sum(w[1:1 + k]), "equal": 1 / len(w)}
    out.update(zip(RANKS, w[1:1 + k]))
    return out


def main():
    parser = argparse.ArgumentParser(description="the attention of the neighbour mixer on finished runs")
    add_run_options(parser, os.path.join(ROOT, "results", LABEL, "main.tsv"))
    parser.add_argument("--split", default="test", choices=("train", "val", "test"))
    parser.add_argument("--out", default="", help="write the rows to this tab-separated file (its rows of other settings stay)")
    opts = parser.parse_args()
    rows = chosen_runs(opts)
    results = []
    for key in sorted(rows):
        args = run_args(rows[key], opts)
        if args.dn_backbone == "ci":
            print("{} {}: no mixer (--dn_backbone ci), skipped".format(*key))
            continue
        exp = load_run(args)
        row = {"dataset": key[0], "pred_len": key[1], "test_mse": rows[key]["mse"]}
        row.update(attention(exp.model, exp.data[opts.split], exp.device, opts.batch))
        results.append(row)
        print("{dataset} {pred_len}: itself {self:.3f}, core {core:.3f}, neighbours {neighbours:.3f} (equal weights {equal:.3f} each): ".format(**row)
              + " ".join("{:.3f}".format(row[r]) for r in RANKS if r in row), flush=True)
    if opts.out:
        table = {(r["dataset"], int(r["pred_len"])): r for r in read_rows(opts.out) + results}
        os.makedirs(os.path.dirname(os.path.abspath(opts.out)), exist_ok=True)
        with open(opts.out, "w") as f:
            f.write("\t".join(COLUMNS) + "\n")
            for key in sorted(table):
                f.write("\t".join(str(table[key].get(c, "")) for c in COLUMNS) + "\n")


if __name__ == "__main__":
    main()
