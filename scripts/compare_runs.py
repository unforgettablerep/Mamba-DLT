"""Compare two labels of a result file setting by setting, on the validation split first.

    python scripts/compare_runs.py --file results/results_gpu_v3b.tsv --base v3 --new fredf
    python scripts/compare_runs.py --file results/results_gpu_v4.tsv --new v4 --base_file results/results_gpu_v3b.tsv --base fredf
    python scripts/compare_runs.py --file results/results_gpu_v4.tsv --base v4 --new day --without Weather

Reads the TSV that run.py writes (rows of this version, with the columns val_mse and anchor_val_mse); takes, for every
dataset and horizon, the last row of each label (--des; --base from --base_file if given). Prints the validation MSE of
the anchor of --base and of --new, of --base and of --new and the change of --new against --base, the same for the test
MSE (development data: the validation change decides), and the mean changes over the settings that both labels have,
the datasets of --without left out (does a mean, and the decision it makes, hang on one dataset?). Writes nothing.
"""
import argparse
import csv
import os

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def load(path, label):
    rows = {}
    with open(path) as f:
        for row in csv.DictReader(f, delimiter="\t"):
            if row.get("des", "") == label:
                rows[(row["dataset"], int(row["pred_len"]))] = row
    return rows


def number(row, key):
    value = row.get(key) or ""
    return float(value) if value else float("nan")


def main():
    parser = argparse.ArgumentParser(description="compare two labels of a result file")
    parser.add_argument("--file", default=os.path.join(ROOT, "results", "results.tsv"))
    parser.add_argument("--base", required=True, help="label (--des) of the reference runs")
    parser.add_argument("--new", required=True, help="label (--des) of the variant")
    parser.add_argument("--base_file", default="", help="the file of --base, if not --file")
    parser.add_argument("--without", nargs="+", default=[], help="datasets left out of the comparison and its means")
    args = parser.parse_args()
    base, new = load(args.base_file or args.file, args.base), load(args.file, args.new)
    unknown = sorted(set(args.without) - {k[0] for k in set(base) | set(new)})
    if unknown:
        raise SystemExit("--without {}: no rows of that dataset".format(" ".join(unknown)))
    keys = sorted(k for k in set(base) & set(new) if k[0] not in args.without)
    if not keys:
        raise SystemExit("no setting has rows of both labels in {}".format(" and ".join({args.base_file or args.file, args.file})))
    print("{:<10}{:>5} {:>9} {:>9} {:>9} {:>9} {:>8}   {:>9} {:>9} {:>8}".format(
        "dataset", "H", "anchor", "anchor", args.base[:9], args.new[:9], "val", args.base[:9], args.new[:9], "test"))
    val_changes, test_changes = [], []
    for key in keys:
        b, n = base[key], new[key]
        vb, vn, tb, tn = number(b, "val_mse"), number(n, "val_mse"), number(b, "mse"), number(n, "mse")
        dv, dt = 100 * (vn / vb - 1), 100 * (tn / tb - 1)
        if dv == dv:                                                   # not NaN: both rows have the validation column
            val_changes.append(dv)
        test_changes.append(dt)
        print("{:<10}{:>5} {:>9.4f} {:>9.4f} {:>9.4f} {:>9.4f} {:>+7.2f}%   {:>9.4f} {:>9.4f} {:>+7.2f}%".format(
            key[0], key[1], number(b, "anchor_val_mse"), number(n, "anchor_val_mse"), vb, vn, dv, tb, tn, dt))
    mean = lambda xs: sum(xs) / len(xs) if xs else float("nan")  # noqa: E731
    print("mean change over {} settings: validation {:+.2f}% ({} with validation rows), test {:+.2f}%".format(
        len(keys), mean(val_changes), len(val_changes), mean(test_changes)))


if __name__ == "__main__":
    main()
