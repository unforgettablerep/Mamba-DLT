"""Compare two labels of a result file setting by setting, on the validation split first.

    python scripts/compare_runs.py --file results/v6/main.tsv --new v6 --base_file results_gpu_v4.tsv --base v4
    python scripts/compare_runs.py --file results/v6/main.tsv --new v6 --base_file results_gpu_v5.tsv --base abl_f
    python scripts/compare_runs.py --file results/v6/ablation.tsv --new no_neighbours --base_file results/v6/main.tsv --base v6 --without Weather
    python scripts/compare_runs.py --file results_gpu_v4.tsv --base v4 --new day --as_is

Reads the TSV that run.py writes (rows with the columns val_mse and closed_form_val_mse); takes, for every dataset and
horizon, the last row of each label (--des; --base from --base_file if given). Prints the validation MSE of the closed-form
forecaster that the runs of --base and of --new started from (cf base, cf new), of --base and of --new and the change of
--new against --base, the same for the test MSE (development data: the validation change decides), and the mean changes
over the settings that both labels have, the datasets of --without left out (does a mean, and the decision it makes, hang
on one dataset?). The data rules of run.py became defaults after the first runs and change Weather only: a dagger marks its
settings where one run has them and the other has not, and --as_is reads its runs without them (Weather as the file is)
instead of the last ones, as the decisions before that were made. Writes nothing.
"""
import argparse
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from src.data_provider.data_loader import RULED  # noqa: E402
from src.utils.results import LABEL, present, read_rows, stored_args  # noqa: E402


def rules(row):
    """the data rules of a run: (--fill_sentinel, --clock_phase)"""
    args = stored_args(row)
    return int(args["fill_sentinel"]), int(args["clock_phase"])


def load(path, label, as_is=False):
    """{(dataset, pred_len): the last row} of a label; as_is: of Weather the last row without the data rules"""
    return {(row["dataset"], int(row["pred_len"])): row for row in read_rows(path)
            if row.get("des", "") == label and not (as_is and row["dataset"] in RULED and any(rules(row)))}


def number(row, key):
    value = row.get(key) or ""
    return float(value) if value else float("nan")


def main():
    parser = argparse.ArgumentParser(description="compare two labels of a result file")
    parser.add_argument("--file", default=os.path.join(ROOT, "results", LABEL, "main.tsv"))
    parser.add_argument("--base", type=present, required=True, help="label (--des) of the reference runs")
    parser.add_argument("--new", type=present, required=True, help="label (--des) of the variant")
    parser.add_argument("--base_file", default="", help="the file of --base, if not --file")
    parser.add_argument("--without", nargs="+", default=[], help="datasets left out of the comparison and its means")
    parser.add_argument("--as_is", action="store_true", help="of Weather, compare the runs without the data rules")
    args = parser.parse_args()
    base, new = load(args.base_file or args.file, args.base, args.as_is), load(args.file, args.new, args.as_is)
    unknown = sorted(set(args.without) - {k[0] for k in set(base) | set(new)})
    if unknown:
        raise SystemExit("--without {}: no rows of that dataset".format(" ".join(unknown)))
    keys = sorted(k for k in set(base) & set(new) if k[0] not in args.without)
    if not keys:
        raise SystemExit("no setting has rows of both labels in {}".format(" and ".join({args.base_file or args.file, args.file})))
    print("{:<10}{:>5} {:>9} {:>9} {:>9} {:>9} {:>8}   {:>9} {:>9} {:>8}".format(
        "dataset", "H", "cf base", "cf new", args.base[:9], args.new[:9], "val", args.base[:9], args.new[:9], "test"))
    val_changes, test_changes, mixed = [], [], False
    for key in keys:
        b, n = base[key], new[key]
        vb, vn, tb, tn = number(b, "val_mse"), number(n, "val_mse"), number(b, "mse"), number(n, "mse")
        dv, dt = 100 * (vn / vb - 1), 100 * (tn / tb - 1)
        if dv == dv:                                                   # not NaN: both rows have the validation column
            val_changes.append(dv)
        test_changes.append(dt)
        differ = key[0] in RULED and rules(b) != rules(n)
        mixed = mixed or differ
        print("{:<10}{:>5} {:>9.4f} {:>9.4f} {:>9.4f} {:>9.4f} {:>+7.2f}%   {:>9.4f} {:>9.4f} {:>+7.2f}%{}".format(
            key[0], key[1], number(b, "closed_form_val_mse"), number(n, "closed_form_val_mse"), vb, vn, dv, tb, tn, dt, " †" if differ else ""))
    mean = lambda xs: sum(xs) / len(xs) if xs else float("nan")  # noqa: E731
    print("mean change over {} settings: validation {:+.2f}% ({} with validation rows), test {:+.2f}%".format(
        len(keys), mean(val_changes), len(val_changes), mean(test_changes)))
    if mixed:
        print("† the two runs differ in the data rules (--fill_sentinel, --clock_phase)")


if __name__ == "__main__":
    main()
