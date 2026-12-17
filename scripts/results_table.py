"""Tables of the test results in results/results.tsv: MSE and MAE per dataset and horizon, and their mean.

    python scripts/results_table.py                   print the tables (seed 2021, joint training)
    python scripts/results_table.py --readme          also write them into README.md, between <!-- results --> and
                                                      <!-- /results -->
    python scripts/results_table.py --seed 2022 --dn_train twostage --file other.tsv
    python scripts/results_table.py --file results/results_gpu.tsv --device cuda

Reads the result rows; for a setting run more than once, the last row counts. Results of different devices are not
mixed: a file with runs on more than one device needs --device. Writes README.md only with --readme.
"""
import argparse
import csv
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from src.data_provider.data_loader import DATASETS, LONG, SHORT


def load(path, seed, dn_train, des, device):
    """{(dataset, pred_len): (mse, mae)} of the matching rows, the last one per setting, and the devices of those rows"""
    out, devices = {}, set()
    with open(path, newline="") as f:
        for row in csv.DictReader(f, delimiter="\t"):
            if row["seed"] == str(seed) and row["dn_train"] == dn_train and row["des"] == des and device in ("", row["device"]):
                out[(row["dataset"], int(row["pred_len"]))] = (float(row["mse"]), float(row["mae"]))
                devices.add(row["device"])
    return out, devices


def table(results, horizons):
    names = [n for n, spec in DATASETS.items() if spec[3] == horizons and any((n, h) in results for h in horizons)]
    if not names:
        return ""
    lines = ["| Dataset | " + " | ".join(str(h) for h in horizons) + " | Mean |", "| --- |" + " ---: |" * (len(horizons) + 1)]
    for name in names:
        cells = [results.get((name, h)) for h in horizons]
        mean = "{:.3f} / {:.3f}".format(*(sum(c[i] for c in cells) / len(cells) for i in (0, 1))) if all(cells) else ""
        lines.append("| {} | {} | {} |".format(name, " | ".join("{:.3f} / {:.3f}".format(*c) if c else "" for c in cells), mean))
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description="tables of results/results.tsv")
    parser.add_argument("--file", default=os.path.join(ROOT, "results", "results.tsv"))
    parser.add_argument("--seed", type=int, default=2021)
    parser.add_argument("--dn_train", default="joint")
    parser.add_argument("--des", default="")
    parser.add_argument("--device", default="", help="only the runs on this device (cpu, cuda); needed when the file holds both")
    parser.add_argument("--readme", action="store_true", help="write the tables into README.md")
    args = parser.parse_args()
    results, devices = load(args.file, args.seed, args.dn_train, args.des, args.device)
    if len(devices) > 1:
        sys.exit("{} holds runs on {}: choose one device with --device".format(args.file, " and ".join(sorted(devices))))
    parts = ["Each cell gives MSE / MAE{}.".format(" (device: {})".format(min(devices)) if devices else "")]
    for horizons in (LONG, SHORT):
        t = table(results, horizons)
        if t:
            parts.append(t)
    missing = [n for n, spec in DATASETS.items() if not all((n, h) in results for h in spec[3])]
    if missing:
        parts.append("Not finished yet: {}.".format(", ".join(missing)))
    text = "\n\n".join(parts)
    print(text)
    if args.readme:
        path = os.path.join(ROOT, "README.md")
        readme = open(path).read()
        start, end = "<!-- results -->\n", "<!-- /results -->"
        i, j = readme.index(start) + len(start), readme.index(end)
        with open(path, "w") as f:
            f.write(readme[:i] + text + "\n" + readme[j:])
        print("README.md updated")


if __name__ == "__main__":
    main()
