"""Tables of the test results in results/results.tsv: MSE and MAE per dataset and horizon, and their mean.

    python scripts/results_table.py                   print the tables (seed 2021, joint training)
    python scripts/results_table.py --readme          also write them into README.md, between <!-- results --> and
                                                      <!-- /results -->
    python scripts/results_table.py --seed 2022 --dn_train twostage --file other.tsv
    python scripts/results_table.py --file results/results_gpu.tsv --device cuda
    python scripts/results_table.py --backbone ci --cycle 0          only the first version of DLTNet
    python scripts/results_table.py --file results/results_gpu_v3.tsv --anchor probe     only the third version
    python scripts/results_table.py --file results_gpu_v3b.tsv --des fredf         one label of a file
    python scripts/results_table.py --file results/results_gpu_v4.tsv --des global --global_attn 1

Reads the result rows; for a setting run more than once, the last row counts. Results of different devices are not
mixed, nor those of different configurations (--dn_backbone, --dn_cycle and its length, --dn_anchor, --dn_ncycle,
--freq_loss, --dn_shrink, --dn_global; rows without them come from the first version: ci, no cycle, no anchor, the MSE,
rows without --dn_anchor from the second, rows without the last two ran without them, and rows without day_len had a
cycle of a day, of 168 steps on ECL and Traffic, instead of the week): a file with more than one needs --device,
--backbone, --cycle, --anchor, --ncycle, --freq_loss, --shrink or --global_attn. Writes README.md only with --readme.
"""
import argparse
import csv
import json
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from src.data_provider.data_loader import DATASETS, LONG, SHORT


def configuration(row):
    """(backbone, cycle, anchor, ncycle, freq_loss, shrink, global) of a result row; rows of the first version have none of
    them: ("ci", "0", "none", "none", "0", "0", "0"), rows of the second version no anchor, earlier rows of the third no
    ncycle and no frequency loss, and rows from before --dn_shrink and --dn_global neither (off; --dn_shrink is also off
    without the anchor). cycle: "0" none, "week" a week shrunk toward a day and "day" a day (the rows that hold day_len),
    "1" the cycle of the rows before them (a day, 168 steps on ECL and Traffic), and the number of steps of a run with
    --cycle_len"""
    args = json.loads(row.get("args") or "{}")
    anchor = args.get("dn_anchor", "none")
    shrink = "{:g}".format(float(args.get("dn_shrink", 0) or 0)) if anchor == "probe" else "0"
    cycle = str(args.get("dn_cycle", 0))
    if cycle != "0" and "day_len" in args:
        steps = int(args.get("cycle_len", 0) or 0)
        day = int(args["day_len"])
        cycle = "week" if steps == 7 * day else "day" if steps == day else "0" if steps <= 1 else str(steps)
    return (args.get("dn_backbone", "ci"), cycle, anchor, args.get("dn_ncycle", "none"),
            "{:g}".format(float(args.get("freq_loss", 0))), shrink, str(int(args.get("dn_global", 0) or 0)))


def load(path, seed, dn_train, des, device, backbone="", cycle="", anchor="", ncycle="", freq="", shrink="", glob=""):
    """{(dataset, pred_len): (mse, mae)} of the matching rows, the last one per setting, and the devices and
    configurations of those rows"""
    out, devices, configs = {}, set(), set()
    with open(path, newline="") as f:
        for row in csv.DictReader(f, delimiter="\t"):
            config = configuration(row)
            if row["seed"] == str(seed) and row["dn_train"] == dn_train and row["des"] == des and device in ("", row["device"]) \
                    and backbone in ("", config[0]) and cycle in ("", config[1]) and anchor in ("", config[2]) and ncycle in ("", config[3]) \
                    and freq in ("", config[4]) and shrink in ("", config[5]) and glob in ("", config[6]):
                out[(row["dataset"], int(row["pred_len"]))] = (float(row["mse"]), float(row["mae"]))
                devices.add(row["device"])
                configs.add(config)
    return out, devices, configs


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


def describe(config):
    """the options of a configuration (--dn_ncycle, --freq_loss, --dn_shrink and --dn_global only when they are on)"""
    cycle = {"week": "1 (a week)", "day": "1 --cycle_week 0 (a day)", "1": "1 (a day, 168 steps on ECL and Traffic)", "0": "0"}.get(
        config[1], "1 --cycle_len " + config[1])
    text = "--dn_backbone {} --dn_cycle {} --dn_anchor {}".format(config[0], cycle, config[2])
    text += " --dn_ncycle {}".format(config[3]) if config[3] != "none" else ""
    text += " --freq_loss {}".format(config[4]) if config[4] != "0" else ""
    text += " --dn_shrink {}".format(config[5]) if config[5] != "0" else ""
    return text + (" --dn_global 1" if config[6] == "1" else "")


def main():
    parser = argparse.ArgumentParser(description="tables of results/results.tsv")
    parser.add_argument("--file", default=os.path.join(ROOT, "results", "results.tsv"))
    parser.add_argument("--seed", type=int, default=2021)
    parser.add_argument("--dn_train", default="joint")
    parser.add_argument("--des", default="")
    parser.add_argument("--device", default="", help="only the runs on this device (cpu, cuda); needed when the file holds both")
    parser.add_argument("--backbone", default="", help="only the runs with this --dn_backbone (ci, mixer, mamba)")
    parser.add_argument("--cycle", default="", help="only the runs with this cycle (0: none; week: a week shrunk toward a day; day: a "
                                                    "day, --cycle_week 0; 1: before them, a day, 168 steps on ECL and Traffic)")
    parser.add_argument("--anchor", default="", help="only the runs with this --dn_anchor (probe, none)")
    parser.add_argument("--ncycle", default="", help="only the runs with this --dn_ncycle (none, train, fit)")
    parser.add_argument("--freq_loss", default="", help="only the runs with this --freq_loss (0: the MSE, 0.8)")
    parser.add_argument("--shrink", default="", help="only the runs with this --dn_shrink (0: off, 15)")
    parser.add_argument("--global_attn", default="", help="only the runs with this --dn_global (0, 1)")
    parser.add_argument("--readme", action="store_true", help="write the tables into README.md")
    args = parser.parse_args()
    results, devices, configs = load(args.file, args.seed, args.dn_train, args.des, args.device, args.backbone, args.cycle, args.anchor, args.ncycle,
                                     "" if args.freq_loss == "" else "{:g}".format(float(args.freq_loss)),
                                     "" if args.shrink == "" else "{:g}".format(float(args.shrink)), args.global_attn)
    if len(devices) > 1:
        sys.exit("{} holds runs on {}: choose one device with --device".format(args.file, " and ".join(sorted(devices))))
    if len(configs) > 1:
        sys.exit("{} holds runs of {}: choose one with --backbone, --cycle, --anchor, --ncycle, --freq_loss, --shrink and --global_attn".format(
            args.file, " and ".join(describe(c) for c in sorted(configs))))
    about = ["device: {}".format(min(devices))] if devices else []
    about += [describe(min(configs))] if configs else []
    parts = ["Each cell gives MSE / MAE{}.".format(" ({})".format(", ".join(about)) if about else "")]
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
