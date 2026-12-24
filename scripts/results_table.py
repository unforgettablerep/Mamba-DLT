"""Tables of the test results of a result file: MSE and MAE per dataset and horizon, and their mean.

    python scripts/results_table.py                                      results/v6/main.tsv, label v6, seed 2021
    python scripts/results_table.py --readme                             also write them into README.md, between
                                                                         <!-- results --> and <!-- /results -->
    python scripts/results_table.py --file results/v6/runs.tsv           your own runs (run.py without --des)
    python scripts/results_table.py --file results_gpu_v4.tsv --des v4   one label of a file (here: the version with the lags)
    python scripts/results_table.py --file results/results.tsv --backbone ci --cycle 0       only the first version
    python scripts/results_table.py --file results_gpu_v3.tsv --closed_form probe            only the third version

Reads the result rows; for a setting run more than once, the last row counts. Results of different devices are not
mixed, nor those of different configurations (--dn_backbone, --dn_cycle and its length, --dn_closed_form, --dn_ncycle,
--freq_loss, --dn_shrink, --dn_global; rows without them come from the first version: ci, no cycle, no closed form, the
MSE, rows without --dn_closed_form from the second, rows without the last two ran without them, and rows without day_len
had a cycle of a day, of 168 steps on ECL and Traffic, instead of the week; and the versions with the lags, until 23
December 2026, apart from the one without): a file with more than one needs --device, --backbone, --cycle, --closed_form,
--ncycle, --freq_loss, --shrink, --global_attn or --lags. Writes README.md only with --readme.
"""
import argparse
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from src.data_provider.data_loader import DATASETS, LONG, SHORT
from src.utils.results import LABEL, present, read_rows, stored_args, with_lags

MAIN = os.path.join(ROOT, "results", LABEL, "main.tsv")                # the runs of the configuration (scripts/experiments.py main)


def label_of(path, des):
    """the label --des of the runs to read from path; by default that of the configuration in its own file, none in another"""
    return des if des is not None else LABEL if os.path.abspath(path) == MAIN else ""


def configuration(row):
    """(backbone, cycle, closed_form, ncycle, freq_loss, shrink, global, lags) of a result row; rows of the first version have
    none of them: ("ci", "0", "none", "none", "0", "0", "0", "1"), rows of the second version no closed form, earlier rows of
    the third no ncycle and no frequency loss, and rows from before --dn_shrink and --dn_global neither (off; --dn_shrink is
    also off without the closed form). cycle: "0" none, "week" a week shrunk toward a day and "day" a day (the rows that hold
    day_len), "1" the cycle of the rows before them (a day, 168 steps on ECL and Traffic), and the number of steps of a
    run with --cycle_len; lags: "1" a version with the lags and the transfer, "0" the one without"""
    args = stored_args(row)
    closed_form = args.get("dn_closed_form", "none")
    shrink = "{:g}".format(float(args.get("dn_shrink", 0) or 0)) if closed_form == "probe" else "0"
    cycle = str(args.get("dn_cycle", 0))
    if cycle != "0" and "day_len" in args:
        steps = int(args.get("cycle_len", 0) or 0)
        day = int(args["day_len"])
        cycle = "week" if steps == 7 * day else "day" if steps == day else "0" if steps <= 1 else str(steps)
    return (args.get("dn_backbone", "ci"), cycle, closed_form, args.get("dn_ncycle", "none"),
            "{:g}".format(float(args.get("freq_loss", 0))), shrink, str(int(args.get("dn_global", 0) or 0)), "1" if with_lags(row) else "0")


def load(path, seed, des, device, *wanted):
    """{(dataset, pred_len): (mse, mae)} of the rows of a seed, label and device ("": any) whose configuration has the wanted
    values ("": any), the last one per setting, and the devices and configurations of those rows"""
    if not os.path.exists(path):
        sys.exit("{} does not exist{}".format(path, " yet: python scripts/experiments.py main trains the configuration" if path == MAIN else ""))
    out, devices, configs = {}, set(), set()
    for row in read_rows(path):
        config = configuration(row)
        if row["seed"] == str(seed) and row["des"] == des and device in ("", row["device"]) and all(w in ("", c) for w, c in zip(wanted, config)):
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
    text = "--dn_backbone {} --dn_cycle {} --dn_closed_form {}".format(config[0], cycle, config[2])
    text += " --dn_ncycle {}".format(config[3]) if config[3] != "none" else ""
    text += " --freq_loss {}".format(config[4]) if config[4] != "0" else ""
    text += " --dn_shrink {}".format(config[5]) if config[5] != "0" else ""
    text += " --dn_global 1" if config[6] == "1" else ""
    return text + (", with the lags" if config[7] == "1" else "")


def main():
    parser = argparse.ArgumentParser(description="tables of the test results of a result file")
    parser.add_argument("--file", default=MAIN)
    parser.add_argument("--seed", type=int, default=2021)
    parser.add_argument("--des", type=present, default=None, help="label of the runs (default: {} in the default file, none in another)".format(LABEL))
    parser.add_argument("--device", default="", help="only the runs on this device (cpu, cuda); needed when the file holds both")
    parser.add_argument("--backbone", default="", help="only the runs with this --dn_backbone (ci, mixer, mamba)")
    parser.add_argument("--cycle", default="", help="only the runs with this cycle (0: none; week: a week shrunk toward a day; day: a "
                                                    "day, --cycle_week 0; 1: before them, a day, 168 steps on ECL and Traffic)")
    parser.add_argument("--closed_form", "--anchor", default="", help="only the runs with this --dn_closed_form (probe, none)")
    parser.add_argument("--ncycle", default="", help="only the runs with this --dn_ncycle (none, train, fit)")
    parser.add_argument("--freq_loss", default="", help="only the runs with this --freq_loss (0: the MSE, 0.8)")
    parser.add_argument("--shrink", default="", help="only the runs with this --dn_shrink (0: off, 15)")
    parser.add_argument("--global_attn", default="", help="only the runs with this --dn_global (0, 1)")
    parser.add_argument("--lags", default="", choices=("", "0", "1"), help="only the runs of the version without the lags (0) or with them (1)")
    parser.add_argument("--readme", action="store_true", help="write the tables into README.md")
    args = parser.parse_args()
    results, devices, configs = load(args.file, args.seed, label_of(args.file, args.des), args.device, args.backbone, args.cycle, args.closed_form, args.ncycle,
                                     "" if args.freq_loss == "" else "{:g}".format(float(args.freq_loss)),
                                     "" if args.shrink == "" else "{:g}".format(float(args.shrink)), args.global_attn, args.lags)
    if len(devices) > 1:
        sys.exit("{} holds runs on {}: choose one device with --device".format(args.file, " and ".join(sorted(devices))))
    if len(configs) > 1:
        sys.exit("{} holds runs of {}: choose one with --backbone, --cycle, --closed_form, --ncycle, --freq_loss, --shrink, --global_attn and --lags".format(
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
