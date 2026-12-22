"""Markdown tables of the experiments of scripts/experiments.py.

    python scripts/experiment_tables.py ablation       variants against the configuration: test MSE per dataset, mean changes
    python scripts/experiment_tables.py sensitivity    test MSE at horizon 96 for every value of every swept option
    python scripts/experiment_tables.py robustness     the change of the test MSE under every perturbation and level
    python scripts/experiment_tables.py efficiency     the cost beside the baselines of the paperlib framework; the scaling
    python scripts/experiment_tables.py seeds          the spread of the main results over seeds
    python scripts/experiment_tables.py kappa          the curve of kappa on the checkpoints of v4

The files are those that scripts/experiments.py writes (results/ by default; --base_file the runs of the configuration,
results_gpu_v4.tsv at the repository root or under results/). A test MSE per dataset is the mean over its horizons, as
in the main results; a change between two runs is the mean over the settings of the relative change, the rule by which
the configuration was selected (validation decides, test is shown). Every file is read with the last row of a key.
--without leaves datasets out of every table and its means: does a conclusion hang on one dataset? The data rules of
run.py became defaults after the first runs, so the Weather results from before them are left out, and a line under the
table says how many; a variant without a new Weather run is compared on the other 48 settings.
"""
import argparse
import json
import os
import statistics
import sys
from collections import defaultdict

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "scripts"))

from experiments import (ABLATION, ABLATION_GROUPS, ALL, DEFAULTS, EFFICIENCY_PROTOCOL, EFFICIENCY_SCALING, EFFICIENCY_VARIANTS,  # noqa: E402
                         IN_V4, SENSITIVITY_DATASETS, SWEEPS, horizons, n_vars, sweep_label, value_label)
from src.utils.results import read_rows, same_run, superseded  # noqa: E402

DASH = "—"
WITHOUT = set()                                                        # --without: datasets left out of every table and mean
OLD = []                                                               # (dataset, result) of the runs from before the data rules


def base_path(path):
    """the file, or the copy at the repository root when results/ has none"""
    if os.path.exists(path):
        return path
    alt = os.path.join(ROOT, os.path.basename(path))
    return alt if os.path.exists(alt) else path


def kept_rows(path):
    """the rows of a TSV, those of the datasets of --without left out"""
    return [r for r in read_rows(path) if r.get("dataset") not in WITHOUT]


def last_rows(path, fields, keep=None):
    """{key: the last row with that key} of a TSV; key the tuple of fields"""
    out = {}
    for r in kept_rows(path):
        if keep is None or keep(r):
            out[tuple(r.get(f, "") for f in fields)] = r
    return out


def last_runs(path, label, seed="2021"):
    """{(dataset, pred_len): its last row} of a label and seed"""
    return {(r["dataset"], int(r["pred_len"])): r for r in kept_rows(path) if r.get("des") == label and r.get("seed", seed) == seed}


def runs(path, label, seed="2021"):
    """last_runs without the runs from before the data rules"""
    last = last_runs(path, label, seed)
    OLD.extend((ds, label) for (ds, _), r in last.items() if superseded(r))
    return {k: r for k, r in last.items() if not superseded(r)}


def of_today(rows, last, name, mse):
    """the rows ({key: row}) that score the runs of today: left out are those of a setting whose last run (last, of last_runs)
    is from before the data rules, or has another test MSE than the run that they scored (mse(row); None: the row does not
    tell). The rows of a setting without a run stay"""
    old = set()
    for r in rows.values():
        setting = (r["dataset"], int(r["pred_len"]))
        run = last.get(setting)
        if run and (superseded(run) or (mse(r) is not None and not same_run(mse(r), run["mse"]))):
            old.add(setting)
    OLD.extend((ds, name) for ds, _ in sorted(old))
    return {k: r for k, r in rows.items() if (r["dataset"], int(r["pred_len"])) not in old}


def kappa_rows(o):
    """{(dataset, pred_len, kappa): row} of the curve of kappa on the checkpoints of the configuration; at its own kappa the
    test MSE is that of the run"""
    rows = last_rows(o.kappa_file, ("dataset", "pred_len", "kappa"), lambda r: r["label"] == o.base)
    return of_today(rows, last_runs(base_path(o.base_file), o.base), "the curve of kappa",
                    lambda r: r["test_mse"] if num(r["kappa"]) == DEFAULTS["dn_shrink"] else None)


def num(x):
    try:
        return float(x)
    except (TypeError, ValueError):
        return None


def mean(xs):
    xs = [x for x in xs if x is not None]
    return sum(xs) / len(xs) if xs else None


def table(header, rows, align=None):
    align = align or ["---"] + ["---:"] * (len(header) - 1)
    lines = ["| " + " | ".join(header) + " |", "| " + " | ".join(align) + " |"]
    lines += ["| " + " | ".join(str(c) for c in row) + " |" for row in rows]
    return "\n".join(lines)


def f4(x):
    return DASH if x is None else "{:.4f}".format(x)


def pct(x, digits=2):
    return DASH if x is None else "{:+.{}f}%".format(x, digits)


def dataset_mse(rows, dataset, key="mse"):
    """the mean over the horizons of a dataset of rows[(dataset, h)][key], None unless every horizon is there"""
    vals = [num(rows[(dataset, h)].get(key)) if (dataset, h) in rows else None for h in horizons(dataset)]
    return None if None in vals else sum(vals) / len(vals)


def changes(new, base, key="val_mse", base_key=None):
    """(mean relative change in %, lower on, settings) over the settings of both"""
    common = [s for s in new if s in base and num(new[s].get(key)) and num(base[s].get(base_key or key))]
    d = [100 * (num(new[s][key]) / num(base[s][base_key or key]) - 1) for s in common]
    return (mean(d), sum(x < 0 for x in d), len(d)) if d else (None, 0, 0)


def ablation(o):
    base_file = base_path(o.base_file)
    base = runs(base_file, o.base)
    if not base:
        raise SystemExit("no runs {} in {}".format(o.base, base_file))
    datasets = [d for d in ALL if dataset_mse(base, d) is not None]
    header = ["Variant"] + datasets + ["Δval", "lower", "Δtest", "settings"]
    rows = [["DLTNet ({})".format(o.base)] + [f4(dataset_mse(base, d)) for d in datasets] + ["0", DASH, "0", str(len(base))]]
    missing = []
    for letter in ABLATION_GROUPS:
        what = ABLATION[letter][1]
        label = IN_V4.get(letter, "abl_" + letter)
        var = runs(base_file if letter in IN_V4 else o.file, label)
        name = "({}) {}".format(letter, what)
        if not var and letter == "k":                                     # without training: kappa 0 on the checkpoints of v4
            kap = kappa_rows(o)
            var = {(d, int(h)): {"mse": r["test_mse"], "val_mse": r["val_mse"]} for (d, h, k), r in kap.items() if num(k) == 0}
            ref = {(d, int(h)): {"mse": r["test_mse"], "val_mse": r["val_mse"]} for (d, h, k), r in kap.items()
                   if num(k) == DEFAULTS["dn_shrink"]}
            name += ", on the checkpoints of {}".format(o.base)
        else:
            ref = base
        if not var:
            missing.append(letter)
            continue
        dv, lower, n = changes(var, ref)
        dt = changes(var, ref, "mse")[0]
        rows.append([name] + [f4(dataset_mse(var, d)) for d in datasets] + [pct(dv), "{} of {}".format(lower, n), pct(dt), str(n)])
    print("Test MSE per dataset (mean over its horizons); Δval, Δtest: the mean relative change against DLTNet over the "
          "settings both have (positive: worse); lower: the settings with a lower validation MSE.\n")
    print(table(header, rows))
    if missing:
        print("\nNot run yet: {}.".format(", ".join("({}) {}".format(v, ABLATION[v][1]) for v in missing)))


def sensitivity(o):
    rows = last_rows(o.file, ("des", "dataset", "seed"))
    if not rows:
        raise SystemExit("no rows in {}".format(o.file))
    by = defaultdict(list)                                                 # (label, dataset): [rows of the seeds]
    for (label, ds, seed), r in rows.items():
        by[(label, ds)].append(r)
    datasets = [d for d in list(SENSITIVITY_DATASETS) + [d for d in ALL if d not in SENSITIVITY_DATASETS] if any(k[1] == d for k in by)]
    seeds = sorted({k[2] for k in rows})
    print("Test MSE at horizon {} ({}); the last two columns: the mean change of the test and of the validation MSE against "
          "the configuration (*) over the datasets.\n".format(
              next(iter(rows.values()))["pred_len"],
              "mean over the seeds {} ± their standard deviation".format(", ".join(seeds)) if len(seeds) > 1 else "seed " + seeds[0]))

    def cell(label, ds, key="mse"):
        vals = [num(r.get(key)) for r in by.get((label, ds), [])]
        vals = [v for v in vals if v is not None]
        if not vals:
            return None, DASH
        m = sum(vals) / len(vals)
        return m, "{:.4f}{}".format(m, " ± {:.4f}".format(statistics.stdev(vals)) if len(vals) > 1 else "")

    for option, values in SWEEPS.items():
        labels = {(v, d): sweep_label(option, v, d) for v in values for d in datasets}
        if not any(l != "sens_default" and any(k[0] == l for k in by) for l in labels.values()):
            continue
        out, same = [], False
        for v in values:
            cells, dt, dv = [], [], []
            for d in datasets:
                m, text = cell(labels[(v, d)], d)
                if labels[(v, d)] == "sens_default" and v != DEFAULTS[option] and m is not None:
                    text, same = text + " †", True                        # k above C - 1: the configuration
                ref, _ = cell("sens_default", d)
                mv, _ = cell(labels[(v, d)], d, "val_mse")
                rv, _ = cell("sens_default", d, "val_mse")
                cells.append(text)
                if m is not None and ref:
                    dt.append(100 * (m / ref - 1))
                if mv is not None and rv:
                    dv.append(100 * (mv / rv - 1))
            star = "*" if v == DEFAULTS[option] else ""
            out.append([value_label(v) + star] + cells + [pct(mean(dt)), pct(mean(dv))])
        print("**--{}**{}\n".format(option, " (T = 48 with L = 47)" if option == "seq_len" else ""))
        print(table([option] + datasets + ["Δtest", "Δval"], out))
        if same:
            print("\n† the configuration itself: k is at most C - 1, the number of the other variables")
        print()


def robustness(o):
    rows = last_rows(o.file, ("label", "dataset", "pred_len", "mode", "level"))
    if not rows:
        raise SystemExit("no rows in {}".format(o.file))
    labels = o.labels or sorted({k[0] for k in rows})
    today = {}
    for label in labels:                                                   # the clean MSE of a row is the test MSE of its run
        last = last_runs(o.ablation_file if label.startswith("abl_") else base_path(o.base_file), label)
        today.update(of_today({k: r for k, r in rows.items() if k[0] == label}, last, "the robustness of " + label, lambda r: r["clean_mse"]))
    rows = today
    modes = [m for m in ("noise", "missing", "outage", "delay") if any(k[3] == m for k in rows)]
    cases = [(m, lv) for m in modes for lv in sorted({num(k[4]) for k in rows if k[3] == m})]

    def change(label, d, mode, lv, kept=False):                            # mean over the horizons of the relative change
        xs = [num(r["change_kept" if kept else "change"]) for k, r in rows.items()
              if k[:2] == (label, d) and k[3] == mode and num(k[4]) == lv]
        return mean([x for x in xs if x is not None])

    def lines(cols, cell, clean):
        out = [["clean (MSE)"] + [f4(clean(c)) for c in cols]]
        for mode, lv in cases:
            out.append(["{} {:g}".format(mode, lv)] + [pct(cell(c, mode, lv, False), 1) for c in cols])
            if mode == "outage":
                out.append(["outage {:g}, kept".format(lv)] + [pct(cell(c, mode, lv, True), 1) for c in cols])
        return out

    def clean_mse(label, d):
        return mean([num(r["mse"]) for k, r in rows.items() if k[:2] == (label, d) and k[3] == "clean"])

    print("The change of the test MSE against the clean windows (mean over the horizons of the relative changes); outage, "
          "kept: over the variables that did not fail, against the clean windows on the same values.\n")
    if len(labels) > 1:
        common = [d for d in ALL if all(any(k[:2] == (label, d) for k in rows) for label in labels)]
        if common:
            print("**Mean over the datasets that every label has: {}**\n".format(", ".join(common)))
            print(table(["Perturbation"] + labels, lines(
                labels, lambda label, mode, lv, kept: mean([change(label, d, mode, lv, kept) for d in common]),
                lambda label: mean([clean_mse(label, d) for d in common]))))
            print()
    for label in labels:
        datasets = [d for d in ALL if any(k[0] == label and k[1] == d for k in rows)]
        print("**{}**\n".format(label))
        print(table(["Perturbation"] + datasets, lines(datasets, lambda d, mode, lv, kept: change(label, d, mode, lv, kept),
                                                        lambda d: clean_mse(label, d))))
        print()


def efficiency(o):
    ours = last_rows(o.file, ("label", "dataset", "pred_len", "n_vars", "batch_size"))
    if not ours:
        raise SystemExit("no rows in {}".format(o.file))
    last = {}                                                              # the last record of a model (the files are appended to)
    if o.baselines:
        for name in sorted(os.listdir(o.baselines)):
            if name.endswith(".jsonl"):
                with open(os.path.join(o.baselines, name)) as f:
                    for line in f:
                        if line.strip():
                            r = json.loads(line)
                            last[(r["dataset"], int(r["pred_len"]), int(r.get("batch_size") or 16), r["model"])] = r
    base = defaultdict(list)
    for (ds, h, batch, model), r in last.items():
        if batch == 16:
            base[(ds, h)].append(r)
    gpus = sorted({r["gpu"] for r in ours.values() if r.get("gpu")})
    print("GPU of these rows: {}. The baselines of the paperlib framework were timed on the GPU of its runs; compare on the "
          "same GPU only.\n".format(", ".join(gpus) or "none (CPU)"))
    header = ["Model", "Params", "Train (ms/step)", "Inference (ms/batch)", "Memory (MB)", "MSE"]
    for ds, h in EFFICIENCY_PROTOCOL:
        r = ours.get(("dltnet", ds, str(h), str(n_vars(ds)), "16"))
        out = []
        if r:
            out.append(["DLTNet", r["params"], f2(r["train_ms"]), f2(r["infer_ms"]), f0(r["train_mb"]), f4(num(r["mse"]))])
        for b in sorted(base.get((ds, h), []), key=lambda b: b["model"]):
            m = b.get("metrics", {})
            out.append([b["model"], m.get("params", DASH), f2(m.get("train_time_ms_per_iter")), f2(m.get("inference_time_ms_per_iter")),
                        f0(m.get("avg_gpu_mem_allocated_mb")), f4(num(m.get("mse")))])
        if out:
            print("**{} {}, batch 16, 10 epochs**\n".format(ds, h))
            print(table(header, out))
            print()
    for ds, h in EFFICIENCY_SCALING:
        sizes = sorted({int(k[3]) for k in ours if k[1] == ds and k[2] == str(h) and k[4] == "32"})
        if not sizes:
            continue
        out = []
        for c in sizes:
            cells = []
            for v in EFFICIENCY_VARIANTS:
                r = ours.get((v, ds, str(h), str(c), "32"))
                cells.append(DASH if r is None else "oom" if r["status"] == "oom" else "{} / {}".format(f2(r["train_ms"]), f0(r["train_mb"])))
            out.append([str(c)] + cells)
        print("**{} {}, batch 32: training step (ms) / peak memory (MB) by the number of variables C**\n".format(ds, h))
        print(table(["C"] + list(EFFICIENCY_VARIANTS), out))
        print()


def seeds(o):
    per = defaultdict(dict)                                                # dataset: {seed: mean test MSE}
    for path in o.files:
        rows = last_rows(base_path(path), ("dataset", "pred_len", "seed"), lambda r: r.get("des") == o.des)
        by_seed = defaultdict(dict)
        for (d, h, s), r in rows.items():
            by_seed[s][(d, int(h))] = r
        for s, rs in by_seed.items():
            for d in ALL:
                m = dataset_mse(rs, d)
                if m is not None:
                    per[d][s] = m
    out = []
    for d in ALL:
        if per[d]:
            vals = list(per[d].values())
            out.append([d, ", ".join(sorted(per[d])), f4(statistics.fmean(vals)), f4(statistics.stdev(vals)) if len(vals) > 1 else DASH,
                        f4(min(vals)), f4(max(vals))])
    print("Test MSE per dataset (mean over its horizons) over the seeds of label {}.\n".format(o.des))
    print(table(["Dataset", "Seeds", "Mean", "Std", "Min", "Max"], out, ["---", "---"] + ["---:"] * 4))


def kappa(o):
    rows = kappa_rows(o)
    if not rows:
        raise SystemExit("no rows of label {} in {}".format(o.base, o.kappa_file))
    mse = {(d, int(h), num(k)): (num(r["val_mse"]), num(r["test_mse"])) for (d, h, k), r in rows.items()}
    kappas = sorted({k for _, _, k in mse})
    datasets = [d for d in ALL if any(key[0] == d for key in mse)]

    def change(d, k, i):                                                   # i 0: validation, 1: test; against kappa 0
        return mean([100 * (mse[key][i] / mse[(d, key[1], 0.0)][i] - 1) for key in mse
                     if key[0] == d and key[2] == k and (d, key[1], 0.0) in mse])

    out = []
    for k in kappas:
        out.append(["{:g}{}".format(k, "*" if k == DEFAULTS["dn_shrink"] else "")] + [pct(change(d, k, 0)) for d in datasets]
                   + [pct(mean([change(d, k, 0) for d in datasets])), pct(mean([change(d, k, 1) for d in datasets]))])
    print("The change of the validation MSE against kappa 0 (no shrinkage) on the checkpoints of {}, mean over the horizons; "
          "the last two columns: the mean over the datasets, validation and test.\n".format(o.base))
    print(table(["kappa"] + datasets + ["val", "test"], out))


def f2(x):
    x = num(x)
    return DASH if x is None else "{:.2f}".format(x)


def f0(x):
    x = num(x)
    return DASH if x is None else "{:.0f}".format(x)


def main():
    parser = argparse.ArgumentParser(description="Markdown tables of the experiments of scripts/experiments.py")
    parser.add_argument("table", choices=["ablation", "sensitivity", "robustness", "efficiency", "seeds", "kappa"])
    parser.add_argument("--file", default="", help="the result file (default: the one of the experiment)")
    parser.add_argument("--base_file", default=os.path.join(ROOT, "results", "results_gpu_v4.tsv"))
    parser.add_argument("--base", default="v4", help="label of the configuration")
    parser.add_argument("--kappa_file", default=os.path.join(ROOT, "results", "kappa_v4.tsv"))
    parser.add_argument("--ablation_file", default=os.path.join(ROOT, "results", "results_gpu_v5.tsv"), help="robustness: the runs of abl_*")
    parser.add_argument("--labels", nargs="+", default=None, help="robustness: these labels only")
    parser.add_argument("--baselines", default="", help="efficiency: output/efficiency/results_by_dataset of the paperlib framework")
    parser.add_argument("--files", nargs="+", default=[os.path.join(ROOT, "results", "results_gpu_v4.tsv"),
                                                       os.path.join(ROOT, "results", "results_gpu_v4_seeds.tsv")])
    parser.add_argument("--des", default="v4", help="seeds: the label")
    parser.add_argument("--without", nargs="+", default=[], choices=ALL, help="datasets left out of the tables and their means")
    o = parser.parse_args()
    WITHOUT.update(o.without)
    o.file = o.file or os.path.join(ROOT, "results", {"ablation": "results_gpu_v5.tsv", "sensitivity": "sensitivity.tsv",
                                                      "robustness": "robustness.tsv", "efficiency": "efficiency.tsv"}.get(o.table, ""))
    globals()[o.table](o)
    for ds in dict.fromkeys(ds for ds, _ in OLD):
        print("\nLeft out, {} from before the data rules (scripts/experiments.py computes them again): {}.".format(
            ds, ", ".join(dict.fromkeys(name for d, name in OLD if d == ds))))


if __name__ == "__main__":
    main()
