"""Markdown tables of the experiments of scripts/experiments.py.

    python scripts/experiment_tables.py ablation       variants against the configuration: test MSE per dataset, mean changes
    python scripts/experiment_tables.py sensitivity    test MSE at horizon 96 for every value of every swept option
    python scripts/experiment_tables.py robustness     the change of the test MSE under every perturbation and level
    python scripts/experiment_tables.py kappa          the curve of kappa on the checkpoints of the configuration
    python scripts/experiment_tables.py attention      the attention of the mixer per dataset
    python scripts/experiment_tables.py leads          the variants against the configuration by lead time
    python scripts/experiment_tables.py efficiency     the cost beside the baselines of the paperlib framework; the scaling
    python scripts/experiment_tables.py seeds          the spread over seeds: of the main results, and of the changes of the variants

The files are those that scripts/experiments.py writes (--dir, by default results/v6); scripts/results_table.py and
scripts/compare_latest.py give the main results themselves. A test MSE per dataset is the mean over its horizons, as in
the main results; a change between two runs is the mean over the settings of the relative change, the rule by which the
configuration was selected (validation decides, test is shown); the ablation also gives its standard error over the
datasets. Every file is read with the last row of a key. Rows that score an earlier run of a setting than the last one
are left out, and a line under the table says so. --without leaves datasets out of every table and its means: does a
conclusion hang on one dataset?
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

from experiments import (ABLATION, ALL, CHOICE, DEFAULTS, EFFICIENCY_PROTOCOL, EFFICIENCY_SCALING, EFFICIENCY_VARIANTS, LABEL,  # noqa: E402
                         SEED_LABELS, SENSITIVITY_DATASETS, SENSITIVITY_HORIZON, SWEEPS, horizons, n_vars, sweep_label, value_label)
from src.utils.results import present, read_rows, same_run  # noqa: E402

DASH = "—"
WITHOUT = set()                                                        # --without: datasets left out of every table and mean
OLD = []                                                               # (dataset, result) of rows that score an earlier run


def last_rows(path, fields, keep=None):
    """{key: the last row with that key} of a TSV, without the datasets of --without; key the tuple of fields"""
    out = {}
    for r in read_rows(path):
        if r.get("dataset") not in WITHOUT and (keep is None or keep(r)):
            out[tuple(r.get(f, "") for f in fields)] = r
    return out


def runs(o, label, seed="2021"):
    """{(dataset, pred_len): its last row} of a label (the configuration: main.tsv, a variant: ablation.tsv) and seed"""
    path = os.path.join(o.dir, "main.tsv" if label == LABEL else "ablation.tsv")
    rows = last_rows(path, ("dataset", "pred_len"), lambda r: r["des"] == label and r["seed"] == seed)
    return {(d, int(h)): r for (d, h), r in rows.items()}


def of_today(rows, last, name, mse):
    """the rows ({key: row}) that score the last runs ({(dataset, pred_len): row}): left out are those of a setting whose run
    has another test MSE than the one that they scored (mse(row); None: the row does not tell). The rows of a setting
    without a run stay"""
    old = set()
    for r in rows.values():
        setting = (r["dataset"], int(r["pred_len"]))
        if setting in last and mse(r) is not None and not same_run(mse(r), last[setting]["mse"]):
            old.add(setting)
    OLD.extend((ds, name) for ds, _ in sorted(old))
    return {k: r for k, r in rows.items() if (r["dataset"], int(r["pred_len"])) not in old}


def kappa_rows(o):
    """{(dataset, pred_len, kappa): row} of the curve of kappa on the checkpoints of the configuration; at its own kappa the
    test MSE is that of the run"""
    rows = last_rows(os.path.join(o.dir, "kappa.tsv"), ("dataset", "pred_len", "kappa"), lambda r: r["label"] == LABEL)
    return of_today(rows, runs(o, LABEL), "the curve of kappa", lambda r: r["test_mse"] if num(r["kappa"]) == DEFAULTS["dn_shrink"] else None)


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


def f2(x):
    x = num(x)
    return DASH if x is None else "{:.2f}".format(x)


def f0(x):
    x = num(x)
    return DASH if x is None else "{:.0f}".format(x)


def dataset_mse(rows, dataset, key="mse"):
    """the mean over the horizons of a dataset of rows[(dataset, h)][key], None unless every horizon is there"""
    vals = [num(rows[(dataset, h)].get(key)) if (dataset, h) in rows else None for h in horizons(dataset)]
    return None if None in vals else sum(vals) / len(vals)


def relative(new, base, key="val_mse"):
    """{setting: relative change in %} over the settings of both"""
    return {s: 100 * (num(new[s][key]) / num(base[s][key]) - 1) for s in new if s in base and num(new[s].get(key)) and num(base[s].get(key))}


def standard_error(changes):
    """the standard error of the mean of the changes ({(dataset, h): %}), over the means of the datasets: the horizons of a
    dataset share their data, so the datasets are the independent units (None with fewer than two)"""
    by = defaultdict(list)
    for (ds, _), x in changes.items():
        by[ds].append(x)
    means = [mean(v) for v in by.values()]
    return statistics.stdev(means) / len(means) ** 0.5 if len(means) > 1 else None


def ablation(o):
    base = runs(o, LABEL)
    if not base:
        raise SystemExit("no runs {} in {}".format(LABEL, os.path.join(o.dir, "main.tsv")))
    datasets = [d for d in ALL if dataset_mse(base, d) is not None]
    rows = [["CloCo ({})".format(LABEL)] + [f4(dataset_mse(base, d)) for d in datasets] + ["0", DASH, "0", str(len(base))]]

    def change(changes):
        se = standard_error(changes)
        return pct(mean(list(changes.values()))) + ("" if se is None else " ± {:.2f}".format(se))

    missing = []
    for name, (_, what) in ABLATION.items():
        var, ref, what = runs(o, name), base, "{} (`{}`)".format(what, name)
        if not var and name == "no_shrink":                               # without training: kappa 0 on the checkpoints of the configuration
            kap = kappa_rows(o)
            var, ref = ({(d, int(h)): dict(r, mse=r["test_mse"]) for (d, h, k), r in kap.items() if num(k) == kappa} for kappa in (0, DEFAULTS["dn_shrink"]))
            what += ", on the checkpoints of {}".format(LABEL)
        if not var:
            missing.append(name)
            continue
        val, test = relative(var, ref), relative(var, ref, "mse")
        rows.append([what] + [f4(dataset_mse(var, d)) for d in datasets]
                    + [change(val), "{} of {}".format(sum(x < 0 for x in val.values()), len(val)), change(test), str(len(test))])
    print("Test MSE per dataset (mean over its horizons); Δval, Δtest: the mean relative change against CloCo over the "
          "settings both have (positive: worse), ± its standard error over the means of the datasets; lower: the settings "
          "with a lower validation MSE.\n")
    print(table(["Variant"] + datasets + ["Δval", "lower", "Δtest", "settings"], rows))
    if any(name in CHOICE and name not in missing for name in ABLATION):
        print("\n{}: not run where every other variable is a neighbour, whatever the choice (ETT, Exchange).".format(", ".join(CHOICE)))
    if missing:
        print("\nNot run yet: {}.".format(", ".join(missing)))


def sensitivity(o):
    rows = last_rows(os.path.join(o.dir, "sensitivity.tsv"), ("des", "dataset", "seed"))
    if not rows:
        raise SystemExit("no rows in {}".format(os.path.join(o.dir, "sensitivity.tsv")))
    seeds = sorted({k[2] for k in rows})
    for seed in seeds:                                                     # the configuration: the runs of main
        rows.update({("sens_default", ds, seed): r for (ds, h), r in runs(o, LABEL, seed).items() if h == SENSITIVITY_HORIZON})
    by = defaultdict(list)                                                 # (label, dataset): [rows of the seeds]
    for (label, ds, seed), r in rows.items():
        by[(label, ds)].append(r)
    swept = {ds for label, ds in by if label != "sens_default"}
    datasets = [d for d in list(SENSITIVITY_DATASETS) + [d for d in ALL if d not in SENSITIVITY_DATASETS] if d in swept]
    print("Test MSE at horizon {} ({}); the last two columns: the mean change of the test and of the validation MSE against "
          "the configuration (*) over the datasets.\n".format(
              SENSITIVITY_HORIZON,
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
        if not any(label != "sens_default" and (label, d) in by for (_, d), label in labels.items()):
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
        print("**--{}**\n".format(option))
        print(table([option] + datasets + ["Δtest", "Δval"], out))
        if same:
            print("\n† the configuration itself: k is at most C - 1, the number of the other variables")
        print()


def robustness(o):
    rows = last_rows(os.path.join(o.dir, "robustness.tsv"), ("label", "dataset", "pred_len", "mode", "level"))
    if not rows:
        raise SystemExit("no rows in {}".format(os.path.join(o.dir, "robustness.tsv")))
    labels = o.labels or list(dict.fromkeys(k[0] for k in rows))
    today = {}
    for label in labels:                                                   # the clean MSE of a row is the test MSE of its run
        today.update(of_today({k: r for k, r in rows.items() if k[0] == label}, runs(o, label), "the robustness of " + label, lambda r: r["clean_mse"]))
    rows = today
    modes = [m for m in ("noise", "missing", "outage", "delay") if any(k[3] == m for k in rows)]
    cases = [(m, lv) for m in modes for lv in sorted({num(k[4]) for k in rows if k[3] == m})]

    def change(label, d, mode, lv, kept=False):                            # mean over the horizons of the relative change
        return mean([num(r["change_kept" if kept else "change"]) for k, r in rows.items() if k[:2] == (label, d) and k[3] == mode and num(k[4]) == lv])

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
            against(rows, labels, common, cases)
    for label in labels:
        datasets = [d for d in ALL if any(k[:2] == (label, d) for k in rows)]
        print("**{}**\n".format(label))
        print(table(["Perturbation"] + datasets, lines(datasets, lambda d, mode, lv, kept: change(label, d, mode, lv, kept),
                                                        lambda d: clean_mse(label, d))))
        print()


def against(rows, labels, datasets, cases):
    """the first label against each other one on the same windows: is the model with the neighbours still ahead?"""
    def lead(other, mode, lv):
        xs = []
        for (label, d, h, m, level), r in rows.items():
            ref = rows.get((other, d, h, m, level))
            if label == labels[0] and d in datasets and m == mode and num(level) == lv and ref:
                xs.append(100 * (num(r["mse"]) / num(ref["mse"]) - 1))
        return pct(mean(xs), 1)

    print("**{} against the other labels on the same windows: the mean relative change of the test MSE (negative: {} is better)**\n".format(labels[0], labels[0]))
    print(table(["Perturbation"] + labels[1:], [["{} {:g}".format(m, lv) if m != "clean" else m] + [lead(label, m, lv) for label in labels[1:]]
                                                for m, lv in [("clean", 0.0)] + cases]))
    print()


def efficiency(o):
    ours = last_rows(os.path.join(o.dir, "efficiency.tsv"), ("label", "dataset", "pred_len", "n_vars", "batch_size"))
    if not ours:
        raise SystemExit("no rows in {}".format(os.path.join(o.dir, "efficiency.tsv")))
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
        r = ours.get(("default", ds, str(h), str(n_vars(ds)), "16"))
        out = []
        if r:
            out.append(["CloCo", r["params"], f2(r["train_ms"]), f2(r["infer_ms"]), f0(r["train_mb"]), f4(num(r["mse"]))])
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


def seed_runs(o, label):
    """{seed: {(dataset, pred_len): its last row}} of a label: seed 2021 from main.tsv or ablation.tsv, the others from seeds.tsv"""
    out = defaultdict(dict)
    for name in ("main.tsv" if label == LABEL else "ablation.tsv", "seeds.tsv"):
        for (d, h, s), r in last_rows(os.path.join(o.dir, name), ("dataset", "pred_len", "seed"), lambda r: r["des"] == label).items():
            out[s][(d, int(h))] = r
    return out


def seeds(o):
    base, per = seed_runs(o, LABEL), defaultdict(dict)                     # per: dataset: {seed: mean test MSE}
    for s, rs in base.items():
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
    print("Test MSE per dataset (mean over its horizons) over the seeds of {}.\n".format(LABEL))
    print(table(["Dataset", "Seeds", "Mean", "Std", "Min", "Max"], out, ["---", "---"] + ["---:"] * 4))

    rows, used = [], sorted(base)
    for label in o.labels or SEED_LABELS[1:]:
        var = seed_runs(o, label)
        for key, split in (("val_mse", "validation"), ("mse", "test")):
            for name, datasets in (("all", ALL), ("C ≤ 8", [d for d in ALL if n_vars(d) <= 8]), ("C ≥ 21", [d for d in ALL if n_vars(d) > 8])):
                change = {s: {k: x for k, x in relative(var[s], base[s], key).items() if k[0] in datasets} for s in used if s in var}
                cells = {s: mean(list(c.values())) for s, c in change.items() if c}
                if not cells:
                    continue
                over = {k: mean([c[k] for c in change.values() if k in c]) for k in set().union(*change.values())}
                se = standard_error(over)
                rows.append([label, split, name] + [pct(cells[s]) if s in cells else DASH for s in used]
                            + [pct(mean(list(over.values()))) + ("" if se is None else " ± {:.2f}".format(se))])
    if rows:
        print("\nThe mean relative change of the MSE against {} with the same seed (positive: worse), and its mean over the seeds ± the "
              "standard error over the datasets.\n".format(LABEL))
        print(table(["Variant", "Split", "Datasets"] + ["seed " + s for s in used] + ["Mean"], rows, ["---"] * 3 + ["---:"] * (len(used) + 1)))


def kappa(o):
    rows = kappa_rows(o)
    if not rows:
        raise SystemExit("no rows of label {} in {}".format(LABEL, os.path.join(o.dir, "kappa.tsv")))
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
          "the last two columns: the mean over the datasets, validation and test.\n".format(LABEL))
    print(table(["kappa"] + datasets + ["val", "test"], out))


def attention(o):
    rows = of_today(last_rows(os.path.join(o.dir, "attention.tsv"), ("dataset", "pred_len")), runs(o, LABEL), "the attention", lambda r: r["test_mse"])
    if not rows:
        raise SystemExit("no rows in {}".format(os.path.join(o.dir, "attention.tsv")))
    keys = ["self", "core", "neighbours", "equal"] + ["n{}".format(i) for i in range(1, 9)]
    out = []
    for d in ALL:
        mine = [r for r in rows.values() if r["dataset"] == d]
        if mine:
            out.append([d] + [DASH if mean([num(r.get(k)) for r in mine]) is None else "{:.3f}".format(mean([num(r.get(k)) for r in mine])) for k in keys])
    print("The attention of a variable in the mixer of {}, mean over the horizons: on itself, on the core token and on its neighbours (together 1); equal: "
          "the weight of each of these tokens if all were the same; n1 to n8: each neighbour, the most correlated first.\n".format(LABEL))
    print(table(["Dataset"] + keys, out))


def leads(o):
    """by lead time: at which lead times do the neighbours help?"""
    rows = last_rows(os.path.join(o.dir, "leads.tsv"), ("label", "dataset", "pred_len", "split", "first"))
    labels = o.labels or list(dict.fromkeys(k[0] for k in rows if k[0] != LABEL))
    kept = {}
    for label in [LABEL] + labels:
        kept.update(of_today({k: r for k, r in rows.items() if k[0] == label}, runs(o, label), "the errors by lead time", lambda r: r["test_mse"]))
    if not any(k[0] == LABEL for k in kept):
        raise SystemExit("no rows of label {} in {}".format(LABEL, os.path.join(o.dir, "leads.tsv")))
    print("The change of the MSE against {} at the lead times h of every band: the mean over the datasets of the mean over their "
          "horizons (positive: worse than {}).".format(LABEL, LABEL))
    for label in labels:
        lines = []
        for first in sorted({int(k[4]) for k in kept if k[0] == label}):
            cells, seen, last = [], set(), None
            for split in ("val", "test"):
                by = defaultdict(list)
                for (lab, ds, h, sp, f), r in kept.items():
                    ref = kept.get((LABEL, ds, h, sp, f))
                    if lab == label and sp == split and int(f) == first and ref:
                        by[ds].append(100 * (num(r["mse"]) / num(ref["mse"]) - 1))
                        last = max(int(r["last"]), last or 0)
                seen |= set(by)
                cells.append(pct(mean([mean(v) for v in by.values()])))
            lines.append([str(first) if last in (None, first) else "{}-{}".format(first, last), str(len(seen))] + cells)
        print("\n**{}{}**\n".format(label, ": " + ABLATION[label][1] if label in ABLATION else ""))
        print(table(["h", "datasets", "val", "test"], lines))


def main():
    parser = argparse.ArgumentParser(description="Markdown tables of the experiments of scripts/experiments.py")
    parser.add_argument("table", choices=["ablation", "sensitivity", "robustness", "kappa", "attention", "leads", "efficiency", "seeds"])
    parser.add_argument("--dir", default=os.path.join(ROOT, "results", LABEL), help="folder of the result files (scripts/experiments.py --out_dir)")
    parser.add_argument("--labels", nargs="+", type=present, default=None, help="robustness, leads, seeds: these labels only")
    parser.add_argument("--baselines", default="", help="efficiency: output/efficiency/results_by_dataset of the paperlib framework")
    parser.add_argument("--without", nargs="+", default=[], choices=ALL, help="datasets left out of the tables and their means")
    o = parser.parse_args()
    WITHOUT.update(o.without)
    globals()[o.table](o)
    for ds in dict.fromkeys(ds for ds, _ in OLD):
        print("\nLeft out, {}: rows that score an earlier run of a setting (scripts/experiments.py computes them again): {}.".format(
            ds, ", ".join(dict.fromkeys(name for d, name in OLD if d == ds))))


if __name__ == "__main__":
    main()
