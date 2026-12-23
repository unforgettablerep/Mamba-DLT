"""The experiments of the paper beyond the main results, each a list of jobs run on a pool of GPUs.

    python scripts/experiments.py ablation --gpus 0,1,2,3             the 18 ablation variants, every dataset and horizon
    python scripts/experiments.py sensitivity --gpus 0,1 --para 2     one hyperparameter at a time, horizon 96
    python scripts/experiments.py robustness --gpus 0                 perturbed test inputs on the trained runs (no training)
    python scripts/experiments.py efficiency --gpus 0                 the cost, one job at a time on one GPU
    python scripts/experiments.py analysis --gpus 0                   kappa, the lag attention, the error by lead time (no training)
    python scripts/experiments.py seeds --gpus 0,1                    (optional) the configuration with four more seeds
    python scripts/experiments.py ablation --variants o p --datasets ETTh1 PEMS08 --dry_run     only print the jobs

Every job is one process (run.py or a script of scripts/) on one GPU of --gpus (CUDA_VISIBLE_DEVICES), with --para jobs
on a GPU at a time (efficiency: always one job, on the first GPU, so that nothing else runs while it is timed). A job
whose result is in its result file already is skipped, so a stopped experiment resumes where it stopped. Every job writes
its log to logs/<experiment>/. scripts/experiment_tables.py turns the result files into tables.

The two data rules of run.py (--fill_sentinel, --clock_phase) became defaults after the first runs. They change Weather
only, so a Weather result from before them does not count as done and is computed again, and nothing else is. The runs
`clock` of the base file, the configuration with both rules on, become the Weather runs of v4 (take_over).

- ablation (--variants, default ABLATION_ORDER): one part of the configuration changed per variant (ABLATION; the
  paper's Table 2 and its appendix), every dataset (--datasets) at its four horizons; rows in --ablation_file with the
  label abl_<letter>. (o) and (p) take away each of the two contributions whole, the neighbours and their lags; (q) is
  the control of (m), the lag-aligned loss on the same pairs at lag 0, (r) a lighter transfer, one tap per pair at its
  peak lag, and (s) puts every lag at zero at once, in the mixer, the transfer and the loss, and keeps all the pairs: what
  the lags are worth together, where (p) also drops the loss. The variants are trained in the order of the tables
  (ABLATION_GROUPS), so the ones the paper needs most finish first.
  Variants c and j have their rows in --base_file, beside the configuration (labels day and global). Variant k, without
  the lead-time shrinkage, needs no training: analysis gives it as kappa 0 on the checkpoints of v4 (--variants k trains
  the configuration with --dn_shrink 0 instead, whose early stopping then sees the unshrunk validation MSE).
- sensitivity (--params, default the first five of SWEEPS): one option at a time at the values of SWEEPS, the others at
  the configuration, at horizon 96 on ETTh1, ETTm1, Weather, ECL and PEMS08 (--datasets), with --seeds (default 2021);
  rows in --sensitivity_file with the label sens_<option>_<value>, and sens_default for the configuration. A value that
  gives the configuration on a dataset (k is at most C - 1) is not run again; a look-back T of at most the maximum lag
  L runs with L = T - 1 (the model needs L < T).
- robustness (--labels, default v4): scripts/robustness_check.py on the trained runs of each label (abl_*: those of
  --ablation_file, the others: --base_file), every dataset, noise, missing values, sensor outages and clock delays at
  four levels each; rows in --robustness_file. A dataset whose runs have to be trained again first is left out.
- efficiency: scripts/efficiency.py. The protocol of the paperlib framework (batch 16, 10 epochs, seed 2023, trained and
  tested) on ETTm1 96, Weather 96, ECL 336 and PEMS08 12, the settings of its efficiency runs of the baselines; and, at
  batch 32 and horizon 96, timing only, PEMS07 and Traffic with their first 100, 200 and 400 variables and all of them,
  for DLTNet and three variants (global, dense, ci). Rows in --efficiency_file.
- analysis: scripts/shrink_check.py (kappa 0 to 50) and scripts/attention_check.py on the runs v4 of --base_file, and
  scripts/lead_check.py, the error by lead time, on v4 and the variants of LEAD_LABELS that have been trained;
  results/kappa_v4.tsv, results/attention_v4.tsv and results/leads.tsv.
- seeds: the configuration on every dataset and horizon with the seeds --seeds (default 2022 to 2025), label v4, rows in
  results/results_gpu_v4_seeds.tsv: the spread over seeds of the main results.
"""
import argparse
import json
import os
import shlex
import shutil
import signal
import subprocess
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "scripts"))

from run import parse_args  # noqa: E402
from src.data_provider.data_loader import DATASETS, RULED  # noqa: E402
from src.utils.results import read_rows, same_run, superseded, write_result  # noqa: E402

ALL = list(DATASETS)
ABLATION = {                                                           # letter: (options of run.py, what the variant changes)
    "a": (["--dn_anchor", "none"], "without the closed-form anchor (cycle and linear map learned from their initial values)"),
    "b": (["--dn_anchor_lr", "1"], "the anchor trained with the rest"),
    "c": (["--cycle_week", "0"], "the daily cycle"),
    "d": (["--dn_cycle", "0"], "without a cycle"),
    "e": (["--dn_backbone", "ci"], "channel-independent base (without the mixer)"),
    "f": (["--dn_transfer", "none"], "without the lead-lag transfer"),
    "g": (["--dn_mixer_lags", "0"], "the mixer without the lag embeddings"),
    "h": (["--dn_transfer", "lag0"], "the transfer at lag 0"),
    "i": (["--dlt_neighbours", "random"], "random neighbours"),
    "j": (["--dn_global", "1"], "with the attention over all variables"),
    "k": (["--dn_shrink", "0"], "without the lead-time shrinkage"),
    "l": (["--freq_loss", "0"], "the MSE instead of the frequency loss"),
    "m": (["--lag_loss", "0"], "without the lag-aligned loss"),
    "n": (["--dn_aux", "0"], "without the supervision of the base forecast"),
    "o": (["--dn_backbone", "ci", "--dn_transfer", "none"], "without the neighbours: no path between the variables (e and f)"),
    "p": (["--dn_mixer_lags", "0", "--dn_transfer", "lag0", "--lag_loss", "0"],
          "without the lags: the neighbours at lag 0 in the mixer and the transfer, no lag-aligned loss (g, h and m)"),
    "q": (["--lag_loss_lags", "zero"], "the lag-aligned loss on the same pairs at lag 0"),
    "r": (["--dn_transfer", "shift"], "the transfer with one tap per pair, at its peak lag"),
    "s": (["--dn_mixer_lags", "0", "--dn_transfer", "lag0", "--lag_loss_lags", "zero"],
          "every lag at zero, the pairs kept in the mixer, the transfer and the loss (g, h and q)"),
}
IN_V4 = {"c": "day", "j": "global"}                                    # variants run with the configuration: labels in its file
ABLATION_GROUPS = "o p s e f i j g h r m q a b c d k l n".split()      # both contributions; the neighbours; the lags; the anchor; the rest
ABLATION_ORDER = [v for v in ABLATION_GROUPS if v != "k"]                # trained by default, in this order (k: analysis)
SWEEPS = {                                                             # option of run.py: values (the configuration's among them)
    "dlt_k": (2, 4, 8, 16),
    "dlt_L": (12, 24, 48, 72),
    "d_model": (64, 128, 256, 512),
    "learning_rate": (0.0005, 0.001, 0.003, 0.01),
    "seq_len": (48, 96, 192, 336, 720),
    "dn_blocks": (1, 2, 3, 4),
    "lag_loss": (0.0, 0.25, 0.5, 0.75),
    "freq_loss": (0.0, 0.5, 0.8, 1.0),
    "dropout": (0.0, 0.1, 0.2, 0.3),
}
CORE_SWEEPS = ("dlt_k", "dlt_L", "d_model", "learning_rate", "seq_len")
SENSITIVITY_DATASETS = ("ETTh1", "ETTm1", "Weather", "ECL", "PEMS08")
SENSITIVITY_HORIZON = 96
EFFICIENCY_PROTOCOL = (("ETTm1", 96), ("Weather", 96), ("ECL", 336), ("PEMS08", 12))
EFFICIENCY_PROTOCOL_ARGS = ["--batch_size", "16", "--train_epochs", "10", "--patience", "10", "--seed", "2023"]
EFFICIENCY_SCALING = (("PEMS07", 96), ("Traffic", 96))
EFFICIENCY_VARS = (100, 200, 400, 0)
EFFICIENCY_VARIANTS = ("dltnet", "global", "dense", "ci")
KAPPAS = (5, 10, 15, 20, 30, 50)
LEAD_LABELS = ("v4", "abl_p", "abl_s", "abl_o", "abl_f", "abl_h", "abl_r", "abl_q")   # the runs whose error by lead time is measured
DEFAULTS = vars(parse_args(["--dataset", "ETTh1"]))


def n_vars(dataset):
    return DATASETS[dataset][2][1]


def horizons(dataset):
    return DATASETS[dataset][3]


def value_label(value):
    return "{:g}".format(value)


def sweep_point(option, value, dataset):
    """the options of run.py that the value of option gives on dataset ({} for the configuration)"""
    point = {} if value == DEFAULTS[option] else {option: value}
    if option == "dlt_k":                                               # the model takes at most C - 1 neighbours
        cap = n_vars(dataset) - 1
        point = {} if min(value, cap) == min(DEFAULTS["dlt_k"], cap) else {"dlt_k": min(value, cap)}
    if option == "seq_len" and value <= DEFAULTS["dlt_L"]:              # the lags need L < T
        point["dlt_L"] = value - 1
    return point


def sweep_label(option, value, dataset):
    """the label of the run that gives the value of option on dataset: the first value of SWEEPS[option] that gives the
    same options of run.py, sens_default for the configuration"""
    point = sweep_point(option, value, dataset)
    if not point:
        return "sens_default"
    for v in SWEEPS[option]:
        if sweep_point(option, v, dataset) == point:
            return "sens_{}_{}".format(option, value_label(v))
    return "sens_{}_{}".format(option, value_label(value))


def existing(path):
    """a file to read: the path, or the copy at the repository root (where uploaded results are kept) when the path has none"""
    if os.path.exists(path):
        return path
    alt = os.path.join(ROOT, os.path.basename(path))
    return os.path.relpath(alt) if os.path.exists(alt) else path


def done_keys(path, fields):
    """the keys of the finished runs of a result file; superseded runs (Weather without the data rules) do not count"""
    rows = read_rows(path)
    old = sum(superseded(r) for r in rows)
    if old:
        print("{}: {} rows of Weather from before the data rules do not count".format(path, old))
    return {tuple(r.get(f, "") for f in fields) for r in rows if not superseded(r)}


def take_over(path, dry_run, label="v4", runs="clock"):
    """The runs `clock` are the configuration with both data rules on, trained before the rules became defaults. Appends
    them to the file at path as the Weather runs of v4, once, where v4 has only superseded ones (of a setting the last row
    counts); their args keep the label clock, which names their checkpoints. Returns the rows (dry_run: writes nothing)."""
    last = {(r["des"], r["dataset"], r["pred_len"], r["seed"]): r for r in read_rows(path)}
    taken = []
    for (des, ds, h, seed), r in last.items():
        old = last.get((label, ds, h, seed))
        if des == runs and not superseded(r) and (old is None or superseded(old)):
            taken.append(dict(r, des=label))
            print("{} {}: the run {} (both data rules on) counts as {}".format(ds, h, runs, label))
            if not dry_run:
                write_result(path, dict(taken[-1], args=json.loads(r["args"])))
    return taken


class Plan:
    def __init__(self, opts, taken=()):
        self.o = opts
        self.taken = {(r["dataset"], int(r["pred_len"])): r for r in taken}  # of take_over: in a dry run they are not in the file
        self.jobs = []                                                  # (name, command, log file)

    def runs(self, label):
        """(the result file of a label, {(dataset, pred_len): its last row})"""
        from shrink_check import finished                                # noqa: E402
        path = existing(self.o.ablation_file if label.startswith("abl_") else self.o.base_file)
        if not os.path.exists(path):
            raise SystemExit("{}: no {} (the trained runs; --base_file, --ablation_file)".format(label, path))
        return path, {**finished(path, label), **{k: r for k, r in self.taken.items() if r["des"] == label}}

    def add(self, experiment, name, cmd, log_name):
        log = os.path.join(ROOT, "logs", experiment, log_name + ".log")
        self.jobs.append((name, cmd, log))

    def run_py(self, dataset, horizon, extra):
        o = self.o
        cmd = [sys.executable, "-u", "run.py", "--dataset", dataset, "--pred_len", str(horizon), "--device", o.device]
        return cmd + (["--data_dir", o.data_dir] if o.data_dir else []) + extra + shlex.split(o.extra)

    def script(self, name, extra):
        o = self.o
        return [sys.executable, "-u", os.path.join("scripts", name)] + extra + (["--data_dir", o.data_dir] if o.data_dir else [])

    def ablation(self):
        o = self.o
        fields = ("des", "dataset", "pred_len", "seed")
        done = done_keys(existing(o.ablation_file), fields) | done_keys(existing(o.base_file), fields)
        for v in o.variants:
            path, label = (o.base_file, IN_V4[v]) if v in IN_V4 else (o.ablation_file, "abl_" + v)
            for ds in o.datasets or ALL:
                for h in horizons(ds):
                    if (label, ds, str(h), "2021") not in done:
                        cmd = self.run_py(ds, h, ["--des", label, "--result_file", path] + ABLATION[v][0])
                        self.add("ablation", "{} {} {}".format(label, ds, h), cmd, "{}_{}_{}".format(label, ds, h))

    def sensitivity(self):
        o = self.o
        done = done_keys(o.sensitivity_file, ("des", "dataset", "pred_len", "seed"))
        params = list(SWEEPS) if o.params == ["all"] else o.params
        h = SENSITIVITY_HORIZON
        for ds in o.datasets or SENSITIVITY_DATASETS:
            points = {"sens_default": {}}
            for option in params:
                for value in SWEEPS[option]:
                    label = sweep_label(option, value, ds)
                    points.setdefault(label, sweep_point(option, value, ds))
            for label, point in points.items():
                for seed in o.seeds:
                    if (label, ds, str(h), str(seed)) in done:
                        continue
                    extra = ["--des", label, "--result_file", o.sensitivity_file, "--seed", str(seed)]
                    for key, value in sorted(point.items()):
                        extra += ["--" + key, str(value)]
                    self.add("sensitivity", "{} {} s{}".format(label, ds, seed), self.run_py(ds, h, extra), "{}_{}_s{}".format(label, ds, seed))

    def robustness(self):
        from robustness_check import LEVELS, MODES, scored                # noqa: E402
        o = self.o
        for label in o.labels:
            path, runs = self.runs(label)
            done = scored(o.robustness_file, runs, 2021, 64)
            for ds in o.datasets or ALL:
                settings = [h for d, h in runs if d == ds]
                if any(superseded(runs[(ds, h)]) for h in settings):
                    print("{} {}: its runs are from before the data rules; train them again first (ablation)".format(label, ds))
                    continue
                if all((label, ds, h, m, float(v)) in done for h in settings for m in MODES for v in LEVELS[m]):
                    continue
                cmd = self.script("robustness_check.py", ["--file", path, "--des", label, "--dataset", ds, "--device", o.device,
                                                          "--out", o.robustness_file])
                self.add("robustness", "{} {}".format(label, ds), cmd, "{}_{}".format(label, ds))

    def efficiency(self):
        o = self.o
        done = {k for k in done_keys(o.efficiency_file, ("label", "dataset", "pred_len", "n_vars", "batch_size", "status"))
                if k[-1] in ("ok", "oom")}
        done = {k[:-1] for k in done}
        out = ["--device", o.device, "--out", o.efficiency_file]
        extra = shlex.split(o.extra)
        for ds, h in EFFICIENCY_PROTOCOL:
            if not o.datasets or ds in o.datasets:
                if ("dltnet", ds, str(h), str(n_vars(ds)), "16") not in done:
                    cmd = self.script("efficiency.py", ["--dataset", ds, "--pred_len", str(h), "--fit", "1"] + out)
                    self.add("efficiency", "dltnet {} {} (batch 16, trained)".format(ds, h), cmd + ["--"] + EFFICIENCY_PROTOCOL_ARGS + extra,
                             "dltnet_{}_{}_b16".format(ds, h))
        for ds, h in EFFICIENCY_SCALING:
            if o.datasets and ds not in o.datasets:
                continue
            for variant in EFFICIENCY_VARIANTS:
                for n in EFFICIENCY_VARS:
                    c = n or n_vars(ds)
                    if (variant, ds, str(h), str(c), "32") not in done:
                        cmd = self.script("efficiency.py", ["--dataset", ds, "--pred_len", str(h), "--variant", variant, "--n_vars", str(n)] + out)
                        cmd += ["--"] + extra if extra else []
                        self.add("efficiency", "{} {} {} C={}".format(variant, ds, h, c), cmd, "{}_{}_{}_C{}".format(variant, ds, h, c))

    def analysis(self):
        o = self.o
        path, runs = self.runs("v4")
        runs = {k: r for k, r in runs.items() if k[0] in (o.datasets or ALL)}
        for name, script, extra in (("kappa", "shrink_check.py", ["--kappa"] + [str(k) for k in KAPPAS]), ("attention", "attention_check.py", [])):
            out = os.path.join("results", name + "_v4.tsv")
            done = set()                                                # the settings whose rows score the runs of today
            for r in read_rows(out):
                run = runs.get((r["dataset"], int(r["pred_len"])))
                if run and name == "kappa":                             # at the kappa of the run its test MSE is that of the run
                    ok = float(r["kappa"]) == json.loads(run["args"])["dn_shrink"] and same_run(r["test_mse"], run["mse"])
                elif run:                                               # a file from before the column test_mse: only Weather ran again
                    ok = same_run(r["test_mse"], run["mse"]) if r.get("test_mse") else r["dataset"] not in RULED
                if run and ok:
                    done.add((r["dataset"], int(r["pred_len"])))
            need = [d for d in ALL if any(k[0] == d and k not in done for k in runs)]
            if need:
                cmd = self.script(script, ["--file", path, "--des", "v4"] + extra + ["--dataset"] + need + ["--device", o.device, "--out", out])
                self.add("analysis", "{} v4 {}".format(name, " ".join(need) if len(need) < len(ALL) else "(every dataset)"), cmd, name + "_v4")
        from lead_check import SPLITS, scored                             # noqa: E402
        out = os.path.join("results", "leads.tsv")
        for label in LEAD_LABELS:
            path = existing(o.ablation_file if label.startswith("abl_") else o.base_file)
            if not os.path.exists(path):
                continue
            path, runs = self.runs(label)
            runs = {k: r for k, r in runs.items() if k[0] in (o.datasets or ALL) and not superseded(r)}
            done = scored(out, runs, SPLITS)
            need = [d for d in ALL if any(k[0] == d and any((label,) + k + (s,) not in done for s in SPLITS) for k in runs)]
            if need:
                cmd = self.script("lead_check.py", ["--file", path, "--des", label, "--dataset"] + need + ["--device", o.device, "--out", out])
                self.add("analysis", "leads {} {}".format(label, " ".join(need) if len(need) < len(ALL) else "(every dataset)"), cmd, "leads_" + label)

    def seeds(self):
        o = self.o
        path = os.path.join("results", "results_gpu_v4_seeds.tsv")
        done = done_keys(path, ("des", "dataset", "pred_len", "seed"))
        for seed in o.seeds:
            for ds in o.datasets or ALL:
                for h in horizons(ds):
                    if ("v4", ds, str(h), str(seed)) not in done:
                        cmd = self.run_py(ds, h, ["--des", "v4", "--seed", str(seed), "--result_file", path])
                        self.add("seeds", "v4 {} {} s{}".format(ds, h, seed), cmd, "v4_{}_{}_s{}".format(ds, h, seed))


def run_pool(jobs, slots):
    """runs the jobs, one per slot at a time (a slot: a GPU id, or None for the CPU); returns the names of the failed ones"""
    queue, running, failed, finished_jobs = list(jobs), {}, [], 0

    def stop(signum, frame):                                           # kill (SIGTERM) stops the jobs as Ctrl-C does
        raise KeyboardInterrupt

    signal.signal(signal.SIGTERM, stop)
    try:
        while queue or running:
            for i, gpu in enumerate(slots):
                if i in running or not queue:
                    continue
                name, cmd, log = queue.pop(0)
                os.makedirs(os.path.dirname(log), exist_ok=True)
                env = dict(os.environ)
                if gpu is not None:
                    env["CUDA_VISIBLE_DEVICES"] = str(gpu)
                handle = open(log, "a")
                handle.write("===== {} {}\n".format(time.strftime("%Y-%m-%d %H:%M:%S"), " ".join(shlex.quote(c) for c in cmd)))
                handle.flush()
                proc = subprocess.Popen(cmd, cwd=ROOT, env=env, stdout=handle, stderr=subprocess.STDOUT)
                running[i] = (proc, name, handle, time.time())
                print("[start] {}{}".format(name, "" if gpu is None else " (GPU {})".format(gpu)), flush=True)
            time.sleep(2)
            for i, (proc, name, handle, t0) in list(running.items()):
                if proc.poll() is None:
                    continue
                handle.close()
                del running[i]
                finished_jobs += 1
                status = "done" if proc.returncode == 0 else "FAILED (exit {}, log {})".format(proc.returncode, handle.name)
                if proc.returncode:
                    failed.append(name)
                print("[{}/{}] {}: {} in {:.0f} s".format(finished_jobs, len(jobs), name, status, time.time() - t0), flush=True)
    except KeyboardInterrupt:
        for proc, name, handle, _ in running.values():
            proc.terminate()
            print("[stopped] {}".format(name))
        raise
    return failed


def main():
    parser = argparse.ArgumentParser(description="the experiments of the paper on a pool of GPUs")
    parser.add_argument("experiment", choices=["ablation", "sensitivity", "robustness", "efficiency", "analysis", "seeds"])
    parser.add_argument("--gpus", default="0", help="GPU ids, comma-separated")
    parser.add_argument("--para", type=int, default=1, help="jobs per GPU at a time")
    parser.add_argument("--device", default="cuda", choices=["cuda", "cpu"], help="cpu: --para jobs on the CPU, for tests")
    parser.add_argument("--data_dir", default="", help="directory of the data (default: run.py's, ./data)")
    parser.add_argument("--datasets", nargs="+", default=None, choices=ALL)
    parser.add_argument("--variants", nargs="+", default=ABLATION_ORDER, choices=list(ABLATION), help="ablation variants")
    parser.add_argument("--params", nargs="+", default=list(CORE_SWEEPS), choices=list(SWEEPS) + ["all"], help="sensitivity options")
    parser.add_argument("--seeds", type=int, nargs="+", default=None, help="sensitivity: 2021; seeds: 2022 2023 2024 2025")
    parser.add_argument("--labels", nargs="+", default=["v4"], help="robustness: labels of the trained runs")
    parser.add_argument("--base_file", help="the runs of the configuration (default results/results_gpu_v4.tsv, else the copy at the root)")
    parser.add_argument("--ablation_file", help="the runs of the variants (default results/results_gpu_v5.tsv, else the copy at the root)")
    parser.add_argument("--sensitivity_file", help="default results/sensitivity.tsv")
    parser.add_argument("--robustness_file", help="default results/robustness.tsv")
    parser.add_argument("--efficiency_file", help="default results/efficiency.tsv")
    parser.add_argument("--extra", default="", help="more options of run.py for every training job, e.g. \"--train_epochs 1\" (tests)")
    parser.add_argument("--dry_run", action="store_true", help="print the jobs, run none")
    o = parser.parse_args()
    here = os.path.abspath(os.getcwd())
    for key, default in (("base_file", "results_gpu_v4.tsv"), ("ablation_file", "results_gpu_v5.tsv"), ("sensitivity_file", "sensitivity.tsv"),
                         ("robustness_file", "robustness.tsv"), ("efficiency_file", "efficiency.tsv"), ("data_dir", None)):
        value = getattr(o, key)
        if value is None:                                              # the defaults lie in the repository
            setattr(o, key, os.path.join("results", default) if default else "")
        elif value and here != ROOT:                                   # a path given from elsewhere: from there
            setattr(o, key, os.path.join(here, value))
    os.chdir(ROOT)
    if o.seeds is None:
        o.seeds = [2022, 2023, 2024, 2025] if o.experiment == "seeds" else [2021]
    for path in (o.base_file, o.ablation_file):                        # new rows of these files go into results/, not into the copy
        copy = existing(path)
        if copy != path and not o.dry_run:
            os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
            shutil.copyfile(copy, path)
            print("{} starts as a copy of {}".format(path, copy))
    plan = Plan(o, take_over(existing(o.base_file), o.dry_run))
    getattr(plan, o.experiment)()
    gpus = [g.strip() for g in o.gpus.split(",") if g.strip()]
    if o.device == "cpu":
        slots = [None] * max(1, o.para)
    elif o.experiment == "efficiency":
        slots = gpus[:1]
    else:
        slots = [g for g in gpus for _ in range(max(1, o.para))]
    print("{}: {} jobs on {} slot(s){}".format(o.experiment, len(plan.jobs), len(slots), " (dry run)" if o.dry_run else ""))
    if o.dry_run:
        try:
            for name, cmd, log in plan.jobs:
                print("{}\n    {}\n    log: {}".format(name, " ".join(shlex.quote(c) for c in cmd), os.path.relpath(log, ROOT)))
            sys.stdout.flush()
        except BrokenPipeError:                                        # the list piped into head
            os.dup2(os.open(os.devnull, os.O_WRONLY), sys.stdout.fileno())
        return
    failed = run_pool(plan.jobs, slots)
    print("{}: {} of {} jobs failed{}".format(o.experiment, len(failed), len(plan.jobs), ": " + ", ".join(failed) if failed else ""))
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
