"""The experiments of the paper, each a list of jobs run on a pool of GPUs.

    python scripts/experiments.py main --gpus 0                       the configuration, every dataset and horizon (52 runs)
    python scripts/experiments.py ablation --gpus 0,1                 the 15 trained variants, every dataset and horizon
    python scripts/experiments.py sensitivity --gpus 0,1 --para 2     one hyperparameter at a time, horizon 96
    python scripts/experiments.py robustness --gpus 0                 perturbed test inputs on the trained runs (no training)
    python scripts/experiments.py analysis --gpus 0                   kappa, attention, error by lead time (no training)
    python scripts/experiments.py efficiency --gpus 0                 the cost, one job at a time on one GPU
    python scripts/experiments.py seeds --gpus 0,1                    the configuration and three variants, two more seeds
    python scripts/experiments.py main ablation sensitivity robustness analysis efficiency --gpus 0       one after another
    python scripts/experiments.py ablation --variants no_neighbours --datasets ETTh1 PEMS08 --dry_run     only print the jobs

Every job is one process (run.py or a script of scripts/) on one GPU of --gpus (CUDA_VISIBLE_DEVICES), with --para jobs
on a GPU at a time (efficiency: always one job, on the first GPU, so that nothing else runs while it is timed). A job
whose result is in its result file already is skipped, so a stopped experiment resumes where it stopped. Every job writes
its log to logs/<experiment>/. The result files lie in --out_dir (results/v6), <experiment>.tsv unless named below;
scripts/experiment_tables.py turns them into tables. Robustness and analysis load the checkpoints of the runs
(checkpoints/), so they run on the machine that trained them.

- main: the configuration, the defaults of run.py, on every dataset (--datasets) at its four horizons; label v6.
- ablation (--variants, default ABLATION_ORDER): one part of the configuration changed per variant (ABLATION), every
  dataset at its four horizons; the label of the rows is the name of the variant. no_neighbours takes the neighbours away
  whole, from the forecast and from the loss, and the network of the mixer with them; no_mixer and no_pair_loss take one
  of the two. self_only keeps the network and lets every variable read itself only, so its change is what the access to
  the other variables is worth. core_only and no_core split the mixer; random_neighbours, diff_neighbours and
  random_no_core choose other neighbours, and do not run on ETT and Exchange, where every other variable is one (k is at
  most C - 1). The variants the paper needs most come first (ABLATION_ORDER). no_shrink, without the lead-time shrinkage,
  needs no training: analysis gives it as kappa 0 on the checkpoints of v6 (--variants no_shrink trains the configuration
  with --dn_shrink 0 instead, whose early stopping then sees the unshrunk validation MSE).
- sensitivity (--params, default the first five of SWEEPS): one option at a time at the values of SWEEPS, the others at
  the configuration, at horizon 96 on ETTh1, ETTm1, Weather, ECL and PEMS08 (--datasets), with --seeds (default 2021);
  label sens_<option>_<value>. The configuration itself is the run of main (sens_default only where main has none). A
  value that gives the configuration on a dataset (k is at most C - 1) is not run.
- robustness (--labels, default ROBUSTNESS_LABELS: v6 and self_only, the same network, which reads no other variable):
  scripts/robustness_check.py on the trained runs of each label, every dataset: noise, missing values, sensor outages and
  clock delays at four levels each.
- analysis: scripts/shrink_check.py (kappa 0 to 50; kappa.tsv) and scripts/attention_check.py (attention.tsv) on the runs
  of main, and scripts/lead_check.py, the error by lead time (leads.tsv), on them and the variants of LEAD_LABELS.
- efficiency: scripts/efficiency.py. The protocol of the paperlib framework (batch 16, 10 epochs, seed 2023, trained and
  tested) on ETTm1 96, Weather 96, ECL 336 and PEMS08 12, the settings of its efficiency runs of the baselines; and, at
  batch 32 and horizon 96, timing only, PEMS07 and Traffic with their first 100, 200 and 400 variables and all of them,
  for the configuration (default) and three variants (global, dense, ci).
- seeds: the configuration and the variants of --labels (default SEED_LABELS: v6, no_neighbours, self_only and
  random_neighbours) on every dataset and horizon with the seeds --seeds (default 2022 and 2023), one seed after another:
  the spread over seeds of the main results, and of the changes that tell what the neighbours are worth.
Labels from before 24 December 2026 (no_anchor, trained_anchor; efficiency: dltnet) are read, and accepted on the command
line, as no_closed_form, trained_closed_form and default (src/utils/results.py FORMER).
"""
import argparse
import json
import os
import shlex
import signal
import subprocess
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "scripts"))

from run import parse_args  # noqa: E402
from src.data_provider.data_loader import DATASETS  # noqa: E402
from src.exp.finished import finished  # noqa: E402
from src.utils.results import LABEL, present, read_rows, same_run  # noqa: E402

EXPERIMENTS = ("main", "ablation", "sensitivity", "robustness", "analysis", "efficiency", "seeds")
ALL = list(DATASETS)
ABLATION = {                                                           # variant: (options of run.py, what it changes), in the order of the tables
    "no_neighbours": (["--dn_backbone", "ci", "--pair_loss", "0"], "without the neighbours (neither mixer nor pair loss)"),
    "no_mixer": (["--dn_backbone", "ci"], "without the mixer"),
    "no_pair_loss": (["--pair_loss", "0"], "without the pair loss"),
    "random_neighbours": (["--dn_neighbours", "random"], "random neighbours"),
    "diff_neighbours": (["--dn_neighbours", "diff"], "the neighbours by the correlation of the first differences"),
    "core_only": (["--dn_attend", "core"], "the mixer with the core token only"),
    "no_core": (["--dn_attend", "neighbours"], "the mixer without the core token"),
    "random_no_core": (["--dn_neighbours", "random", "--dn_attend", "neighbours"], "random neighbours and no core token"),
    "self_only": (["--dn_attend", "self"], "the mixer without another variable (every variable reads itself only)"),
    "global": (["--dn_global", "1"], "with the attention over all variables"),
    "no_closed_form": (["--dn_closed_form", "none"], "without the closed form (cycle and linear map learned from their initial values)"),
    "trained_closed_form": (["--dn_closed_form_lr", "1"], "the closed-form forecaster trained with the rest"),
    "daily_cycle": (["--cycle_week", "0"], "the daily cycle"),
    "no_cycle": (["--dn_cycle", "0"], "without a cycle"),
    "no_shrink": (["--dn_shrink", "0"], "without the lead-time shrinkage"),
    "mse_loss": (["--freq_loss", "0"], "the MSE instead of the frequency loss"),
}
FIRST = ("no_neighbours", "random_neighbours", "diff_neighbours", "core_only", "self_only", "no_core", "random_no_core")
ABLATION_ORDER = [*FIRST, *(v for v in ABLATION if v not in FIRST and v != "no_shrink")]         # trained by default, in this order
CHOICE = ("random_neighbours", "diff_neighbours", "random_no_core")     # variants that choose other neighbours
SWEEPS = {                                                             # option of run.py: values (the configuration's among them)
    "dn_k": (2, 4, 8, 16),
    "pair_loss": (0.0, 0.25, 0.5, 1.0),
    "d_model": (64, 128, 256, 512),
    "learning_rate": (0.0005, 0.001, 0.003, 0.01),
    "seq_len": (48, 96, 192, 336, 720),
    "dn_blocks": (1, 2, 3, 4),
    "freq_loss": (0.0, 0.5, 0.8, 1.0),
    "dropout": (0.0, 0.1, 0.2, 0.3),
}
CORE_SWEEPS = ("dn_k", "pair_loss", "d_model", "learning_rate", "seq_len")
SENSITIVITY_DATASETS = ("ETTh1", "ETTm1", "Weather", "ECL", "PEMS08")
SENSITIVITY_HORIZON = 96
EFFICIENCY_PROTOCOL = (("ETTm1", 96), ("Weather", 96), ("ECL", 336), ("PEMS08", 12))
EFFICIENCY_PROTOCOL_ARGS = ["--batch_size", "16", "--train_epochs", "10", "--patience", "10", "--seed", "2023"]
EFFICIENCY_SCALING = (("PEMS07", 96), ("Traffic", 96))
EFFICIENCY_VARS = (100, 200, 400, 0)
EFFICIENCY_VARIANTS = ("default", "global", "dense", "ci")
KAPPAS = (5, 10, 15, 20, 30, 50)
ROBUSTNESS_LABELS = (LABEL, "self_only")
LEAD_LABELS = (LABEL, "no_neighbours", "self_only")                     # the runs whose error by lead time is measured
SEED_LABELS = (LABEL, "no_neighbours", "self_only", "random_neighbours")                       # the runs of seeds
SEEDS = {"sensitivity": [2021], "seeds": [2022, 2023]}
DEFAULTS = vars(parse_args(["--dataset", "ETTh1"]))


def n_vars(dataset):
    return DATASETS[dataset][2][1]


def horizons(dataset):
    return DATASETS[dataset][3]


def differs(label, dataset):
    """False where a variant is another one, or the configuration itself: other neighbours (CHOICE) where every other
    variable is one"""
    return label not in CHOICE or n_vars(dataset) - 1 > DEFAULTS["dn_k"]


def value_label(value):
    return "{:g}".format(value)


def sweep_point(option, value, dataset):
    """the options of run.py that the value of option gives on dataset ({} for the configuration)"""
    if option == "dn_k":                                                # the model takes at most C - 1 neighbours
        cap = n_vars(dataset) - 1
        return {} if min(value, cap) == min(DEFAULTS["dn_k"], cap) else {"dn_k": min(value, cap)}
    return {} if value == DEFAULTS[option] else {option: value}


def sweep_label(option, value, dataset):
    """the label of the run that gives the value of option on dataset: the first value of SWEEPS[option] that gives the
    same options of run.py, sens_default for the configuration"""
    point = sweep_point(option, value, dataset)
    if not point:
        return "sens_default"
    first = next(v for v in SWEEPS[option] if sweep_point(option, v, dataset) == point)
    return "sens_{}_{}".format(option, value_label(first))


def done_keys(path, fields):
    """the keys of the rows of a result file"""
    return {tuple(r.get(f, "") for f in fields) for r in read_rows(path)}


class Plan:
    """The jobs of the experiments, (name, command, log file); each skips what its result file holds. before: in a dry
    run, the experiments of the same call that would have run by then"""

    def __init__(self, opts, before=()):
        self.o, self.before = opts, before
        self.jobs = []

    def path(self, name):
        return os.path.join(self.o.out_dir, name + ".tsv")

    def runs(self, label):
        """(the result file of a label, {(dataset, pred_len): its last row}) over --datasets"""
        experiment = "main" if label == LABEL else "ablation"
        path, names = self.path(experiment), self.o.datasets or ALL
        rows = {}
        if experiment in self.before:
            rows = {(d, h): {"des": label, "dataset": d, "mse": "", "args": "{}"} for d in names if differs(label, d) for h in horizons(d)}
        rows.update({k: r for k, r in finished(path, label).items() if k[0] in names})
        if not rows:
            print("{}: no runs in {} yet ({} trains them)".format(label, path, experiment))
        return path, rows

    def add(self, experiment, name, cmd, log_name):
        self.jobs.append((name, cmd, os.path.join(ROOT, "logs", experiment, log_name + ".log")))

    def run_py(self, dataset, horizon, extra):
        o = self.o
        cmd = [sys.executable, "-u", "run.py", "--dataset", dataset, "--pred_len", str(horizon), "--device", o.device]
        return cmd + (["--data_dir", o.data_dir] if o.data_dir else []) + extra + shlex.split(o.extra)

    def script(self, name, extra):
        o = self.o
        return [sys.executable, "-u", os.path.join("scripts", name)] + extra + (["--data_dir", o.data_dir] if o.data_dir else [])

    def benchmark(self, experiment, label, options, seed=2021):
        """the runs of a label at the horizons of every dataset on which it differs from the configuration"""
        path = self.path(experiment)
        done = done_keys(path, ("des", "dataset", "pred_len", "seed"))
        for ds in (d for d in self.o.datasets or ALL if differs(label, d)):
            for h in horizons(ds):
                if (label, ds, str(h), str(seed)) not in done:
                    cmd = self.run_py(ds, h, ["--des", label, "--seed", str(seed), "--result_file", path] + options)
                    self.add(experiment, "{} {} {} s{}".format(label, ds, h, seed), cmd, "{}_{}_{}_s{}".format(label, ds, h, seed))

    def main(self):
        self.benchmark("main", LABEL, [])

    def ablation(self):
        for v in self.o.variants:
            self.benchmark("ablation", v, ABLATION[v][0])

    def seeds(self):
        for seed in self.o.seeds or SEEDS["seeds"]:
            for label in self.o.labels or SEED_LABELS:
                self.benchmark("seeds", label, ABLATION[label][0] if label != LABEL else [], seed)

    def sensitivity(self):
        o, h, path = self.o, SENSITIVITY_HORIZON, self.path("sensitivity")
        fields = ("des", "dataset", "pred_len", "seed")
        done = done_keys(path, fields)
        done |= {("sens_default",) + k[1:] for k in done_keys(self.path("main"), fields) if k[0] == LABEL}
        if "main" in self.before:
            done |= {("sens_default", ds, str(h), "2021") for ds in ALL}
        for ds in o.datasets or SENSITIVITY_DATASETS:
            points = {"sens_default": {}}
            for option in SWEEPS if o.params == ["all"] else o.params:
                for value in SWEEPS[option]:
                    points.setdefault(sweep_label(option, value, ds), sweep_point(option, value, ds))
            for label, point in points.items():
                for seed in o.seeds or SEEDS["sensitivity"]:
                    if (label, ds, str(h), str(seed)) not in done:
                        extra = ["--des", label, "--result_file", path, "--seed", str(seed)]
                        extra += [a for key, value in point.items() for a in ("--" + key, str(value))]
                        self.add("sensitivity", "{} {} s{}".format(label, ds, seed), self.run_py(ds, h, extra), "{}_{}_s{}".format(label, ds, seed))

    def robustness(self):
        from robustness_check import LEVELS, MODES, scored                # noqa: E402
        o, out = self.o, self.path("robustness")
        for label in o.labels or ROBUSTNESS_LABELS:
            path, runs = self.runs(label)
            done = scored(out, runs, 2021, 64)
            for ds in [d for d in ALL if any(k[0] == d for k in runs)]:
                if not all((label, ds, h, m, float(v)) in done for d, h in runs if d == ds for m in MODES for v in LEVELS[m]):
                    cmd = self.script("robustness_check.py", ["--file", path, "--des", label, "--dataset", ds, "--device", o.device, "--out", out])
                    self.add("robustness", "{} {}".format(label, ds), cmd, "{}_{}".format(label, ds))

    def analysis(self):
        from lead_check import SPLITS, scored                             # noqa: E402
        path, runs = self.runs(LABEL)

        def scores(name, r):                                               # does the row score the run of today? (kappa: at the run's kappa)
            run = runs.get((r["dataset"], int(r["pred_len"])))
            if not run or name == "kappa" and float(r["kappa"]) != float(json.loads(run["args"]).get("dn_shrink", -1)):
                return False
            return same_run(r["test_mse"], run["mse"])

        for name, script, extra in (("kappa", "shrink_check.py", ["--kappa"] + [str(k) for k in KAPPAS]), ("attention", "attention_check.py", [])):
            out = self.path(name)
            done = {(r["dataset"], int(r["pred_len"])) for r in read_rows(out) if scores(name, r)}
            self.on_checkpoints(name, script, LABEL, path, [k for k in runs if k not in done], out, extra)
        out = self.path("leads")
        for label in LEAD_LABELS:
            path, runs = self.runs(label)
            done = scored(out, runs, SPLITS)
            self.on_checkpoints("leads", "lead_check.py", label, path, [k for k in runs if any((label,) + k + (s,) not in done for s in SPLITS)], out)

    def on_checkpoints(self, name, script, label, path, settings, out, extra=()):
        """one job of analysis: the script on the runs of a label, on the datasets of the settings"""
        need = [d for d in ALL if any(k[0] == d for k in settings)]
        if need:
            cmd = self.script(script, ["--file", path, "--des", label, *extra, "--dataset", *need, "--device", self.o.device, "--out", out])
            self.add("analysis", "{} {} {}".format(name, label, " ".join(need) if len(need) < len(ALL) else "(every dataset)"), cmd, name + "_" + label)

    def efficiency(self):
        o, path = self.o, self.path("efficiency")
        done = {k[:-1] for k in done_keys(path, ("label", "dataset", "pred_len", "n_vars", "batch_size", "status")) if k[-1] in ("ok", "oom")}
        out, extra = ["--device", o.device, "--out", path], shlex.split(o.extra)
        for ds, h in EFFICIENCY_PROTOCOL:
            if (not o.datasets or ds in o.datasets) and ("default", ds, str(h), str(n_vars(ds)), "16") not in done:
                cmd = self.script("efficiency.py", ["--dataset", ds, "--pred_len", str(h), "--fit", "1"] + out)
                self.add("efficiency", "default {} {} (batch 16, trained)".format(ds, h), cmd + ["--"] + EFFICIENCY_PROTOCOL_ARGS + extra,
                         "default_{}_{}_b16".format(ds, h))
        for ds, h in EFFICIENCY_SCALING:
            for variant in EFFICIENCY_VARIANTS if not o.datasets or ds in o.datasets else ():
                for n in EFFICIENCY_VARS:
                    c = n or n_vars(ds)
                    if (variant, ds, str(h), str(c), "32") not in done:
                        cmd = self.script("efficiency.py", ["--dataset", ds, "--pred_len", str(h), "--variant", variant, "--n_vars", str(n)] + out)
                        self.add("efficiency", "{} {} {} C={}".format(variant, ds, h, c), cmd + (["--"] + extra if extra else []),
                                 "{}_{}_{}_C{}".format(variant, ds, h, c))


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
    parser.add_argument("experiments", nargs="+", choices=EXPERIMENTS, help="one or more, run one after another")
    parser.add_argument("--gpus", default="0", help="GPU ids, comma-separated")
    parser.add_argument("--para", type=int, default=1, help="jobs per GPU at a time")
    parser.add_argument("--device", default="cuda", choices=["cuda", "cpu"], help="cpu: --para jobs on the CPU, for tests")
    parser.add_argument("--data_dir", default="", help="directory of the data (default: run.py's, ./data)")
    parser.add_argument("--datasets", nargs="+", default=None, choices=ALL)
    parser.add_argument("--variants", nargs="+", type=present, default=ABLATION_ORDER, choices=list(ABLATION), help="ablation variants")
    parser.add_argument("--params", nargs="+", default=list(CORE_SWEEPS), choices=list(SWEEPS) + ["all"], help="sensitivity options")
    parser.add_argument("--seeds", type=int, nargs="+", default=None, help="sensitivity: 2021; seeds: 2022 2023")
    parser.add_argument("--labels", nargs="+", type=present, default=None, choices=[LABEL] + list(ABLATION),
                        help="robustness: the trained runs ({}); seeds: what to train ({})".format(" ".join(ROBUSTNESS_LABELS), " ".join(SEED_LABELS)))
    parser.add_argument("--out_dir", default="", help="folder of the result files (default: results/{} of the repository)".format(LABEL))
    parser.add_argument("--extra", default="", help="more options of run.py for every training job, e.g. \"--train_epochs 1\" (tests)")
    parser.add_argument("--dry_run", action="store_true", help="print the jobs, run none")
    o = parser.parse_args()
    here = os.path.abspath(os.getcwd())
    for key in ("out_dir", "data_dir"):                                # a path given from elsewhere: from there
        value = getattr(o, key)
        if value and here != ROOT:
            setattr(o, key, os.path.join(here, value))
    o.out_dir = o.out_dir or os.path.join("results", LABEL)
    os.chdir(ROOT)
    gpus = [g.strip() for g in o.gpus.split(",") if g.strip()]
    failed = []
    for i, name in enumerate(o.experiments):                           # planned in turn: robustness and analysis need the runs before them
        plan = Plan(o, o.experiments[:i] if o.dry_run else ())
        getattr(plan, name)()
        slots = [None] * max(1, o.para) if o.device == "cpu" else gpus[:1] if name == "efficiency" else [g for g in gpus for _ in range(max(1, o.para))]
        print("{}: {} jobs on {} slot(s){}".format(name, len(plan.jobs), len(slots), " (dry run)" if o.dry_run else ""), flush=True)
        if o.dry_run:
            try:
                for job, cmd, log in plan.jobs:
                    print("{}\n    {}\n    log: {}".format(job, " ".join(shlex.quote(c) for c in cmd), os.path.relpath(log, ROOT)))
                sys.stdout.flush()
            except BrokenPipeError:                                    # the list piped into head
                os.dup2(os.open(os.devnull, os.O_WRONLY), sys.stdout.fileno())
                return
            continue
        bad = run_pool(plan.jobs, slots)
        print("{}: {} of {} jobs failed{}".format(name, len(bad), len(plan.jobs), ": " + ", ".join(bad) if bad else ""), flush=True)
        failed += bad
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
