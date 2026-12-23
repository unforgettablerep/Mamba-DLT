"""Finished runs of run.py, rebuilt from their result rows, for the scripts that score them again without training
(scripts/shrink_check.py, attention_check.py, lead_check.py, robustness_check.py)."""
import csv
import fnmatch
import os

import torch

from src.exp.exp_forecast import Experiment, checkpoint_name
from src.utils.results import WITH_LAGS, stored_args, with_lags


def finished(path, pattern):
    """{(dataset, pred_len): row} of the rows whose label (--des) matches the pattern (fnmatch), the last one per setting"""
    out = {}
    with open(path, newline="") as f:
        for row in csv.DictReader(f, delimiter="\t"):
            if fnmatch.fnmatchcase(row.get("des", ""), pattern):
                out[(row["dataset"], int(row["pred_len"]))] = row
    return out


def add_run_options(parser, default_file):
    """the options that name the finished runs: --file, --des, --dataset, --checkpoints, --data_dir, --device, --batch"""
    parser.add_argument("--file", default=default_file, help="result file of the runs (run.py's --result_file)")
    parser.add_argument("--des", required=True, help="label of the runs (fnmatch pattern)")
    parser.add_argument("--dataset", nargs="+", default=None, help="only these datasets")
    parser.add_argument("--checkpoints", default="", help="directory of the checkpoints (default: the runs' own)")
    parser.add_argument("--data_dir", default="", help="directory of the data (default: the runs' own)")
    parser.add_argument("--device", default="auto")
    parser.add_argument("--batch", type=int, default=64)


def chosen_runs(opts):
    """the runs that the options of add_run_options name, as finished gives them; stops when there is none"""
    rows = {k: v for k, v in finished(opts.file, opts.des).items() if not opts.dataset or k[0] in opts.dataset}
    if not rows:
        raise SystemExit("no rows with --des '{}' in {}".format(opts.des, opts.file))
    return rows


def run_args(row, opts):
    """the arguments of a finished run, from its result row (options of run.py only), with the --device, --checkpoints and
    --data_dir of opts"""
    from run import parse_args
    if with_lags(row):
        raise SystemExit("{} {} {}: a run of the version with the lags; its checkpoint loads with the code of commit {}".format(
            row.get("des", ""), row["dataset"], row["pred_len"], WITH_LAGS))
    known = vars(parse_args(["--dataset", row["dataset"]]))
    argv = []
    for key, value in stored_args(row).items():
        if key in known and value is not None:
            argv += ["--" + key, str(int(value) if isinstance(value, bool) else value)]
    args = parse_args(argv)
    args.device = opts.device
    args.checkpoints = opts.checkpoints or args.checkpoints
    args.data_dir = opts.data_dir or args.data_dir
    return args


def checkpoint_path(args):
    return os.path.join(args.checkpoints, checkpoint_name(args))


def load_run(args):
    """the Experiment of the arguments of a finished run (run_args) with its best checkpoint, in eval mode"""
    exp = Experiment(args)
    exp.model.load_state_dict(torch.load(checkpoint_path(args), map_location=exp.device))
    exp.model.eval()
    return exp
