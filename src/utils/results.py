import csv
import json
import os
import subprocess

try:
    import fcntl
except ImportError:                                  # Windows: rows are appended without a lock
    fcntl = None

COLUMNS = ("time", "dataset", "seq_len", "pred_len", "seed", "mse", "mae", "rmse", "val_mse", "closed_form_val_mse",
           "best_epoch", "epochs", "train_secs", "n_params", "device", "threads", "code", "des", "args")
LABEL = "v6"                                         # this version: the label of its runs and the folder of their results
WITH_LAGS = "a568238"                                # the last commit of the version before it, with the lags and the transfer
FORMER = {                                           # names of rows and commands from before 24 December 2026: the present ones
    "anchor_val_mse": "closed_form_val_mse",                                                           # a column
    "dn_anchor": "dn_closed_form", "dn_anchor_lr": "dn_closed_form_lr",                                # options of run.py
    "no_anchor": "no_closed_form", "trained_anchor": "trained_closed_form", "dltnet": "default",       # labels
}


def present(name):
    """the present name of a column, an option or a label (FORMER); any other name as it is"""
    return FORMER.get(name, name)


def code_version(root):
    """the commit of the repository, with -dirty when the code (src/, run.py) has uncommitted changes"""
    try:
        commit = subprocess.run(["git", "rev-parse", "--short=12", "HEAD"], cwd=root, capture_output=True, text=True, check=True).stdout.strip()
        dirty = subprocess.run(["git", "status", "--porcelain", "--", "src", "run.py"], cwd=root, capture_output=True, text=True, check=True).stdout.strip()
        return commit + ("-dirty" if dirty else "")
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


def _cell(value):
    if value is None:
        return ""
    if isinstance(value, float):
        return "{:.8g}".format(value)
    return str(value).replace("\t", " ").replace("\n", " ")


def write_result(path, row, columns=COLUMNS):
    """append row (a dict over columns, by default COLUMNS; args, if a column, as a JSON object) to the TSV at path, with
    the header if the file is new. A file begun with other columns (an earlier version) keeps its header, and the row
    gets the columns of that header, those with a former name (FORMER) too. The scripts of the experiments
    (scripts/robustness_check.py, scripts/efficiency.py) write their own rows through it with their own columns."""
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    if "args" in columns:
        row = dict(row, args=json.dumps(row.get("args", {}), sort_keys=True))
    with open(path, "a+") as f:
        if fcntl:
            fcntl.flock(f, fcntl.LOCK_EX)
        header = columns
        if os.fstat(f.fileno()).st_size == 0:
            f.write("\t".join(header) + "\n")
        else:
            f.seek(0)
            header = f.readline().rstrip("\n").split("\t")
            f.seek(0, os.SEEK_END)
        f.write("\t".join(_cell(row.get(present(c))) for c in header) + "\n")
        f.flush()
        if fcntl:
            fcntl.flock(f, fcntl.LOCK_UN)


def read_rows(path):
    """the rows of a TSV written by write_result ([] when the file does not exist), their columns and labels (des, label) under
    the present names (FORMER)"""
    if not os.path.exists(path):
        return []
    with open(path, newline="") as f:
        rows = [{present(k): v for k, v in row.items()} for row in csv.DictReader(f, delimiter="\t")]
    for row in rows:
        row.update({k: present(row[k]) for k in ("des", "label") if k in row})
    return rows


YOUNGER = {"dn_global": 0, "fill_sentinel": 0, "clock_phase": 0}      # options younger than some rows, whose runs had them off


def stored_args(row):
    """the arguments of the run of a result row (its column args): the options under their present names (FORMER), those younger
    than the row at the value of its run"""
    return dict(YOUNGER, **{present(k): v for k, v in json.loads(row.get("args") or "{}").items()})


def with_lags(row):
    """True for a run of a version with the lags (until 23 December 2026; the last at commit WITH_LAGS): its checkpoint does
    not fit the model of this version. For rows with the column args"""
    return "dn_transfer" in json.loads(row.get("args") or "{}")


def same_run(mse, other):
    """True when two test MSEs (numbers or cells of a TSV) are those of one run: scoring its checkpoint again repeats the
    test MSE up to rounding, and another run of the setting does not"""
    try:
        return abs(float(mse) / float(other) - 1) < 1e-4
    except (TypeError, ValueError, ZeroDivisionError):
        return False
