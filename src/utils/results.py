import csv
import json
import os
import subprocess

from src.data_provider.data_loader import RULED

try:
    import fcntl
except ImportError:                                  # Windows: rows are appended without a lock
    fcntl = None

COLUMNS = ("time", "dataset", "seq_len", "pred_len", "seed", "dn_train", "mse", "mae", "rmse", "val_mse", "anchor_val_mse",
           "stage1_mse", "stage1_mae", "transfer_kept", "best_epoch", "epochs", "train_secs", "n_params", "device", "threads", "code",
           "des", "args")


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
    gets the columns of that header. The scripts of the experiments (scripts/robustness_check.py, scripts/efficiency.py)
    write their own rows through it with their own columns."""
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
        f.write("\t".join(_cell(row.get(c)) for c in header) + "\n")
        f.flush()
        if fcntl:
            fcntl.flock(f, fcntl.LOCK_UN)


def read_rows(path):
    """the rows of a TSV written by write_result ([] when the file does not exist)"""
    if not os.path.exists(path):
        return []
    with open(path, newline="") as f:
        return list(csv.DictReader(f, delimiter="\t"))


YOUNGER = {"dn_global": 0, "fill_sentinel": 0, "clock_phase": 0}      # options younger than some rows, whose runs had them off


def stored_args(row):
    """the arguments of the run of a result row (its column args), the options younger than the row at the value of its run"""
    return dict(YOUNGER, **json.loads(row.get("args") or "{}"))


def superseded(row):
    """True for a run on a file that the data rules change (Weather) without both rules: they became defaults after it, so
    it is not a run of the configuration or of a variant of it any more. For rows with the column args"""
    args = stored_args(row)
    return row["dataset"] in RULED and not (int(args["fill_sentinel"]) and int(args["clock_phase"]))


def same_run(mse, other):
    """True when two test MSEs (numbers or cells of a TSV) are those of one run: scoring its checkpoint again repeats the
    test MSE up to rounding, and another run of the setting does not"""
    try:
        return abs(float(mse) / float(other) - 1) < 1e-4
    except (TypeError, ValueError, ZeroDivisionError):
        return False
