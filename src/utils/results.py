import json
import os
import subprocess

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


def write_result(path, row):
    """append row (a dict over COLUMNS; args as a JSON object) to the TSV at path, with the header if the file is new. A
    file begun with other columns (an earlier version) keeps its header, and the row gets the columns of that header."""
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    row = dict(row, args=json.dumps(row.get("args", {}), sort_keys=True))
    with open(path, "a+") as f:
        if fcntl:
            fcntl.flock(f, fcntl.LOCK_EX)
        columns = COLUMNS
        if os.fstat(f.fileno()).st_size == 0:
            f.write("\t".join(COLUMNS) + "\n")
        else:
            f.seek(0)
            columns = f.readline().rstrip("\n").split("\t")
            f.seek(0, os.SEEK_END)
        f.write("\t".join(_cell(row.get(c)) for c in columns) + "\n")
        f.flush()
        if fcntl:
            fcntl.flock(f, fcntl.LOCK_UN)
