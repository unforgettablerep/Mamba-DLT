"""Train and test DLTNet on one dataset and horizon.

    python run.py --dataset ETTh1 --pred_len 96                   train, validate, test (seed 2021)
    python run.py --dataset PEMS04 --pred_len 12 --device cuda
    python run.py --dataset Weather --pred_len 96 --pair_loss 0 --des no_pair_loss    a variant, under its own label

Reads the data file of --dataset under --data_dir (bash scripts/download_data.sh); writes the best checkpoint to
--checkpoints and appends one row (test MSE and MAE on the standardised scale, training summary, all arguments) to
--result_file (default results/v6/runs.tsv). The defaults are the configuration used on every dataset (README.md).
"""
import argparse
import os
import sys
import time

import torch

ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, ROOT)

from src.configs.common import add_common_args
from src.configs.custom_DLTNet import add_dltnet_parser
from src.exp.exp_forecast import Experiment
from src.utils.results import code_version, write_result
from src.utils.tools import seed_everything


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description="DLTNet: train and test on one dataset and horizon")
    add_common_args(parser)
    add_dltnet_parser(parser.add_argument_group("DLTNet"))
    return parser.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    if args.threads > 0:
        torch.set_num_threads(args.threads)
    seed_everything(args.seed)
    print("Args:", vars(args))
    exp = Experiment(args)
    exp.train()
    metrics = exp.test()
    row = dict(metrics, **exp.info)
    row.update({
        "time": time.strftime("%Y-%m-%d %H:%M:%S"), "dataset": args.dataset, "seq_len": args.seq_len, "pred_len": args.pred_len,
        "seed": args.seed, "n_params": exp.n_params, "device": exp.device.type,
        "threads": torch.get_num_threads() if exp.device.type == "cpu" else "", "code": code_version(ROOT), "des": args.des,
        "args": vars(args),
    })
    write_result(args.result_file, row)
    print("{} pred_len {}: mse {:.8f}, mae {:.8f}".format(args.dataset, args.pred_len, metrics["mse"], metrics["mae"]))
    return metrics


if __name__ == "__main__":
    main()
