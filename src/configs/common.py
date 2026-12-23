from src.data_provider.data_loader import DATASETS


def add_common_args(parser):
    """Data, training and run options of run.py; the defaults are the configuration DLTNet uses on every dataset."""
    g = parser.add_argument_group("data")
    g.add_argument("--dataset", type=str, required=True, choices=list(DATASETS), help="benchmark dataset (src/data_provider/data_loader.py)")
    g.add_argument("--data_dir", type=str, default="./data", help="directory of the data files (scripts/download_data.sh)")
    g.add_argument("--seq_len", type=int, default=96, help="look-back window")
    g.add_argument("--pred_len", type=int, default=96, help="forecast horizon")
    g.add_argument("--n_vars", type=int, default=0,
                   help="N > 0: only the first N variables of the dataset (the scaling study of scripts/efficiency.py); 0: all")
    g.add_argument("--cycle_week", type=int, default=1,
                   help="1: the cycle is one week of steps on every dataset, shrunk toward one day by the anchor; 0: one day of steps on "
                        "every dataset (none on the daily Exchange)")
    g.add_argument("--cycle_len", type=int, default=0,
                   help="0: the cycle of --cycle_week; N > 0: N steps, only to rebuild runs made before (they ran with a day of steps, "
                        "ECL and Traffic with 168, Exchange with none: 1)")
    g.add_argument("--fill_sentinel", type=int, default=1,
                   help="1: the values -9999 (81 in the training split of Weather, none in any other file) are missing values, filled "
                        "from earlier rows after the standardisation, which keeps the benchmark's statistics; 0: kept as values, as in "
                        "the runs before this rule was a default")
    g.add_argument("--clock_phase", type=int, default=1,
                   help="1: the phase of a row in the cycle comes from its time stamp (Weather lacks 9 stamps and repeats 1: its row "
                        "numbers run 8 steps behind the clock from 29 May 2020 on); 0: from its row number, as in the runs before this "
                        "rule was a default. The same on the other files")

    g = parser.add_argument_group("base forecaster")
    g.add_argument("--d_model", type=int, default=256, help="width of the hidden layers of the base MLP and of the mixer tokens")
    g.add_argument("--e_layers", type=int, default=1, help="hidden layers of the base MLP")
    g.add_argument("--dropout", type=float, default=0.1, help="dropout of the base MLP, the mixer and the temporal path")
    g.add_argument("--use_norm", type=int, default=1, help="per-window normalisation of the inputs (RevIN without affine; 1 = on)")

    g = parser.add_argument_group("training")
    g.add_argument("--seed", type=int, default=2021, help="seed of Python, NumPy and PyTorch")
    g.add_argument("--learning_rate", type=float, default=3e-3, help="Adam learning rate")
    g.add_argument("--lradj", type=str, default="type1", choices=["type1", "constant"], help="type1: halve the learning rate after every epoch")
    g.add_argument("--val_steps", type=int, default=50,
                   help="N > 0: validate also every N training steps inside an epoch and keep the best checkpoint (the patience stays "
                        "in epochs); 0: once per epoch")
    g.add_argument("--warmup", type=int, default=1,
                   help="1: the learning rate rises linearly from 0 over the first epoch, and the schedule of --lradj starts an epoch later; 0: off")
    g.add_argument("--batch_size", type=int, default=32, help="training and validation batch size")
    g.add_argument("--test_batch_size", type=int, default=0, help="test batch size (0: --batch_size)")
    g.add_argument("--train_epochs", type=int, default=20, help="most training epochs")
    g.add_argument("--patience", type=int, default=3, help="early stopping: epochs without a lower validation loss")
    g.add_argument("--freq_loss", type=float, default=0.8,
                   help="weight b of the frequency loss (FreDF): (1 - b) MSE + b mean |F(e)|, F the orthonormal DFT of the error over the "
                        "horizon; 0: the MSE (the third version)")
    g.add_argument("--weight_decay", type=float, default=0.0, help="AdamW's decoupled weight decay of the trained parameters; 0: Adam")
    g.add_argument("--lag_loss", type=float, default=0.5,
                   help="weight a of the lag-aligned residual loss: (1 - a) MSE + a mean |e_i(t) - e_j(t - tau_ij)| over the selected pairs; 0 = off")
    g.add_argument("--lag_loss_lags", default="peak", choices=["peak", "zero"],
                   help="offsets of the lag-aligned loss: peak, every pair at its peak lag; zero (ablation): the same pairs at lag 0")

    g = parser.add_argument_group("run")
    g.add_argument("--device", type=str, default="auto", choices=["auto", "cpu", "cuda"], help="auto: CUDA when available")
    g.add_argument("--threads", type=int, default=0, help="CPU threads of PyTorch (0: its default)")
    g.add_argument("--num_workers", type=int, default=0, help="data loader workers")
    g.add_argument("--checkpoints", type=str, default="./checkpoints", help="directory of the best checkpoint of every run")
    g.add_argument("--result_file", type=str, default="./results/results.tsv", help="TSV that gets one row per run")
    g.add_argument("--des", type=str, default="", help="free label of the run (result row and checkpoint name)")
