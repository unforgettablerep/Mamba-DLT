from src.layers.DLTNet_mixer import ATTEND, BACKBONES
from src.layers.DLTNet_neighbours import NEIGHBOUR_MODES


def add_dltnet_parser(parser):
    """DLTNet (src/model/DLTNet.py): the anchor (--dn_anchor, --dn_cycle), the corrections (--dn_backbone; width --d_model,
    --dropout; MLP hidden layers --e_layers, mixer blocks --dn_blocks), the neighbours (src/layers/DLTNet_neighbours.py) and
    the weight of the corrections by lead time (--dn_shrink)."""
    parser.add_argument("--dn_backbone", type=str, default="mixer", choices=list(BACKBONES),
                        help="learned corrections: ci (an MLP shared by the variables, channel-independent), mixer (ci + the neighbour mixer: "
                             "variable tokens attending to their neighbours and a core token), mamba (the mixer with the temporal features "
                             "of bidirectional Mamba-2 blocks over patch tokens)")
    parser.add_argument("--dn_k", type=int, default=8, help="neighbours of every variable (at most all the others)")
    parser.add_argument("--dn_neighbours", type=str, default="window", choices=list(NEIGHBOUR_MODES),
                        help="neighbours of a variable, chosen on the training split: window, the k variables with the largest absolute correlation "
                             "with it inside the look-back windows, the cycle taken out; diff, those with the largest absolute correlation of the "
                             "first differences; random, k others drawn at random (seed --seed); all, every other variable")
    parser.add_argument("--dn_corr_len", type=int, default=8000, help="most recent training steps used to choose the neighbours")
    parser.add_argument("--dn_attend", type=str, default="both", choices=list(ATTEND),
                        help="what a variable attends to in the mixer beside itself: both, its neighbours and the core token; neighbours; core; "
                             "self, nothing (the same mixer without access to another variable)")
    parser.add_argument("--dn_blocks", type=int, default=2, help="mixer blocks")
    parser.add_argument("--dn_heads", type=int, default=4, help="attention heads of the mixer")
    parser.add_argument("--dn_ff", type=int, default=0, help="feed-forward width of the mixer (0: --d_model)")
    parser.add_argument("--dn_cores", type=int, default=1, help="core tokens of the mixer: attention-weighted means of all variables")
    parser.add_argument("--dn_global", type=int, default=0,
                        help="1: in every mixer block, every variable also attends to all variables (full attention, as in iTransformer), "
                             "after its neighbours (on every dataset)")
    parser.add_argument("--dn_stats", type=int, default=0,
                        help="window mean, log standard deviation and level (where the cycle lies in the normalised window) in the mixer tokens (1 = on)")
    parser.add_argument("--dn_marks", type=int, default=0,
                        help="time-mark tokens in the mixer, on the datasets with time stamps (1 = on; off by default: they let the mixer overfit ETT)")
    parser.add_argument("--dn_patch", type=int, default=8, help="patch length of the temporal path (--dn_backbone mamba)")
    parser.add_argument("--dn_tdim", type=int, default=64, help="width of the patch tokens of the temporal path")
    parser.add_argument("--dn_tblocks", type=int, default=1, help="bidirectional Mamba-2 blocks of the temporal path")
    parser.add_argument("--dn_state", type=int, default=16, help="state size of the Mamba-2 layers")
    parser.add_argument("--dn_cycle", type=int, default=1,
                        help="cycle of every variable over a week (the anchor: a day plus the days of the week as far as they repeat), taken "
                             "out of the window and added back to the forecast (residual cycle forecasting), and its segment at the phase "
                             "of the window in the mixer tokens (1 = on)")
    parser.add_argument("--dn_anchor", default="probe", choices=["probe", "none"],
                        help="probe: the model starts from a closed-form linear forecaster fitted on the training split, its cycle "
                             "(the mean at every phase, taken out of the standardised series) and linear map (src/layers/DLTNet_anchor.py); "
                             "none: the cycle learned from zero and taken out of the normalised window (CycleNet), the linear map at "
                             "PyTorch's initialisation")
    parser.add_argument("--dn_ncycle", default="none", choices=["none", "train", "fit"],
                        help="with --dn_anchor probe, a second cycle, of a day, in the normalised window (CycleNet's place; it scales with the "
                             "window's standard deviation): fit: fitted with the anchor's linear map in closed form and part of the "
                             "anchor; train: a correction that starts at zero; none: off")
    parser.add_argument("--dn_anchor_lr", type=float, default=0.0,
                        help="learning rate of the anchor's linear map and cycle, a multiple of --learning_rate (0: fixed, the default)")
    parser.add_argument("--dn_shrink", type=float, default=15.0,
                        help="kappa: in validation and test the corrections (the forecast minus the linear map's) get the weight n / (n + kappa) "
                             "at lead h, n = training rows / h, the h-step moves the training split holds; 0: off (also off with --dn_anchor none)")
