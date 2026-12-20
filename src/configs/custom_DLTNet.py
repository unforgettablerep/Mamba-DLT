from src.layers.DLT_layers import NEIGHBOUR_MODES
from src.layers.DLTNet_layers import PARTS, TRAININGS, TRANSFERS
from src.layers.DLTNet_mixer import BACKBONES


def add_dltnet_parser(parser):
    """DLTNet (src/model/DLTNet.py): the base (--dn_backbone; width --d_model, --dropout; MLP hidden layers --e_layers or
    mixer blocks --dn_blocks), the transfer below, the neighbours as the DLT branch selects them (src/layers/DLT_layers.py)."""
    parser.add_argument("--dn_backbone", type=str, default="mixer", choices=list(BACKBONES),
                        help="base forecaster: ci (linear map + MLP shared by the variables, channel-independent), mixer (ci + the neighbour "
                             "mixer, a correction that starts at zero: variable tokens attending to their neighbours and a core token), mamba "
                             "(the mixer with the temporal features of bidirectional Mamba-2 blocks over patch tokens)")
    parser.add_argument("--dn_blocks", type=int, default=2, help="mixer blocks")
    parser.add_argument("--dn_heads", type=int, default=4, help="attention heads of the mixer")
    parser.add_argument("--dn_ff", type=int, default=0, help="feed-forward width of the mixer (0: --d_model)")
    parser.add_argument("--dn_mixer_lags", type=int, default=1,
                        help="0 (ablation): the mixer ignores the peak lags of the neighbours (one lag bucket, no lead segments)")
    parser.add_argument("--dn_lead", type=int, default=0,
                        help="1: the lead segment of every neighbour (its last tau values, in the variable's horizon) embedded into its key and value")
    parser.add_argument("--dn_cores", type=int, default=1, help="core tokens of the mixer: attention-weighted means of all variables")
    parser.add_argument("--dn_global", type=int, default=0,
                        help="1: in every mixer block, every variable also attends to all variables (full attention, as in iTransformer), "
                             "after its neighbours and their lags (on every dataset)")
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
    parser.add_argument("--dn_transfer", type=str, default="basis", choices=list(TRANSFERS),
                        help="kernels of the forward lead-lag transfer: basis (log-spaced lag kernels), shift (one tap at the CCF peak lag), "
                             "lag0 (one tap at lag 0: the forecast changes of the neighbours), none (the channel-independent base alone)")
    parser.add_argument("--dn_parts", type=str, default="both", choices=list(PARTS),
                        help="parts of the transfer: both, obs (the observed changes of the leaders only), pred (the changes of their base forecasts only)")
    parser.add_argument("--dn_dynamic", type=int, default=1, help="input-dependent transfer coefficients (1 = on, 0 = static)")
    parser.add_argument("--dn_shrink", type=float, default=15.0,
                        help="kappa: in validation and test the corrections (the forecast minus the linear map's) get the weight n / (n + kappa) "
                             "at lead h, n = training rows / h, the h-step moves the training split holds; 0: off (also off with --dn_anchor none)")
    parser.add_argument("--dn_aux", type=float, default=0.5, help="weight of the MSE of the base forecast added to the training loss; 0 = off")
    parser.add_argument("--dn_train", type=str, default="joint", choices=list(TRAININGS),
                        help="joint: base and transfer together; twostage (validation guard): the base alone first, then the transfer alone "
                             "on the frozen base, kept only if it lowers the validation loss")
    parser.add_argument("--dlt_k", type=int, default=8, help="source neighbours per variable")
    parser.add_argument("--dlt_L", type=int, default=48, help="maximum lag of the neighbour search and of the transfer kernels")
    parser.add_argument("--dlt_dyn_dim", type=int, default=16, help="summary dimension of the input-dependent coefficients")
    parser.add_argument("--dlt_ccf_len", type=int, default=8000, help="most recent training steps used for neighbour selection")
    parser.add_argument("--dlt_neighbours", type=str, default="ccf", choices=list(NEIGHBOUR_MODES),
                        help="neighbour selection: CCF top-k, k random sources, all other variables")
