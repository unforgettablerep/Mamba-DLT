from src.layers.DLT_layers import NEIGHBOUR_MODES
from src.layers.DLTNet_layers import PARTS, TRAININGS, TRANSFERS


def add_dltnet_parser(parser):
    """DLTNet (src/model/DLTNet.py): base width --d_model, hidden layers --e_layers, --dropout; the transfer below; the
    neighbours as the DLT branch selects them (src/layers/DLT_layers.py)."""
    parser.add_argument("--dn_transfer", type=str, default="basis", choices=list(TRANSFERS),
                        help="kernels of the forward lead-lag transfer: basis (log-spaced lag kernels), shift (one tap at the CCF peak lag), "
                             "lag0 (one tap at lag 0: the forecast changes of the neighbours), none (the channel-independent base alone)")
    parser.add_argument("--dn_parts", type=str, default="both", choices=list(PARTS),
                        help="parts of the transfer: both, obs (the observed changes of the leaders only), pred (the changes of their base forecasts only)")
    parser.add_argument("--dn_dynamic", type=int, default=1, help="input-dependent transfer coefficients (1 = on, 0 = static)")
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
