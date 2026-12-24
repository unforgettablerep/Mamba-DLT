"""Where the trained corrections change the MSE: the change over the frequency bins of the horizon.

    python scripts/band_change.py --dataset ETTh2 --pred_len 720 [the other run.py arguments of a finished run]

Give the arguments of a finished run (with --dn_closed_form probe, the default), its --des and --checkpoints included, and
for a Weather run from before the data rules --fill_sentinel 0 --clock_phase 0: the script reads the data, fits the
closed-form forecaster on the training split as the run did (it is the untrained model) and reads the run's best
checkpoint. For the training (every fourth batch), validation and test windows it prints the MSE of the closed form and of
the checkpoint and splits the change over the bins of the orthonormal DFT of the horizon (Parseval: the bins add up to the
change): DC (bin 0, the mean of the correction over the horizon: a shift of the forecast's level), bins 1-2, 3-8, 9-32 and
33 and up, in % of the closed form's MSE. Writes nothing.
"""
import os
import sys

import numpy as np
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from run import parse_args  # noqa: E402
from src.data_provider.data_loader import make_loader  # noqa: E402
from src.exp.exp_forecast import Experiment, checkpoint_name  # noqa: E402

BANDS = ((0, 1, "DC"), (1, 3, "1-2"), (3, 9, "3-8"), (9, 33, "9-32"), (33, None, "33+"))


@torch.no_grad()
def split_change(exp, states, split, stride):
    """MSE of the closed form and of the checkpoint on a split, and the change by bins (sums over every value)"""
    net = exp.model
    loader = make_loader(exp.data[split], 256, False, 0)
    bins = np.zeros(len(BANDS))
    closed_se = trained_se = count = 0.0
    for i, (x, y, m, s) in enumerate(loader):
        if i % stride:
            continue
        x, y, m, s = x.to(exp.device), y.to(exp.device), m.to(exp.device), s.to(exp.device)
        outs = []
        for state in states:
            net.load_state_dict(state)
            net.eval()
            outs.append(net(x, m, None, None, start=s))
        e, d = y - outs[0], outs[1] - outs[0]                        # the closed form's error and the correction [B, H, C]
        E = torch.fft.rfft(e, dim=1, norm="ortho")
        D = torch.fft.rfft(d, dim=1, norm="ortho")
        w = torch.full((E.shape[1],), 2.0, device=E.device)           # the bins of the one-sided spectrum
        w[0] = 1.0
        if y.shape[1] % 2 == 0:
            w[-1] = 1.0
        change = (w[None, :, None] * (D.abs() ** 2 - 2 * (D * E.conj()).real)).sum(dim=(0, 2)).cpu().numpy()  # (e - d)^2 - e^2
        for j, (a, b, _) in enumerate(BANDS):
            bins[j] += change[a:b].sum()
        closed_se += float((e ** 2).sum())
        trained_se += float(((y - outs[1]) ** 2).sum())
        count += e.numel()
    return closed_se / count, trained_se / count, 100 * bins / closed_se


def main(argv=None):
    args = parse_args(argv)
    if args.threads > 0:
        torch.set_num_threads(args.threads)
    if args.dn_closed_form != "probe":
        raise SystemExit("band_change.py needs --dn_closed_form probe: the untrained model must be the closed-form forecaster")
    exp = Experiment(args)
    exp.model.prepare(exp.data["train"])
    closed = {k: v.clone() for k, v in exp.model.state_dict().items()}
    path = os.path.join(args.checkpoints, checkpoint_name(args))
    trained = torch.load(path, map_location=exp.device)
    print("checkpoint", path)
    for split, stride in (("train", 4), ("val", 1), ("test", 1)):
        a, t, bins = split_change(exp, (closed, trained), split, stride)
        print("{:<5} closed form {:.4f} trained {:.4f} change {:+.2f}% | by bins: {}".format(
            split, a, t, 100 * (t / a - 1), "  ".join("{} {:+.2f}%".format(name, v) for (_, _, name), v in zip(BANDS, bins))))


if __name__ == "__main__":
    main()
