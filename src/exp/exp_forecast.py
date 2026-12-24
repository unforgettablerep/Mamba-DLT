import os
import time

import numpy as np
import torch
import torch.nn as nn
from torch import optim

from src.data_provider.data_loader import load_splits, make_loader
from src.model.CloCo import Model
from src.utils.losses import forecast_loss, pair_loss
from src.utils.metrics import StreamMetrics
from src.utils.tools import EarlyStopping, adjust_learning_rate, pick_device


def checkpoint_name(args):
    label = "_" + args.des if args.des else ""
    return "{}_sl{}_pl{}_s{}{}.pth".format(args.dataset, args.seq_len, args.pred_len, args.seed, label)


class Experiment:
    """Training, validation and test of CloCo on one dataset and horizon.

    Training loss: L + --pair_loss x L_pair, with L = (1 - b) MSE + b mean |F(e)| (--freq_loss b, 0.8; 0: the MSE), F the
    orthonormal DFT of the error e over the horizon (FreDF), and L_pair = mean |e_i(t) - e_j(t)| over the neighbours j of
    every variable i (src/utils/losses.py). --weight_decay: AdamW's decoupled weight decay on the trained parameters (the
    closed-form forecaster stays fixed). Early stopping on the validation MSE over every validation window, checked after
    every epoch and, with --val_steps N, every N steps (the patience stays in epochs); the best checkpoint is tested.
    --warmup 1 raises the learning rate linearly from 0 over the first epoch. With --dn_closed_form probe the cycle and the
    linear map of the closed-form forecaster train at --dn_closed_form_lr times the rate (0: fixed), and its validation loss
    is printed as epoch 0 (not a checkpoint).
    """

    def __init__(self, args):
        self.args = args
        self.device = pick_device(args.device)
        print("device:", self.device)
        self.data = load_splits(args)                                  # sets args.enc_in
        self.model = Model(args).float().to(self.device)
        self.n_params = sum(p.numel() for p in self.model.parameters())
        print("parameters:", self.n_params)
        self.pairs = None                                              # the neighbours [C, k] of the pair loss
        self.info = {}

    def _train_epoch(self, loader, optimizer, criterion, epoch, warm=False, check=None):
        """one epoch; check(step) is called every --val_steps steps inside the epoch and returns True to stop early.
        Returns (mean training loss, stopped)."""
        net, args = self.model, self.args
        net.train()
        losses = []
        t0, steps = time.time(), len(loader)
        warm = warm and epoch == 0
        every = getattr(args, "val_steps", 0) if check is not None else 0
        for i, (x, y, m, s) in enumerate(loader):
            if warm:                                                   # the first epoch: the rate rises linearly from 0
                for group in optimizer.param_groups:
                    group["lr"] = args.learning_rate * group.get("lr_scale", 1.0) * (i + 1) / steps
            mse, loss = self.train_step(x, y, m, s, optimizer, criterion)
            losses.append(mse)
            if (i + 1) % 100 == 0:
                speed = (time.time() - t0) / (i + 1)
                print("\titers: {}/{}, epoch: {} | loss: {:.7f} | {:.3f}s/iter".format(i + 1, steps, epoch + 1, loss.item(), speed))
            if every and (i + 1) % every == 0 and i + 1 < steps and check(i + 1):
                return float(np.average(losses)), True
        return float(np.average(losses)), False

    def train_step(self, x, y, m, s, optimizer, criterion):
        """one optimisation step on a batch (windows x, targets y, time marks m, first rows s): the training loss and its
        gradient step. Returns (the MSE of the batch, the training loss as a tensor). scripts/efficiency.py times it."""
        net, args = self.model, self.args
        optimizer.zero_grad()
        x, y = x.to(self.device), y.to(self.device)
        out = net(x, m.to(self.device), None, None, start=s.to(self.device))
        loss = criterion(out, y)
        mse = loss.item()
        if args.freq_loss > 0:                                         # FreDF: the errors of the frequency components
            loss = forecast_loss(out, y, args.freq_loss)
        if self.pairs is not None:                                     # a variable and its neighbours err alike
            loss = loss + args.pair_loss * pair_loss(out, y, self.pairs)
        loss.backward()
        optimizer.step()
        return mse, loss

    @torch.no_grad()
    def vali(self, loader, criterion):
        """the MSE over every validation window"""
        self.model.eval()
        losses, sizes = [], []
        for x, y, m, s in loader:
            out = self.model(x.to(self.device), m.to(self.device), None, None, start=s.to(self.device))
            losses.append(criterion(out, y.to(self.device)).item())
            sizes.append(len(x))
        self.model.train()
        return float(np.average(losses, weights=sizes)) if losses else float("nan")

    def _fit(self, optimizer, train_loader, val_loader, criterion, path, stopper):
        """epochs with early stopping; returns (epochs run, best epoch, best validation loss)."""
        args = self.args
        best, best_epoch, epochs = stopper.val_loss_min, 0, 0
        warm = bool(getattr(args, "warmup", 0))                             # over the first epoch
        for epoch in range(args.train_epochs):
            t0 = time.time()

            def check(step):                                           # a validation inside the epoch (--val_steps)
                nonlocal best, best_epoch
                val = self.vali(val_loader, criterion)
                print("Epoch: {} step {} | Vali Loss: {:.7f}".format(epoch + 1, step, val))
                if np.isfinite(val) and val < best:
                    best, best_epoch = val, round(epoch + step / len(train_loader), 2)
                stopper(val, self.model, path)
                return stopper.early_stop

            train_loss, stopped = self._train_epoch(train_loader, optimizer, criterion, epoch, warm, check)
            epochs = epoch + 1
            if stopped:
                print("Early stopping")
                break
            val_loss = self.vali(val_loader, criterion)
            print("Epoch: {} | {:.1f}s | Train Loss: {:.7f} Vali Loss: {:.7f}".format(epochs, time.time() - t0, train_loss, val_loss))
            if np.isfinite(val_loss) and val_loss < best:
                best, best_epoch = val_loss, epochs
            stopper(val_loss, self.model, path)
            if stopper.early_stop:
                print("Early stopping")
                break
            adjust_learning_rate(optimizer, epoch + 1 - int(warm), args)      # after a warm-up the halving starts an epoch later
        return epochs, best_epoch, best

    def _optimizer(self, params):
        """Adam, or AdamW with --weight_decay > 0"""
        args = self.args
        if args.weight_decay > 0:
            return optim.AdamW(params, lr=args.learning_rate, weight_decay=args.weight_decay)
        return optim.Adam(params, lr=args.learning_rate)

    def setup(self):
        """Before training: the neighbours and the closed-form forecaster of the training split (model.prepare), the pairs of
        the pair loss and the optimizer. Returns the optimizer; train() calls it, and scripts/efficiency.py times it."""
        args, net = self.args, self.model
        net.prepare(self.data["train"])                                # the neighbours and the closed form (training split)
        if args.pair_loss > 0 and net.k > 0:
            self.pairs = net.idx
        params = list(net.parameters())
        scale = getattr(args, "dn_closed_form_lr", 1.0) if net.closed_form == "probe" else 1.0
        if scale != 1.0:                                               # the closed form at its own rate (0: frozen)
            closed = {id(p) for p in net.closed_form_parameters()}
            for p in net.closed_form_parameters():
                p.requires_grad_(scale > 0)
            groups = [{"params": [p for p in params if id(p) not in closed]}]
            if scale > 0:
                groups.append({"params": [p for p in params if id(p) in closed], "lr": args.learning_rate * scale, "lr_scale": scale})
            return self._optimizer(groups)
        return self._optimizer(params)

    def train(self):
        args, net = self.args, self.model
        train_loader = make_loader(self.data["train"], args.batch_size, True, args.num_workers)
        val_loader = make_loader(self.data["val"], args.batch_size, False, args.num_workers)
        optimizer = self.setup()
        os.makedirs(args.checkpoints, exist_ok=True)
        path = os.path.join(args.checkpoints, checkpoint_name(args))
        criterion = nn.MSELoss()
        start = time.time()
        every = getattr(args, "val_steps", 0)                          # with --val_steps the patience stays in epochs
        stopper = EarlyStopping(args.patience * ((len(train_loader) - 1) // every + 1 if every > 0 else 1))
        closed_form_val = None
        if net.closed_form == "probe":                                 # the forecast the training starts from (not a checkpoint)
            closed_form_val = self.vali(val_loader, criterion)
            print("Epoch: 0 (the closed-form forecaster) | Vali Loss: {:.7f}".format(closed_form_val))
        epochs, best_epoch, best_val = self._fit(optimizer, train_loader, val_loader, criterion, path, stopper)
        if stopper.best_score is None:
            print("WARNING: no finite validation loss; the last state is tested" if args.train_epochs else "--train_epochs 0: the initial state is tested")
            torch.save(net.state_dict(), path)
        net.load_state_dict(torch.load(path, map_location=self.device))
        self.info = {"epochs": epochs, "best_epoch": best_epoch, "closed_form_val_mse": closed_form_val,     # validation MSE: the closed
                     "val_mse": best_val if np.isfinite(best_val) else None,                       # form's and the tested checkpoint's
                     "train_secs": round(time.time() - start, 1), "checkpoint": path}
        return net

    @torch.no_grad()
    def _evaluate(self, loader):
        self.model.eval()
        metrics = StreamMetrics()
        for x, y, m, s in loader:
            out = self.model(x.to(self.device), m.to(self.device), None, None, start=s.to(self.device))
            metrics.update(out.cpu().numpy(), y.numpy())
        if metrics.nonfinite:
            print("WARNING: {} of {} forecast values are NaN or inf".format(metrics.nonfinite, metrics.n))
        return metrics.result()

    def test(self):
        """test MSE, MAE and RMSE of the trained model"""
        args = self.args
        loader = make_loader(self.data["test"], args.test_batch_size or args.batch_size, False, args.num_workers)
        mse, mae = self._evaluate(loader)
        print("test mse:{:.6f}, mae:{:.6f}".format(mse, mae))
        return {"mse": mse, "mae": mae, "rmse": float(np.sqrt(mse))}
