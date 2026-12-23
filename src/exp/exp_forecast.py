import os
import time

import numpy as np
import torch
import torch.nn as nn
from torch import optim

from src.data_provider.data_loader import load_splits, make_loader
from src.layers.DLT_layers import select_neighbours
from src.model.DLTNet import Model
from src.utils.losses import forecast_loss, lag_residual_loss
from src.utils.metrics import StreamMetrics
from src.utils.tools import EarlyStopping, adjust_learning_rate, pick_device


def checkpoint_name(args):
    label = "_" + args.des if args.des else ""
    return "{}_sl{}_pl{}_{}_s{}{}.pth".format(args.dataset, args.seq_len, args.pred_len, args.dn_train, args.seed, label)


class Experiment:
    """Training, validation and test of DLTNet on one dataset and horizon.

    Training loss: (1 - a) L + a L_lag (--lag_loss a; the pairs and lags of the model's neighbours, or the same pairs at
    lag 0 with --lag_loss_lags zero) + the model's extra_loss (--dn_aux x L of the base forecast), with L = (1 - b) MSE +
    b mean |F(e)| (--freq_loss b, 0.8; 0: the MSE), F the orthonormal DFT of the error e over the horizon (FreDF;
    src/utils/losses.py forecast_loss). --weight_decay: AdamW's decoupled weight decay on the trained parameters (the
    anchor stays fixed). Early stopping on the validation MSE over every validation window, checked after every epoch
    and, with --val_steps N, every N steps (the patience stays in epochs); the best checkpoint is tested. --warmup 1
    raises the learning rate linearly from 0 over the first epoch (of each stage). With the anchor (--dn_anchor probe)
    its cycle and linear map train at --dn_anchor_lr times the rate (0: fixed), and its validation loss is printed as
    epoch 0 (not a checkpoint). --dn_train twostage (validation guard): stage 1 trains the base with the transfer closed,
    stage 2 the transfer alone on the frozen base, kept only if it lowers the validation loss.
    """

    def __init__(self, args):
        self.args = args
        self.device = pick_device(args.device)
        print("device:", self.device)
        self.data = load_splits(args)                                  # sets args.enc_in
        self.model = Model(args).float().to(self.device)
        self.n_params = sum(p.numel() for p in self.model.parameters())
        print("parameters:", self.n_params)
        self.pairs = None                                              # (neighbours, lags) [C, k] of the lag-aligned loss
        self.info = {}

    def _loss_pairs(self):
        """the pairs of the lag-aligned loss: the neighbours [C, k] of the model and their peak lags, or lag 0 for all of
        them (--lag_loss_lags zero, the control: do the lags matter, or only the pairs?)"""
        net, args = self.model, self.args
        if hasattr(net, "idx"):
            idx, lag = net.idx, net.lag
        else:                                                          # the base alone: the same selection as the model's
            k = max(1, min(args.dlt_k, args.enc_in - 1))
            idx, lag = select_neighbours(self.data["train"].values, k, args.dlt_L, args.dlt_ccf_len, mode=args.dlt_neighbours, seed=args.seed)
            idx, lag = idx.to(self.device), lag.to(self.device)
        return idx, torch.zeros_like(lag) if args.lag_loss_lags == "zero" else lag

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
        if self.pairs is not None:
            loss = (1 - args.lag_loss) * loss + args.lag_loss * lag_residual_loss(out, y, *self.pairs)
        loss = loss + net.extra_loss(x, out, y)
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

    def _fit(self, optimizer, train_loader, val_loader, criterion, path, stopper, stage=""):
        """epochs with early stopping; returns (epochs run, best epoch, best validation loss). Stage 2 of the two-stage
        training ends at a NaN or infinite validation loss."""
        args = self.args
        best, best_epoch, epochs = stopper.val_loss_min, 0, 0
        warm = bool(getattr(args, "warmup", 0))                             # the first epoch of every stage
        for epoch in range(args.train_epochs):
            t0 = time.time()

            def check(step):                                           # a validation inside the epoch (--val_steps)
                nonlocal best, best_epoch
                val = self.vali(val_loader, criterion)
                print("{}Epoch: {} step {} | Vali Loss: {:.7f}".format(stage, epoch + 1, step, val))
                if np.isfinite(val) and val < best:
                    best, best_epoch = val, round(epoch + step / len(train_loader), 2)
                stopper(val, self.model, path)
                return stopper.early_stop

            train_loss, stopped = self._train_epoch(train_loader, optimizer, criterion, epoch, warm, None if stage.startswith("Stage 2") else check)
            epochs = epoch + 1
            if stopped:
                print("Early stopping")
                break
            val_loss = self.vali(val_loader, criterion)
            print("{}Epoch: {} | {:.1f}s | Train Loss: {:.7f} Vali Loss: {:.7f}".format(stage, epochs, time.time() - t0, train_loss, val_loss))
            if stage.startswith("Stage 2") and not np.isfinite(val_loss):
                print("Stage 2 stops: the validation loss is not finite")
                break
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
        """Before training: the neighbours, lags and anchor of the training split (model.prepare), the pairs of the
        lag-aligned loss and the optimizer of the first stage (with --dn_train twostage the transfer closed). Returns the
        optimizer; train() calls it, and scripts/efficiency.py times it."""
        args, net = self.args, self.model
        net.prepare(self.data["train"])                                # neighbours, lags and the anchor (training split)
        if args.lag_loss > 0:
            self.pairs = self._loss_pairs()
        two_stage = net.lag_train == "twostage"
        if two_stage:
            net.close_branch(True)
        params = net.backbone_parameters() if two_stage else list(net.parameters())
        scale = getattr(args, "dn_anchor_lr", 1.0) if net.anchor == "probe" else 1.0
        if scale != 1.0:                                               # the anchor at its own rate (0: frozen)
            anchor = {id(p) for p in net.anchor_parameters()}
            for p in net.anchor_parameters():
                p.requires_grad_(scale > 0)
            groups = [{"params": [p for p in params if id(p) not in anchor]}]
            if scale > 0:
                groups.append({"params": [p for p in params if id(p) in anchor], "lr": args.learning_rate * scale, "lr_scale": scale})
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
        two_stage = net.lag_train == "twostage"
        start = time.time()
        every = getattr(args, "val_steps", 0)                          # with --val_steps the patience stays in epochs
        stopper = EarlyStopping(args.patience * ((len(train_loader) - 1) // every + 1 if every > 0 else 1))
        anchor_val = None
        if net.anchor == "probe":                                      # the forecast the training starts from (not a checkpoint)
            anchor_val = self.vali(val_loader, criterion)
            print("Epoch: 0 (the anchor) | Vali Loss: {:.7f}".format(anchor_val))
        epochs, best_epoch, best_val = self._fit(optimizer, train_loader, val_loader, criterion, path, stopper, "Stage 1 " if two_stage else "")
        if stopper.best_score is None:
            print("WARNING: no finite validation loss; the last state is tested" if args.train_epochs else "--train_epochs 0: the initial state is tested")
            torch.save(net.state_dict(), path)
        net.load_state_dict(torch.load(path, map_location=self.device))
        self.info = {"epochs": epochs, "best_epoch": best_epoch, "anchor_val_mse": anchor_val,   # validation MSE: the anchor's and
                     "val_mse": best_val if np.isfinite(best_val) else None}                       # the tested checkpoint's
        if two_stage:
            net.close_branch(False)
            base = net.backbone_parameters()
            for p in base:
                p.requires_grad_(False)
            optimizer = self._optimizer(list(net.branch_parameters()))
            stopper = EarlyStopping(args.patience)
            begin = self.vali(val_loader, criterion)                   # the transfer starts at 0: the base's forecast
            stopper(begin, net, path)
            epochs2, best2, val2 = self._fit(optimizer, train_loader, val_loader, criterion, path, stopper, "Stage 2 ")
            for p in base:
                p.requires_grad_(True)
            net.load_state_dict(torch.load(path, map_location=self.device))
            kept = best2 > 0
            if kept:
                self.info["val_mse"] = val2
            if not kept:
                net.close_branch(True)                                 # the model stays the base of stage 1
            print("Transfer {} (validation loss {:.7f} -> {:.7f})".format("kept" if kept else "dropped: the model is the base", begin, val2))
            self.info.update({"stage2_epochs": epochs2, "transfer_kept": int(kept)})
        self.info["train_secs"] = round(time.time() - start, 1)
        self.info["checkpoint"] = path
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
        """test MSE and MAE of the trained model; with --dn_train twostage also those of the base of stage 1"""
        args, net = self.args, self.model
        loader = make_loader(self.data["test"], args.test_batch_size or args.batch_size, False, args.num_workers)
        out = {}
        two_stage = net.lag_train == "twostage"
        if two_stage and not net.lag_closed:                          # the transfer was kept: test the base alone too
            net.close_branch(True)
            out["stage1_mse"], out["stage1_mae"] = self._evaluate(loader)
            net.close_branch(False)
        out["mse"], out["mae"] = self._evaluate(loader)
        if two_stage and "stage1_mse" not in out:                     # dropped: the model is the base of stage 1
            out["stage1_mse"], out["stage1_mae"] = out["mse"], out["mae"]
        out["rmse"] = float(np.sqrt(out["mse"]))
        print("test mse:{:.6f}, mae:{:.6f}".format(out["mse"], out["mae"]))
        return out
