import random

import numpy as np
import torch


def seed_everything(seed):
    random.seed(seed)
    torch.manual_seed(seed)
    np.random.seed(seed)


def pick_device(name):
    if name == "cuda" or (name == "auto" and torch.cuda.is_available()):
        if not torch.cuda.is_available():
            raise RuntimeError("--device cuda: CUDA is not available")
        return torch.device("cuda")
    return torch.device("cpu")


def adjust_learning_rate(optimizer, epoch, args):
    """After epoch `epoch` (1, 2, ...): type1 halves the rate every epoch; constant keeps it."""
    if args.lradj != "type1":
        return
    lr = args.learning_rate * 0.5 ** max(0, epoch - 1)
    for group in optimizer.param_groups:
        group["lr"] = lr * group.get("lr_scale", 1.0)
    print("Updating learning rate to {}".format(lr))


class EarlyStopping:
    """Saves the model whenever the validation loss improves; stops after `patience` epochs without improvement. A NaN or
    infinite validation loss counts as no improvement."""

    def __init__(self, patience=3):
        self.patience = patience
        self.counter = 0
        self.best_score = None
        self.early_stop = False
        self.val_loss_min = np.inf

    def __call__(self, val_loss, model, path):
        if not np.isfinite(val_loss):
            self.counter += 1
            print("EarlyStopping: validation loss {} is not finite (counter {} of {})".format(val_loss, self.counter, self.patience))
            self.early_stop = self.counter >= self.patience
            return
        score = -val_loss
        if self.best_score is not None and score < self.best_score:
            self.counter += 1
            print("EarlyStopping counter: {} out of {}".format(self.counter, self.patience))
            self.early_stop = self.counter >= self.patience
            return
        print("Validation loss decreased ({:.6f} --> {:.6f}).  Saving model ...".format(self.val_loss_min, val_loss))
        self.best_score = score
        self.val_loss_min = val_loss
        self.counter = 0
        torch.save(model.state_dict(), path)
