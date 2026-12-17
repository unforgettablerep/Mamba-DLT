import numpy as np


class StreamMetrics:
    """Test MSE and MAE as running float64 sums over the batches, so the test split need not be kept in memory."""

    def __init__(self):
        self.n = 0
        self.se = 0.0
        self.ae = 0.0
        self.nonfinite = 0

    def update(self, pred, true):
        """pred, true: numpy arrays of the same shape"""
        self.nonfinite += int(pred.size - np.isfinite(pred).sum())
        d = pred.astype(np.float64) - true.astype(np.float64)
        self.n += d.size
        self.se += np.square(d).sum()
        self.ae += np.abs(d).sum()

    def result(self):
        """(mse, mae)"""
        return float(self.se / self.n), float(self.ae / self.n)
