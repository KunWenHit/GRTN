"""Choose one epoch and threshold on the complete validation set."""

import numpy as np
from sklearn.metrics import roc_auc_score
from .data import check

GRID = np.linspace(0.05, 0.95, 19)


class Selection:
    def __init__(self, scope):
        self.scope, self.best, self.last = scope, None, 0

    def observe(self, epoch, ids, positive_probability):
        check(
            epoch == self.last + 1 and np.array_equal(ids, self.scope.val_ids),
            "expected entire ordered validation set",
        )
        p = np.asarray(positive_probability)
        y = self.scope.val_y
        check(
            p.shape == y.shape and np.isfinite(p).all() and p.min() >= 0 and p.max() <= 1,
            "invalid probability",
        )
        # Same promoted comparison, EPS and argmax tie policy as EOGFD.
        p = p.astype(np.float64)
        positives = int(y.sum())
        scores = []
        for t in GRID:
            hit = p > t
            tp = int(y[hit].sum())
            fp = int(hit.sum()) - tp
            fn = positives - tp
            tn = len(y) - positives - fp
            scores.append(tp / (2 * tp + fp + fn + 1e-10) + tn / (2 * tn + fp + fn + 1e-10))
        i = int(np.argmax(scores))
        self.last = epoch
        row = dict(
            epoch=epoch,
            threshold=float(GRID[i]),
            Macro_F1=float(scores[i]),
            AUROC=float(roc_auc_score(y, p)),
        )
        improved = self.best is None or row["Macro_F1"] > self.best["Macro_F1"]
        if improved:
            self.best = row.copy()
        return row, improved
