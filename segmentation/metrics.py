import numpy as np
import torch
from . import CLASSES


class SegmentationMetrics:
    """Rows=ground truth, columns=prediction; global pixel aggregation."""
    def __init__(self):
        self.matrix = np.zeros((4, 4), dtype=np.int64)

    def update(self, prediction, target):
        pred = torch.as_tensor(prediction).detach().cpu().numpy()
        true = torch.as_tensor(target).detach().cpu().numpy()
        if pred.shape != true.shape:
            raise ValueError("Prediction/target shapes differ")
        pred, true = pred.reshape(-1), true.reshape(-1)
        valid = true != 255
        pred, true = pred[valid], true[valid]
        if not (np.isin(true, range(4)).all() and np.isin(pred, range(4)).all()):
            raise ValueError("Class IDs must be 0..3 or ignored target 255")
        self.matrix += np.bincount(4*true.astype(int)+pred.astype(int), minlength=16).reshape(4, 4)

    def compute(self):
        matrix = self.matrix.astype(float)
        tp = np.diag(matrix)
        actual, predicted = matrix.sum(1), matrix.sum(0)
        union = actual + predicted - tp
        denom = actual + predicted
        iou = np.divide(tp, union, out=np.full(4, np.nan), where=union > 0)
        dice = np.divide(2*tp, denom, out=np.full(4, np.nan), where=denom > 0)
        def number(x):
            return float(x) if np.isfinite(x) else None
        return {"miou": number(np.nanmean(iou)) if np.isfinite(iou).any() else None,
                "macro_dice": number(np.nanmean(dice)) if np.isfinite(dice).any() else None,
                "pixel_accuracy": number(tp.sum()/matrix.sum()) if matrix.sum() else None,
                "per_class": {name: {"iou": number(iou[i]), "dice": number(dice[i]),
                                     "support_pixels": int(actual[i])} for i, name in enumerate(CLASSES)},
                "confusion_matrix": self.matrix.tolist(),
                "absent_class_policy": "exclude only when both prediction and truth are absent"}


class BoundaryMetrics:
    """Global class-transition boundary F1 at a fixed pixel tolerance."""
    def __init__(self, tolerance=2):
        self.tolerance = tolerance
        self.predicted = self.actual = self.precision_hits = self.recall_hits = 0

    def update(self, prediction, target):
        from torch.nn import functional as F
        from .losses import boundary_targets
        true_edges, _ = boundary_targets(target)
        pred_edges, _ = boundary_targets(prediction)
        radius = self.tolerance+1
        invalid = (target == 255).float()[:, None]
        valid = F.max_pool2d(invalid, 2*radius+1, 1, radius)[:, 0] == 0
        valid[:, :radius] = valid[:, -radius:] = False
        valid[:, :, :radius] = valid[:, :, -radius:] = False
        true_edges = true_edges.bool() & valid
        pred_edges = pred_edges.bool() & valid
        width = 2*self.tolerance+1
        true_near = F.max_pool2d(true_edges.float()[:, None], width, 1, self.tolerance)[:, 0].bool()
        pred_near = F.max_pool2d(pred_edges.float()[:, None], width, 1, self.tolerance)[:, 0].bool()
        self.predicted += int(pred_edges.sum())
        self.actual += int(true_edges.sum())
        self.precision_hits += int((pred_edges & true_near).sum())
        self.recall_hits += int((true_edges & pred_near).sum())

    def compute(self):
        if not self.predicted and not self.actual:
            return {"boundary_f1": None, "boundary_tolerance_pixels": self.tolerance}
        precision = self.precision_hits/max(1, self.predicted)
        recall = self.recall_hits/max(1, self.actual)
        return {"boundary_f1": 2*precision*recall/(precision+recall) if precision+recall else 0.0,
                "boundary_precision": precision, "boundary_recall": recall,
                "boundary_tolerance_pixels": self.tolerance}
