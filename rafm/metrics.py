"""Acc, Dice, Jaccard, Sensitivity, Specificity (Eq. 19-23) on binary masks (threshold 0.5).

Two aggregations are kept because papers differ and rarely say which they used:
  * per-image  : metric computed on each image, then averaged     ("mean_*")
  * global     : TP/FP/FN/TN summed over the whole set, then metric ("global_*")
"""
import numpy as np
import torch

NAMES = ("acc", "dice", "jaccard", "sens", "spec")


def _from_counts(tp, fp, fn, tn, eps=1e-7):
    # empty-mask convention: if there is no lesion and none is predicted, Dice/J/Sn = 1
    empty = (tp + fp + fn) == 0
    dice = np.where(empty, 1.0, 2 * tp / (2 * tp + fp + fn + eps))
    jac = np.where(empty, 1.0, tp / (tp + fp + fn + eps))
    sens = np.where((tp + fn) == 0, 1.0, tp / (tp + fn + eps))
    spec = np.where((tn + fp) == 0, 1.0, tn / (tn + fp + eps))
    acc = (tp + tn) / (tp + tn + fp + fn + eps)
    return dict(acc=acc, dice=dice, jaccard=jac, sens=sens, spec=spec)


@torch.no_grad()
def batch_counts(logits, target, thr=0.5):
    """Per-image (tp, fp, fn, tn) as float64 numpy arrays."""
    p = (torch.sigmoid(logits) > thr).flatten(1)
    t = (target > 0.5).flatten(1)
    tp = (p & t).sum(1)
    fp = (p & ~t).sum(1)
    fn = (~p & t).sum(1)
    tn = (~p & ~t).sum(1)
    return [c.cpu().double().numpy() for c in (tp, fp, fn, tn)]


class MetricAccumulator:
    def __init__(self):
        self.c = [[], [], [], []]
        self.ids = []

    def update(self, logits, target, ids=None, thr=0.5):
        for k, v in enumerate(batch_counts(logits, target, thr)):
            self.c[k].append(v)
        if ids is not None:
            self.ids.extend([i.item() if hasattr(i, "item") else i for i in ids])

    def per_image(self):
        tp, fp, fn, tn = (np.concatenate(x) for x in self.c)
        return _from_counts(tp, fp, fn, tn)

    def compute(self):
        tp, fp, fn, tn = (np.concatenate(x) for x in self.c)
        per = _from_counts(tp, fp, fn, tn)
        glob = _from_counts(*(np.array([x.sum()]) for x in (tp, fp, fn, tn)))
        out = {f"mean_{k}": float(per[k].mean()) for k in NAMES}
        out.update({f"global_{k}": float(glob[k][0]) for k in NAMES})
        return out
