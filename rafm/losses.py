"""Paper-aligned segmentation objectives (Implementation Details).

The manuscript reports BCE and soft Dice, but leaves lambda_BCE and lambda_Dice
symbolic.  The defaults below are an explicitly configurable *implementation
choice*, NOT independently verified weights of the experiments in the paper.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


class DiceLoss(nn.Module):
    def __init__(self, smooth=1.0):
        super().__init__()
        self.smooth = float(smooth)

    def forward(self, logits, target):
        p = torch.sigmoid(logits).flatten(1)
        t = target.flatten(1)
        inter = (p * t).sum(1)
        dice = (2 * inter + self.smooth) / (p.sum(1) + t.sum(1) + self.smooth)
        return 1 - dice.mean()


class BCEDiceLoss(nn.Module):
    def __init__(self, w_bce=0.5, w_dice=0.5, smooth=1.0):
        super().__init__()
        if w_bce < 0 or w_dice < 0 or w_bce + w_dice <= 0:
            raise ValueError('BCE/Dice weights must be nonnegative, with positive sum')
        self.dice = DiceLoss(smooth=smooth)
        self.w_bce = float(w_bce)
        self.w_dice = float(w_dice)

    def forward(self, logits, target):
        return (self.w_bce * F.binary_cross_entropy_with_logits(logits, target)
                + self.w_dice * self.dice(logits, target))


def get_loss(name='bce_dice', w_bce=0.5, w_dice=0.5, smooth=1.0):
    if name == 'bce_dice':
        return BCEDiceLoss(w_bce=w_bce, w_dice=w_dice, smooth=smooth)
    if name == 'dice':
        return DiceLoss(smooth=smooth)
    if name == 'bce':
        return nn.BCEWithLogitsLoss()
    raise ValueError(f'Unknown loss: {name}')
