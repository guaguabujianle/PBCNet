import torch
import torch.nn.functional as F
import torch.nn as nn


class DSC(nn.Module):
    def __init__(self, smooth=1e-6):
        super().__init__()
        self.smooth = smooth

    def forward(self, y_pred, y_truth):
        pred_mask = y_pred.argmax(dim=1).long()
        if y_truth.dim() == 4 and y_truth.shape[1] == 1:
            y_truth = y_truth.squeeze(1)
        target_mask = y_truth.long()

        y_pred_f = F.one_hot(pred_mask, 3).flatten(start_dim=0, end_dim=2)
        y_truth_f = F.one_hot(target_mask, 3).flatten(start_dim=0, end_dim=2)

        dice1 = (2.0 * (y_pred_f[:, 1] * y_truth_f[:, 1]).sum() + self.smooth) / (
            y_pred_f[:, 1].sum() + y_truth_f[:, 1].sum() + self.smooth
        )
        dice2 = (2.0 * (y_pred_f[:, 2] * y_truth_f[:, 2]).sum() + self.smooth) / (
            y_pred_f[:, 2].sum() + y_truth_f[:, 2].sum() + self.smooth
        )
        return dice1, dice2


class Acc(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, y_pred, y_truth):
        """
        :param y_pred: (BS,2)
        :param y_truth: (BS,)
        :return:
        """
        y_pred_t = y_pred.argmax(dim=1)
        cnt = torch.sum(y_pred_t == y_truth)

        return cnt
