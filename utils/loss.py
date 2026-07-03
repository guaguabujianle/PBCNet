import torch
import torch.nn.functional as F
import torch.nn as nn


class DiceLoss(nn.Module):
    def __init__(self, smooth=1e-6, ignore_background=True):
        super().__init__()
        self.smooth = smooth
        self.ignore_background = ignore_background

    def forward(self, y_pred, y_truth):
        """
        Differentiable multi-class Dice loss.

        Args:
            y_pred: logits/probabilities with shape [B, C, H, W]
            y_truth: class-index mask [B, H, W] or one-hot mask
        """
        num_classes = y_pred.shape[1]
        probs = torch.softmax(y_pred, dim=1)  # [B, C, H, W]
        target = self._to_one_hot(
            y_truth, num_classes, y_pred.device, y_pred.dtype
        )  # [B, C, H, W]

        probs = probs.flatten(start_dim=2)  # [B, C, H * W]
        target = target.flatten(start_dim=2)  # [B, C, H * W]

        if self.ignore_background and num_classes > 1:
            probs = probs[:, 1:]  # [B, C - 1, H * W]
            target = target[:, 1:]  # [B, C - 1, H * W]

        intersection = (probs * target).sum(dim=2)  # [B, C] or [B, C - 1]
        denominator = probs.sum(dim=2) + target.sum(dim=2)  # [B, C] or [B, C - 1]
        dice = (2.0 * intersection + self.smooth) / (denominator + self.smooth)  # [B, C] or [B, C - 1]
        return 1.0 - dice.mean()  # scalar

    @staticmethod
    def _to_one_hot(y_truth, num_classes, device, dtype):
        if y_truth.dim() == 4 and y_truth.shape[1] == 1:
            y_truth = y_truth.squeeze(1)

        if y_truth.dim() == 4:
            if y_truth.shape[1] == num_classes:
                return y_truth.to(device=device, dtype=dtype)
            if y_truth.shape[-1] == num_classes:
                return y_truth.permute(0, 3, 1, 2).to(device=device, dtype=dtype)
            raise ValueError(f"Unsupported one-hot target shape: {tuple(y_truth.shape)}")

        target = F.one_hot(y_truth.long(), num_classes).permute(0, 3, 1, 2)
        return target.to(device=device, dtype=dtype)


class CELoss(nn.Module):
    def __init__(self):
        super(CELoss, self).__init__()

    def forward(self, y_pred, y_truth):
        """
        Cross-entropy for logits [B, C, H, W] and either class-index or one-hot targets.
        """
        target = self._to_class_indices(y_truth, y_pred.shape[1], y_pred.device)
        return F.cross_entropy(y_pred, target)

    @staticmethod
    def _to_class_indices(y_truth, num_classes, device):
        if y_truth.dim() == 4 and y_truth.shape[1] == 1:
            y_truth = y_truth.squeeze(1)

        if y_truth.dim() == 4:
            if y_truth.shape[1] == num_classes:
                y_truth = y_truth.argmax(dim=1)
            elif y_truth.shape[-1] == num_classes:
                y_truth = y_truth.argmax(dim=-1)
            else:
                raise ValueError(f"Unsupported target shape: {tuple(y_truth.shape)}")

        return y_truth.to(device=device, dtype=torch.long)
