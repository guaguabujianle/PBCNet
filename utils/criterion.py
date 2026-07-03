import torch
import torch.nn as nn
import torch.nn.functional as F

from .loss import CELoss, DiceLoss


class MyCriterion(nn.Module):
    def __init__(self, boundary_weight=0.2, soft_boundary=True, soft_kernel_size=3):
        super(MyCriterion, self).__init__()
        self.DC = DiceLoss()
        self.CE = CELoss()
        self.boundary_weight = boundary_weight
        self.soft_boundary = soft_boundary
        self.soft_kernel_size = soft_kernel_size
        self.last_boundary_loss = None

    def forward(self, pred, label, boundary_preds=None):
        label = label.long()
        dice_loss = self.DC(pred, label)
        ce_loss = self.CE(pred, label)
        supervised_loss = 0.5 * ce_loss + 0.5 * dice_loss
        self.last_boundary_loss = None

        boundary_maps = self.split_aux_outputs(boundary_preds)
        if boundary_maps is not None:
            boundary_loss = self.boundary_loss(boundary_maps, label)
            self.last_boundary_loss = boundary_loss.detach()
            supervised_loss = supervised_loss + self.boundary_weight * boundary_loss

        return supervised_loss

    @staticmethod
    def split_aux_outputs(aux_outputs):
        if aux_outputs is None:
            return None
        if isinstance(aux_outputs, dict):
            return aux_outputs.get("boundary_maps")
        return aux_outputs

    @staticmethod
    def as_list(outputs):
        if outputs is None:
            return []
        if isinstance(outputs, torch.Tensor):
            return [outputs]
        return list(outputs)

    def boundary_loss(self, boundary_preds, label):
        losses = []
        for boundary_pred in self.as_list(boundary_preds):
            pred = boundary_pred.clamp(1e-6, 1 - 1e-6)
            target = self.make_boundary_target(
                label,
                pred.shape[-2:],
                channels=pred.shape[1],
                soft=self.soft_boundary,
                kernel_size=self.soft_kernel_size,
            )
            if pred.shape[1] != target.shape[1]:
                raise ValueError(
                    f"Boundary prediction has {pred.shape[1]} channels, "
                    f"but target has {target.shape[1]} channels."
                )

            bce_loss = F.binary_cross_entropy(pred, target, reduction='none')
            bce_loss = bce_loss.flatten(start_dim=2).mean(dim=2)
            dice_loss = self.binary_dice_loss(pred, target, reduce=False)
            sample_class_loss = 0.5 * bce_loss + 0.5 * dice_loss
            sample_loss = sample_class_loss.mean(dim=1)
            losses.append(sample_loss.mean())
        return torch.stack(losses).mean()

    @staticmethod
    def binary_dice_loss(pred, target, smooth=1e-6, reduce=True):
        pred_f = pred.flatten(start_dim=2)
        target_f = target.flatten(start_dim=2)
        intersection = (pred_f * target_f).sum(dim=2)
        pred_sum = pred_f.sum(dim=2)
        target_sum = target_f.sum(dim=2)

        dice = (2.0 * intersection + smooth) / (pred_sum + target_sum + smooth)
        empty_target = target_sum == 0
        if empty_target.any():
            # Empty class boundary at a scale: best prediction is no boundary for
            # that class channel. Keep the full [B, C] shape for torch.where.
            empty_dice = smooth / (pred_sum + smooth)
            dice = torch.where(empty_target, empty_dice, dice)
        loss = 1.0 - dice
        if reduce:
            return loss.mean()
        return loss

    @staticmethod
    def make_boundary_target(label, size=None, channels=1, soft=False, kernel_size=3):
        label = label.long()
        if size is not None and label.shape[-2:] != size:
            label = F.interpolate(
                label.unsqueeze(1).float(),
                size=size,
                mode='nearest'
            ).squeeze(1).long()

        if channels == 1:
            foreground_mask = ((label == 1) | (label == 2)).float().unsqueeze(1)
            boundary = MyCriterion.mask_to_boundary(foreground_mask)
        else:
            boundary = torch.cat([
                MyCriterion.mask_to_boundary((label == class_id).float().unsqueeze(1))
                for class_id in range(channels)
            ], dim=1)

        if soft:
            boundary = MyCriterion.make_soft_boundary(boundary, kernel_size=kernel_size)
        return boundary

    @staticmethod
    def mask_to_boundary(mask):
        max_pool = F.max_pool2d(mask, kernel_size=3, stride=1, padding=1)
        min_pool = -F.max_pool2d(-mask, kernel_size=3, stride=1, padding=1)
        return (max_pool - min_pool).clamp(0, 1)

    @staticmethod
    def make_soft_boundary(boundary, kernel_size=3):
        if kernel_size <= 1:
            return boundary
        if kernel_size % 2 == 0:
            kernel_size += 1

        if boundary.shape[-1] < kernel_size or boundary.shape[-2] < kernel_size:
            return boundary

        coords = torch.arange(kernel_size, dtype=boundary.dtype, device=boundary.device)
        coords = coords - (kernel_size - 1) / 2
        sigma = max(kernel_size / 3.0, 1e-6)
        kernel_1d = torch.exp(-(coords ** 2) / (2 * sigma ** 2))
        kernel_2d = kernel_1d[:, None] * kernel_1d[None, :]
        kernel_2d = kernel_2d / kernel_2d.max()
        kernel_2d = kernel_2d.view(1, 1, kernel_size, kernel_size)
        kernel_2d = kernel_2d.repeat(boundary.shape[1], 1, 1, 1)

        soft_boundary = F.conv2d(
            boundary,
            kernel_2d,
            padding=kernel_size // 2,
            groups=boundary.shape[1],
        )
        max_value = soft_boundary.flatten(start_dim=1).amax(dim=1).view(-1, 1, 1, 1)
        soft_boundary = torch.where(
            max_value > 0,
            soft_boundary / max_value.clamp_min(1e-6),
            soft_boundary,
        )
        return soft_boundary.clamp(0, 1)
