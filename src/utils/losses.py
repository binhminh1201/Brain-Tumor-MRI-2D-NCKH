"""
Module các Hàm Mất Mát (Loss Functions) cho bài toán Khoanh vùng & Phân loại U não 2D:
- DiceLoss2D: Đo độ chồng lấp vùng khối u, tự động bỏ qua lát cắt bình thường (mask toàn 0)
  để tránh phạt giả (DiceLoss=1.0) và triệt tiêu gradient trên lớp no_tumor.
- BCEDiceLoss2D: BCE giám sát đủ 4 lớp (ép nền ảnh lành về 0) + Dice giám sát hình dạng khối u.
- MultiTaskLoss2D: Kết hợp BCEDiceLoss (khoanh vùng) + Weighted CrossEntropyLoss (phân loại).
"""

from typing import Optional
import torch
import torch.nn as nn


class DiceLoss2D(nn.Module):
    """Hàm mất mát Dice Loss cho mặt nạ nhị phân 2D (tối ưu cho dữ liệu có cả lớp no_tumor)."""

    def __init__(self, smooth: float = 1.0, ignore_empty: bool = True):
        super().__init__()
        self.smooth = smooth
        self.ignore_empty = ignore_empty

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        probs = torch.sigmoid(logits)
        probs_flat = probs.view(probs.size(0), -1)
        targets_flat = targets.view(targets.size(0), -1)

        if self.ignore_empty:
            has_tumor = targets_flat.sum(dim=1) > 0.5
            if not torch.any(has_tumor):
                # Batch toàn ảnh không có u -> để BCE giám sát nền 0, Dice trả về 0 giữ đồ thị grad sạch
                return (probs_flat * 0.0).sum()
            probs_flat = probs_flat[has_tumor]
            targets_flat = targets_flat[has_tumor]

        intersection = (probs_flat * targets_flat).sum(dim=1)
        dice = (2.0 * intersection + self.smooth) / (
            probs_flat.sum(dim=1) + targets_flat.sum(dim=1) + self.smooth
        )
        return 1.0 - dice.mean()


class BCEDiceLoss2D(nn.Module):
    """
    Hàm mất mát kết hợp: L_total = bce_weight * L_BCE + dice_weight * L_Dice.
    - L_BCE giám sát toàn bộ lát cắt (cả có u và không có u).
    - L_Dice tập trung tối ưu độ chồng lấp ranh giới khối u trên các lát cắt có u.
    """

    def __init__(self, bce_weight: float = 0.5, dice_weight: float = 0.5):
        super().__init__()
        self.bce_weight = bce_weight
        self.dice_weight = dice_weight
        self.bce = nn.BCEWithLogitsLoss()
        self.dice = DiceLoss2D(smooth=1.0, ignore_empty=True)

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        loss_bce = self.bce(logits, targets)
        loss_dice = self.dice(logits, targets)
        return self.bce_weight * loss_bce + self.dice_weight * loss_dice


class MultiTaskLoss2D(nn.Module):
    """
    Hàm mất mát cho mô hình Đa nhiệm (LightweightMultiTaskUNet2D):
    Kết hợp lỗi Khoanh vùng (BCEDiceLoss) và lỗi Phân loại (Weighted CrossEntropyLoss).
    """

    def __init__(
        self,
        seg_weight: float = 1.0,
        cls_weight: float = 0.4,
        class_weights: Optional[torch.Tensor] = None,
        label_smoothing: float = 0.05,
    ):
        super().__init__()
        self.seg_weight = seg_weight
        self.cls_weight = cls_weight
        self.seg_loss_fn = BCEDiceLoss2D()
        self.cls_loss_fn = nn.CrossEntropyLoss(weight=class_weights, label_smoothing=label_smoothing)

    def forward(
        self,
        seg_logits: torch.Tensor,
        cls_logits: torch.Tensor,
        seg_targets: torch.Tensor,
        cls_targets: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        l_seg = self.seg_loss_fn(seg_logits, seg_targets)
        l_cls = self.cls_loss_fn(cls_logits, cls_targets)
        total = self.seg_weight * l_seg + self.cls_weight * l_cls
        return total, l_seg, l_cls
