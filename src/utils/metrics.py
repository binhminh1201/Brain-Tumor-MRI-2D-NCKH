"""
Module tính toán các chỉ số đánh giá (Evaluation Metrics) cho Báo cáo & Bài báo NCKH:
1. Chỉ số Phân loại: Accuracy, Precision, Recall, Macro-F1.
2. Chỉ số Khoanh vùng 2D tách bạch chuẩn y khoa:
   - Tumor-only Dice & IoU (chấm riêng trên lát cắt có khối u, không bị nhiễu bởi mask rỗng).
   - No-Tumor False-Positive Pixel Rate & Image-level Specificity (chấm riêng trên lát cắt não lành).
3. Chỉ số Y khoa trên ảnh 2D: Diện tích khối u (pixel, %), Tâm khối u (x, y).
"""

from typing import Dict
import numpy as np
import torch
from scipy.ndimage import binary_erosion, distance_transform_edt


@torch.no_grad()
def compute_segmentation_metrics_2d(
    logits: torch.Tensor,
    targets: torch.Tensor,
    threshold: float = 0.5,
    smooth: float = 1e-6,
) -> Dict[str, float]:
    """Tính nhanh Dice Score và IoU trung bình trên batch ảnh 2D."""
    probs = torch.sigmoid(logits)
    preds = (probs > threshold).float()

    preds_flat = preds.view(preds.size(0), -1)
    targets_flat = targets.view(targets.size(0), -1)

    intersection = (preds_flat * targets_flat).sum(dim=1)
    union = preds_flat.sum(dim=1) + targets_flat.sum(dim=1) - intersection

    dice = (2.0 * intersection + smooth) / (preds_flat.sum(dim=1) + targets_flat.sum(dim=1) + smooth)
    iou = (intersection + smooth) / (union + smooth)

    return {
        "dice": float(dice.mean().item()),
        "iou": float(iou.mean().item()),
    }


@torch.no_grad()
def compute_detailed_segmentation_metrics_2d(
    logits: torch.Tensor,
    targets: torch.Tensor,
    threshold: float = 0.5,
    smooth: float = 1e-6,
) -> Dict[str, float]:
    """
    Tính tách bạch chỉ số khoanh vùng cho 2 nhóm ảnh:
    - Lát cắt có u (targets.sum > 0): tumor_dice_sum, tumor_iou_sum, tumor_count.
    - Lát cắt não lành (targets.sum == 0): empty_fp_rate_sum (tỷ lệ pixel báo nhầm), empty_clean_count (<0.1% FP), empty_count.
    """
    probs = torch.sigmoid(logits)
    preds = (probs > threshold).float()

    preds_flat = preds.view(preds.size(0), -1)
    targets_flat = targets.view(targets.size(0), -1)
    total_px = float(preds_flat.size(1))

    has_tumor = targets_flat.sum(dim=1) > 0.5
    no_tumor = ~has_tumor

    tumor_dice_sum, tumor_iou_sum, tumor_count = 0.0, 0.0, 0
    if torch.any(has_tumor):
        p_t = preds_flat[has_tumor]
        y_t = targets_flat[has_tumor]
        inter = (p_t * y_t).sum(dim=1)
        union = p_t.sum(dim=1) + y_t.sum(dim=1) - inter
        dice = (2.0 * inter + smooth) / (p_t.sum(dim=1) + y_t.sum(dim=1) + smooth)
        iou = (inter + smooth) / (union + smooth)
        tumor_dice_sum = float(dice.sum().item())
        tumor_iou_sum = float(iou.sum().item())
        tumor_count = int(has_tumor.sum().item())

    empty_fp_rate_sum, empty_clean_count, empty_count = 0.0, 0, 0
    if torch.any(no_tumor):
        p_e = preds_flat[no_tumor]
        fp_rates = p_e.sum(dim=1) / total_px
        empty_fp_rate_sum = float(fp_rates.sum().item())
        empty_clean_count = int((fp_rates < 0.001).sum().item())
        empty_count = int(no_tumor.sum().item())

    return {
        "tumor_dice_sum": tumor_dice_sum,
        "tumor_iou_sum": tumor_iou_sum,
        "tumor_count": tumor_count,
        "empty_fp_rate_sum": empty_fp_rate_sum,
        "empty_clean_count": empty_clean_count,
        "empty_count": empty_count,
    }


@torch.no_grad()
def segmentation_metrics_per_image(logits: torch.Tensor, targets: torch.Tensor, threshold: float = 0.5) -> Dict[str, np.ndarray]:
    """
    Chỉ số của TỪNG ảnh trong batch. Dice/IoU/Precision/Recall chỉ có nghĩa với ảnh có u (has_tumor = True);
    ảnh không u được đánh giá bằng số pixel tô nhầm (pred_pixels > 0 là báo động giả).
    """
    preds = (torch.sigmoid(logits.float()) > threshold).flatten(1).float()
    refs = (targets > 0.5).flatten(1).float()
    inter, p, t = (preds * refs).sum(1), preds.sum(1), refs.sum(1)
    out = {
        "dice": 2 * inter / (p + t).clamp(min=1),
        "iou": inter / (p + t - inter).clamp(min=1),
        "precision": inter / p.clamp(min=1),
        "recall": inter / t.clamp(min=1),
        "pred_pixels": p,
        "true_pixels": t,
        "has_tumor": t > 0,
    }
    return {k: v.cpu().numpy() for k, v in out.items()}


def hd95_2d(pred: np.ndarray, target: np.ndarray) -> float:
    """
    Khoảng cách Hausdorff 95% giữa hai đường viền, đơn vị pixel trên ảnh 256x256 (càng nhỏ càng tốt).
    Nếu mô hình bỏ sót hoàn toàn khối u thì trả về độ dài đường chéo ảnh (mức phạt lớn nhất).
    """
    pred, target = pred.astype(bool), target.astype(bool)
    if not target.any():
        return float("nan")
    if not pred.any():
        return float(np.hypot(*target.shape))
    edge_p = pred & ~binary_erosion(pred)
    edge_t = target & ~binary_erosion(target)
    d_pt = distance_transform_edt(~edge_t)[edge_p]
    d_tp = distance_transform_edt(~edge_p)[edge_t]
    return float(max(np.percentile(d_pt, 95), np.percentile(d_tp, 95)))


def analyze_tumor_geometry_2d(binary_mask_2d: np.ndarray) -> Dict[str, float]:
    """Phân tích hình học khối u trên mặt nạ 2D (diện tích pixel, %, tâm x/y)."""
    mask_bool = binary_mask_2d > 0
    total_pixels = mask_bool.size
    tumor_pixels = int(np.sum(mask_bool))
    area_ratio_percent = (tumor_pixels / total_pixels) * 100.0

    if tumor_pixels > 0:
        y_indices, x_indices = np.where(mask_bool)
        center_x = float(np.mean(x_indices))
        center_y = float(np.mean(y_indices))
    else:
        center_x, center_y = -1.0, -1.0

    return {
        "tumor_pixels": tumor_pixels,
        "area_ratio_percent": round(area_ratio_percent, 2),
        "center_x": round(center_x, 1),
        "center_y": round(center_y, 1),
    }
