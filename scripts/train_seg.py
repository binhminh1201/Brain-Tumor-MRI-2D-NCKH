"""
Kịch bản Huấn luyện Mô hình Khoanh vùng Khối u 2D U-Net & Multi-Task U-Net (Giai đoạn 3, 4 & 5):
- Hỗ trợ đối sánh:
  1. 'standard_unet': U-Net 2D truyền thống (Baseline nặng ~31M tham số).
  2. 'light_multitask_unet': U-Net 2D siêu nhẹ Đa nhiệm (hỗ trợ quét --base-filters 8/16/24/32/48 tìm Điểm vàng).
- Sử dụng AMP FP16 (an toàn cho GPU 4 GB VRAM), Weighted MultiTaskLoss2D (DiceLoss bỏ qua mask rỗng no_tumor),
  và báo cáo tách bạch chuẩn y khoa: Tumor-only Dice/IoU + No-Tumor FP Pixel Rate + Cls Accuracy/Macro-F1.
"""

import argparse
import json
from pathlib import Path
import random
import sys
import time
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score
import torch
from torch.utils.data import DataLoader

ROOT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT_DIR))

from src.config import BATCH_SIZE, CHECKPOINT_DIR, CLASS_NAMES, LEARNING_RATE, PROCESSED_DATA_DIR, SEED, TABLES_DIR, WEIGHT_DECAY
from src.dataset import BrainMRISegmentationDataset
from src.models.unet_2d import LightweightMultiTaskUNet2D, StandardUNet2D
from src.utils.losses import BCEDiceLoss2D, MultiTaskLoss2D
from src.utils.metrics import compute_detailed_segmentation_metrics_2d


def seed_everything(seed: int = SEED) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def load_seg_split(split: str, augment: bool) -> BrainMRISegmentationDataset:
    seg_dir = PROCESSED_DATA_DIR / "segmentation" / split
    labels_path = seg_dir / "labels.json"
    labels_dict = json.loads(labels_path.read_text(encoding="utf-8")) if labels_path.exists() else {}
    return BrainMRISegmentationDataset(
        images_dir=seg_dir / "images",
        masks_dir=seg_dir / "masks",
        labels_dict=labels_dict,
        augment=augment,
    )


def compute_seg_class_weights(ds: BrainMRISegmentationDataset, device: torch.device) -> torch.Tensor:
    counts = np.zeros(len(CLASS_NAMES), dtype=np.float32)
    for p in ds.image_paths:
        lbl = ds.labels_dict.get(p.name, 1)
        counts[lbl] += 1.0
    counts = np.maximum(counts, 1.0)
    w = counts.sum() / (len(CLASS_NAMES) * counts)
    return torch.tensor(w, dtype=torch.float32, device=device)


@torch.no_grad()
def evaluate_seg(model, loader, is_multitask: bool, device: torch.device) -> dict:
    model.eval()
    t_dice, t_iou, t_cnt = 0.0, 0.0, 0
    e_fp, e_clean, e_cnt = 0.0, 0, 0
    y_true, y_pred = [], []

    for images, masks, labels in loader:
        images, masks, labels = images.to(device, non_blocking=True), masks.to(device, non_blocking=True), labels.to(device, non_blocking=True)
        if is_multitask:
            seg_logits, cls_logits = model(images)
            preds = torch.argmax(cls_logits, dim=1)
            y_pred.extend(preds.cpu().numpy().tolist())
            y_true.extend(labels.cpu().numpy().tolist())
        else:
            seg_logits = model(images)

        dm = compute_detailed_segmentation_metrics_2d(seg_logits, masks)
        t_dice += dm["tumor_dice_sum"]
        t_iou += dm["tumor_iou_sum"]
        t_cnt += dm["tumor_count"]
        e_fp += dm["empty_fp_rate_sum"]
        e_clean += dm["empty_clean_count"]
        e_cnt += dm["empty_count"]

    res = {
        "tumor_dice": (t_dice / max(1, t_cnt)) * 100.0,
        "tumor_iou": (t_iou / max(1, t_cnt)) * 100.0,
        "empty_fp_pct": (e_fp / max(1, e_cnt)) * 100.0,
        "empty_spec_pct": (e_clean / max(1, e_cnt)) * 100.0,
        "cls_acc": accuracy_score(y_true, y_pred) * 100.0 if is_multitask and y_true else None,
        "cls_f1": f1_score(y_true, y_pred, average="macro", zero_division=0) * 100.0 if is_multitask and y_true else None,
    }
    return res


def upsert_seg_csv(row: dict) -> None:
    TABLES_DIR.mkdir(parents=True, exist_ok=True)
    csv_path = TABLES_DIR / "seg_results.csv"
    if csv_path.exists():
        df = pd.read_csv(csv_path)
        df = df[df["Run_Name"] != row["Run_Name"]]
        df = pd.concat([df, pd.DataFrame([row])], ignore_index=True)
    else:
        df = pd.DataFrame([row])
    df.to_csv(csv_path, index=False, encoding="utf-8-sig")


def main():
    parser = argparse.ArgumentParser(description="Huấn luyện mạng 2D U-Net khoanh vùng & phân loại u não")
    parser.add_argument("--model", type=str, default="light_multitask_unet", choices=["standard_unet", "light_multitask_unet"])
    parser.add_argument("--base-filters", type=int, default=32, help="Số kênh khởi đầu cho light_multitask_unet (8/16/24/32/48)")
    parser.add_argument("--epochs", type=int, default=35)
    parser.add_argument("--batch-size", type=int, default=BATCH_SIZE)
    parser.add_argument("--lr", type=float, default=LEARNING_RATE * 5)
    parser.add_argument("--amp", action="store_true", help="Bật FP16 AMP (mặc định tắt để tránh tràn số FP16 trên Quadro T1000)")
    args = parser.parse_args()

    seed_everything(SEED)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = bool(args.amp and device.type == "cuda")
    is_multitask = args.model == "light_multitask_unet"

    bs = min(args.batch_size, 8) if (args.model == "standard_unet" and device.type == "cuda") else args.batch_size
    run_name = args.model if (not is_multitask or args.base_filters == 32) else f"{args.model}_f{args.base_filters}"
    print(f"[*] Thiết bị: {device} | FP16 AMP: {use_amp} | Run: {run_name} | BS: {bs} | Epochs: {args.epochs}")

    train_ds = load_seg_split("train", augment=True)
    val_ds = load_seg_split("val", augment=False)
    test_ds = load_seg_split("test", augment=False)
    if len(train_ds) == 0:
        print("[!] Chưa có dữ liệu. Hãy chạy: python scripts/prepare_data.py --download-real")
        return

    pin = device.type == "cuda"
    train_loader = DataLoader(train_ds, batch_size=bs, shuffle=True, num_workers=0, pin_memory=pin)
    val_loader = DataLoader(val_ds, batch_size=bs, shuffle=False, num_workers=0, pin_memory=pin)
    test_loader = DataLoader(test_ds, batch_size=bs, shuffle=False, num_workers=0, pin_memory=pin)

    if is_multitask:
        model = LightweightMultiTaskUNet2D(base_filters=args.base_filters, enable_classification_head=True).to(device)
        c_weights = compute_seg_class_weights(train_ds, device)
        criterion = MultiTaskLoss2D(seg_weight=1.0, cls_weight=0.4, class_weights=c_weights, label_smoothing=0.05)
    else:
        model = StandardUNet2D().to(device)
        criterion = BCEDiceLoss2D()

    params_m = round(sum(p.numel() for p in model.parameters()) / 1e6, 3)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=WEIGHT_DECAY)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs, eta_min=1e-6)
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    CHECKPOINT_DIR.mkdir(parents=True, exist_ok=True)
    best_ckpt = CHECKPOINT_DIR / f"best_seg_{run_name}.pth"
    best_score = -1.0

    t0 = time.perf_counter()
    for epoch in range(1, args.epochs + 1):
        model.train()
        train_loss = 0.0
        for images, masks, labels in train_loader:
            images, masks, labels = images.to(device, non_blocking=True), masks.to(device, non_blocking=True), labels.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)

            with torch.amp.autocast("cuda", enabled=use_amp):
                if is_multitask:
                    seg_logits, cls_logits = model(images)
                    loss, _, _ = criterion(seg_logits, cls_logits, masks, labels)
                else:
                    seg_logits = model(images)
                    loss = criterion(seg_logits, masks)

            if not torch.isfinite(loss):
                raise RuntimeError(f"Phát hiện loss NaN/Inf ở {run_name} epoch {epoch}!")
            if use_amp:
                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                scaler.step(optimizer)
                scaler.update()
            else:
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
            train_loss += loss.item() * images.size(0)

        scheduler.step()
        train_loss /= len(train_ds)
        vm = evaluate_seg(model, val_loader, is_multitask, device)
        score = vm["tumor_dice"] + (0.25 * vm["cls_f1"] if is_multitask else 0.0)

        marker = ""
        if score >= best_score:
            best_score = score
            torch.save(model.state_dict(), best_ckpt)
            marker = " [BEST]"

        cls_str = f" | Val Cls Acc: {vm['cls_acc']:.2f}% (F1: {vm['cls_f1']:.2f}%)" if is_multitask else ""
        print(
            f"Epoch [{epoch:02d}/{args.epochs:02d}] | Loss: {train_loss:.4f} | "
            f"Val Tumor Dice: {vm['tumor_dice']:.2f}% | IoU: {vm['tumor_iou']:.2f}% | "
            f"NoTumor FP: {vm['empty_fp_pct']:.3f}%{cls_str}{marker}"
        )

    train_min = round((time.perf_counter() - t0) / 60.0, 2)
    model.load_state_dict(torch.load(best_ckpt, map_location=device, weights_only=True))
    tm = evaluate_seg(model, test_loader, is_multitask, device)

    print(f"\n[+] KẾT QUẢ TẬP TEST ĐỘC LẬP ({run_name} | {params_m}M params | {train_min} min):")
    print(f"    Tumor-only Dice : {tm['tumor_dice']:.2f}%")
    print(f"    Tumor-only IoU  : {tm['tumor_iou']:.2f}%")
    print(f"    No-Tumor FP Rate: {tm['empty_fp_pct']:.3f}% (Clean Spec: {tm['empty_spec_pct']:.2f}%)")
    if is_multitask:
        print(f"    Cls Accuracy    : {tm['cls_acc']:.2f}% | Macro-F1: {tm['cls_f1']:.2f}%")

    row = {
        "Run_Name": run_name,
        "Model": args.model,
        "Base_Filters": args.base_filters if is_multitask else 64,
        "Params_M": params_m,
        "Ckpt_MB": round(best_ckpt.stat().st_size / (1024.0 * 1024.0), 2),
        "Epochs": args.epochs,
        "Train_Min": train_min,
        "Test_Tumor_Dice": round(tm["tumor_dice"], 2),
        "Test_Tumor_IoU": round(tm["tumor_iou"], 2),
        "Test_NoTumor_FP_Pct": round(tm["empty_fp_pct"], 3),
        "Test_NoTumor_Spec_Pct": round(tm["empty_spec_pct"], 2),
        "Test_Cls_Acc": round(tm["cls_acc"], 2) if is_multitask else None,
        "Test_Cls_MacroF1": round(tm["cls_f1"], 2) if is_multitask else None,
    }
    upsert_seg_csv(row)


if __name__ == "__main__":
    main()
