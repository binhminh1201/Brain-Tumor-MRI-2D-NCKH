"""
Kịch bản Huấn luyện Mô hình Phân loại U não trên ảnh MRI 2D (Giai đoạn 2 — Đầu mục 1):
- Hỗ trợ kiến trúc: 'basic_cnn', 'mobilenet_v2', 'resnet18', 'resnet50', 'vgg16'.
- Tối ưu GPU 4 GB VRAM (Quadro T1000) với Mixed Precision (AMP FP16), Weighted CrossEntropy + Label Smoothing.
- Chọn checkpoint tốt nhất theo Val Macro-F1 -> lưu `outputs/checkpoints/best_cls_<model>.pth`.
- Đánh giá kép chuẩn NCKH:
  1. In-domain Test (505 ảnh chia theo PID): Accuracy, Macro-F1, Precision, Recall, Confusion Matrix.
  2. Cross-domain External Test (394 ảnh JPG từ Sartaj Testing): chứng minh khả năng chống Data Bias.
- Tự động lưu bảng tổng hợp `outputs/tables/cls_results.csv` và biểu đồ vào `outputs/figures/`.
"""

import argparse
from pathlib import Path
import random
import sys
import time
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

ROOT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT_DIR))

from src.config import (
    BATCH_SIZE,
    CHECKPOINT_DIR,
    CLASS_NAMES,
    FIGURES_DIR,
    IMAGE_SIZE,
    LEARNING_RATE,
    PROCESSED_DATA_DIR,
    RAW_DATA_DIR,
    SEED,
    TABLES_DIR,
    WEIGHT_DECAY,
)
from src.dataset import BrainMRIClassificationDataset, preprocess_mri_2d
from src.mri_io import read_image_unicode_gray, standardize_mri_and_mask_2d
from src.models.classifiers import build_classifier_2d


def seed_everything(seed: int = SEED) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def compute_class_weights(dataset: BrainMRIClassificationDataset, device: torch.device) -> torch.Tensor:
    counts = np.zeros(len(CLASS_NAMES), dtype=np.float32)
    for _, lbl in dataset.samples:
        counts[lbl] += 1.0
    counts = np.maximum(counts, 1.0)
    weights = counts.sum() / (len(CLASS_NAMES) * counts)
    return torch.tensor(weights, dtype=torch.float32, device=device)


@torch.no_grad()
def evaluate_classifier(model: nn.Module, loader: DataLoader, criterion: nn.Module, device: torch.device):
    model.eval()
    total_loss = 0.0
    all_preds, all_targets = [], []

    for images, labels in loader:
        images, labels = images.to(device, non_blocking=True), labels.to(device, non_blocking=True)
        logits = model(images)
        loss = criterion(logits, labels)
        total_loss += loss.item() * images.size(0)

        preds = torch.argmax(logits, dim=1)
        all_preds.extend(preds.cpu().numpy())
        all_targets.extend(labels.cpu().numpy())

    avg_loss = total_loss / max(1, len(loader.dataset))
    acc = accuracy_score(all_targets, all_preds) * 100.0
    macro_f1 = f1_score(all_targets, all_preds, average="macro", zero_division=0) * 100.0
    return avg_loss, acc, macro_f1, all_targets, all_preds


@torch.no_grad()
def evaluate_sartaj_cross_domain(model: nn.Module, device: torch.device):
    """Đánh giá ngoại miền trên tập Sartaj Testing (394 ảnh JPG độc lập, đủ 4 lớp)."""
    sartaj_root = RAW_DATA_DIR / "sartaj" / "extracted"
    testing_dirs = list(sartaj_root.rglob("Testing"))
    if not testing_dirs:
        return None
    tdir = testing_dirs[0]
    folder_map = {
        "no_tumor": 0,
        "glioma_tumor": 1,
        "meningioma_tumor": 2,
        "pituitary_tumor": 3,
    }
    model.eval()
    y_true, y_pred = [], []
    batch_tensors = []
    batch_labels = []

    def flush():
        if not batch_tensors:
            return
        x = torch.stack(batch_tensors, dim=0).to(device)
        preds = torch.argmax(model(x), dim=1).cpu().numpy()
        y_pred.extend(preds.tolist())
        y_true.extend(batch_labels)
        batch_tensors.clear()
        batch_labels.clear()

    for folder, cls_idx in folder_map.items():
        cdir = tdir / folder
        if not cdir.exists():
            continue
        for p in sorted(cdir.iterdir()):
            if p.suffix.lower() not in (".jpg", ".jpeg", ".png"):
                continue
            img = read_image_unicode_gray(p)
            std_img, _ = standardize_mri_and_mask_2d(img, mask=None, target_size=IMAGE_SIZE, crop_brain=True)
            tensor_img, _ = preprocess_mri_2d(std_img, target_size=IMAGE_SIZE, use_clahe=True, apply_crop=False, normalize_imagenet=True)
            batch_tensors.append(tensor_img)
            batch_labels.append(cls_idx)
            if len(batch_tensors) >= 32:
                flush()
    flush()

    if not y_true:
        return None
    acc = accuracy_score(y_true, y_pred) * 100.0
    macro_f1 = f1_score(y_true, y_pred, average="macro", zero_division=0) * 100.0
    cm = confusion_matrix(y_true, y_pred, labels=list(range(len(CLASS_NAMES))))
    return {"n": len(y_true), "acc": acc, "macro_f1": macro_f1, "cm": cm}


def save_plots(model_name: str, history: dict, y_true: list, y_pred: list) -> None:
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)

    # 1. Biểu đồ Loss & Val Accuracy / Macro-F1
    epochs = list(range(1, len(history["train_loss"]) + 1))
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 4))
    ax1.plot(epochs, history["train_loss"], label="Train Loss", linewidth=2)
    ax1.plot(epochs, history["val_loss"], label="Val Loss", linewidth=2)
    ax1.set_title(f"{model_name} - Loss")
    ax1.set_xlabel("Epoch")
    ax1.set_ylabel("Loss")
    ax1.grid(alpha=0.3)
    ax1.legend()

    ax2.plot(epochs, history["val_acc"], label="Val Acc (%)", linewidth=2)
    ax2.plot(epochs, history["val_f1"], label="Val Macro-F1 (%)", linewidth=2, linestyle="--")
    ax2.set_title(f"{model_name} - Validation Metrics")
    ax2.set_xlabel("Epoch")
    ax2.set_ylabel("%")
    ax2.grid(alpha=0.3)
    ax2.legend()
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / f"curve_cls_{model_name}.png", dpi=150)
    plt.close(fig)

    # 2. Confusion Matrix trên tập Test PID (505 ảnh)
    cm = confusion_matrix(y_true, y_pred, labels=list(range(len(CLASS_NAMES))))
    fig, ax = plt.subplots(figsize=(5.5, 4.8))
    im = ax.imshow(cm, cmap="Blues")
    ax.set_xticks(range(len(CLASS_NAMES)))
    ax.set_yticks(range(len(CLASS_NAMES)))
    ax.set_xticklabels(CLASS_NAMES, rotation=25, ha="right")
    ax.set_yticklabels(CLASS_NAMES)
    ax.set_xlabel("Dự đoán (Predicted)")
    ax.set_ylabel("Nhãn thật (Ground Truth)")
    ax.set_title(f"Confusion Matrix - {model_name} (Test PID)")
    thresh = cm.max() / 2.0
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(j, i, str(cm[i, j]), ha="center", va="center", color="white" if cm[i, j] > thresh else "black", fontweight="bold")
    plt.colorbar(im, ax=ax, fraction=0.046)
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / f"cm_cls_{model_name}.png", dpi=150)
    plt.close(fig)


def upsert_result_csv(row: dict) -> None:
    TABLES_DIR.mkdir(parents=True, exist_ok=True)
    csv_path = TABLES_DIR / "cls_results.csv"
    if csv_path.exists():
        df = pd.read_csv(csv_path)
        df = df[df["Model"] != row["Model"]]
        df = pd.concat([df, pd.DataFrame([row])], ignore_index=True)
    else:
        df = pd.DataFrame([row])
    df.to_csv(csv_path, index=False, encoding="utf-8-sig")


def train_one_model(model_name: str, epochs: int, batch_size: int, lr: float, pretrained: bool, use_amp: bool = False) -> dict:
    seed_everything(SEED)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = bool(use_amp and device.type == "cuda")
    print(f"\n{'='*76}")
    print(f"[*] HUẤN LUYỆN PHÂN LOẠI 2D: {model_name} | Device: {device} | FP16 AMP: {use_amp} | Epochs: {epochs} | BS: {batch_size} | LR: {lr}")
    print(f"{'='*76}")

    cls_dir = PROCESSED_DATA_DIR / "classification"
    train_ds = BrainMRIClassificationDataset(cls_dir / "train", augment=True, cache_in_ram=True)
    val_ds = BrainMRIClassificationDataset(cls_dir / "val", augment=False, cache_in_ram=True)
    test_ds = BrainMRIClassificationDataset(cls_dir / "test", augment=False, cache_in_ram=True)
    if len(train_ds) == 0:
        raise RuntimeError("Chưa có dữ liệu trong data/processed. Hãy chạy: python scripts/prepare_data.py --download-real")

    pin = device.type == "cuda"
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, num_workers=0, pin_memory=pin)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False, num_workers=0, pin_memory=pin)
    test_loader = DataLoader(test_ds, batch_size=batch_size, shuffle=False, num_workers=0, pin_memory=pin)

    model = build_classifier_2d(model_name, pretrained=pretrained).to(device)
    params_m = round(sum(p.numel() for p in model.parameters()) / 1e6, 3)

    class_weights = compute_class_weights(train_ds, device)
    criterion = nn.CrossEntropyLoss(weight=class_weights, label_smoothing=0.05)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=WEIGHT_DECAY)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=1e-6)
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    CHECKPOINT_DIR.mkdir(parents=True, exist_ok=True)
    best_ckpt = CHECKPOINT_DIR / f"best_cls_{model_name}.pth"
    best_val_f1 = -1.0
    best_val_acc = 0.0
    history = {"train_loss": [], "val_loss": [], "val_acc": [], "val_f1": []}

    t_start = time.perf_counter()
    for epoch in range(1, epochs + 1):
        model.train()
        train_loss = 0.0
        for images, labels in train_loader:
            images, labels = images.to(device, non_blocking=True), labels.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=use_amp):
                logits = model(images)
                loss = criterion(logits, labels)
            if not torch.isfinite(loss):
                raise RuntimeError(f"Phát hiện loss NaN/Inf ở {model_name} epoch {epoch}!")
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
        val_loss, val_acc, val_f1, _, _ = evaluate_classifier(model, val_loader, criterion, device)

        history["train_loss"].append(train_loss)
        history["val_loss"].append(val_loss)
        history["val_acc"].append(val_acc)
        history["val_f1"].append(val_f1)

        marker = ""
        if val_f1 >= best_val_f1:
            best_val_f1 = val_f1
            best_val_acc = val_acc
            torch.save(model.state_dict(), best_ckpt)
            marker = " [BEST]"

        print(f"Epoch [{epoch:02d}/{epochs:02d}] | Train Loss: {train_loss:.4f} | Val Loss: {val_loss:.4f} | Val Acc: {val_acc:.2f}% | Val F1: {val_f1:.2f}%{marker}")

    train_min = round((time.perf_counter() - t_start) / 60.0, 2)
    model.load_state_dict(torch.load(best_ckpt, map_location=device, weights_only=True))
    _, test_acc, test_f1, y_true, y_pred = evaluate_classifier(model, test_loader, criterion, device)

    print(f"\n[+] KẾT QUẢ IN-DOMAIN TEST PID ({len(y_true)} ảnh) — {model_name}:")
    print(f"    Test Acc: {test_acc:.2f}% | Test Macro-F1: {test_f1:.2f}% | Train time: {train_min} min")
    print(classification_report(y_true, y_pred, target_names=CLASS_NAMES, digits=4, zero_division=0))

    save_plots(model_name, history, y_true, y_pred)

    cross = evaluate_sartaj_cross_domain(model, device)
    cross_acc = round(cross["acc"], 2) if cross else None
    cross_f1 = round(cross["macro_f1"], 2) if cross else None
    if cross:
        print(f"[+] KẾT QUẢ CROSS-DOMAIN SARTAJ JPG ({cross['n']} ảnh) — Acc: {cross_acc:.2f}% | Macro-F1: {cross_f1:.2f}%")
        print("    Cross-domain Confusion Matrix (no_tumor, glioma, meningioma, pituitary):")
        print(cross["cm"])

    ckpt_mb = round(best_ckpt.stat().st_size / (1024.0 * 1024.0), 2)
    row = {
        "Model": model_name,
        "Params_M": params_m,
        "Ckpt_MB": ckpt_mb,
        "Epochs": epochs,
        "Train_Min": train_min,
        "Best_Val_Acc": round(best_val_acc, 2),
        "Best_Val_F1": round(best_val_f1, 2),
        "Test_PID_Acc": round(test_acc, 2),
        "Test_PID_MacroF1": round(test_f1, 2),
        "Cross_Sartaj_Acc": cross_acc,
        "Cross_Sartaj_MacroF1": cross_f1,
    }
    upsert_result_csv(row)
    return row


def main():
    parser = argparse.ArgumentParser(description="Huấn luyện mạng CNN 2D phân loại u não MRI")
    parser.add_argument("--model", type=str, default="mobilenet_v2", help="Tên model ('basic_cnn', 'mobilenet_v2', 'resnet18', 'resnet50', 'vgg16', 'all' hoặc danh sách cách nhau bởi dấu phẩy)")
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=BATCH_SIZE)
    parser.add_argument("--lr", type=float, default=LEARNING_RATE)
    parser.add_argument("--amp", action="store_true", help="Bật FP16 AMP (mặc định tắt để tránh tràn số FP16 trên Quadro T1000/TU117)")
    parser.add_argument("--no-pretrained", action="store_true", help="Không tải trọng số ImageNet")
    args = parser.parse_args()

    defaults = {
        "basic_cnn": (max(args.epochs, 25), 16, 5e-4),
        "mobilenet_v2": (args.epochs, 16, 2e-4),
        "resnet18": (args.epochs, 16, 1.5e-4),
        "resnet50": (args.epochs, 12, 1e-4),
        "vgg16": (args.epochs, 8, 1e-4),
    }

    if args.model == "all":
        targets = ["basic_cnn", "mobilenet_v2", "resnet18", "resnet50"]
    else:
        targets = [m.strip() for m in args.model.split(",") if m.strip()]

    summary = []
    for m_name in targets:
        ep, bs, lr = defaults.get(m_name, (args.epochs, args.batch_size, args.lr))
        if len(targets) == 1:
            ep, bs = args.epochs, args.batch_size
            if args.lr != LEARNING_RATE:
                lr = args.lr
        summary.append(train_one_model(m_name, epochs=ep, batch_size=bs, lr=lr, pretrained=not args.no_pretrained, use_amp=args.amp))
    if len(summary) > 1:
        print("\n================ BẢNG TỔNG HỢP PHÂN LOẠI 4 LỚP (ĐÃ LƯU outputs/tables/cls_results.csv) ================")
        print(pd.DataFrame(summary).to_string(index=False))


if __name__ == "__main__":
    main()
