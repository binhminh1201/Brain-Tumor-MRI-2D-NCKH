"""
Kịch bản Huấn luyện Mô hình Khoanh vùng Khối u 2D U-Net & Multi-Task U-Net (Giai đoạn 3, 4 & 5):
- Hỗ trợ đối sánh:
  1. 'standard_unet': U-Net 2D truyền thống (Baseline nặng ~31M tham số).
  2. 'light_multitask_unet': U-Net 2D siêu nhẹ Đa nhiệm (hỗ trợ quét --base-filters 8/16/24/32/48 tìm Điểm vàng).
  3. 'mobilenetv2_unet': bản mở rộng, Encoder MobileNetV2 đã huấn luyện sẵn trên ImageNet.
- Thí nghiệm của Đầu mục 2 (mỗi cặp so sánh chỉ khác một yếu tố), chạy bằng `--config`:
    A  U-Net nhẹ, KHÔNG CLAHE, không nhánh phân loại
    B  U-Net nhẹ, CLAHE, không nhánh phân loại     (B so với A: tác dụng của CLAHE)
    C  = --model light_multitask_unet              (C so với B: tác dụng của đa nhiệm)
    D  = --model standard_unet                     (D so với B: cái giá của việc làm nhẹ)
    E  = --model mobilenetv2_unet                  (E so với C: tác dụng của Encoder huấn luyện sẵn)
    F  = E thêm --strong-aug, huấn luyện dài hơn   (bản tối ưu Dice; khác E ở hai yếu tố nên không dùng để so từng yếu tố)
- Mặc định bỏ ảnh no_tumor trùng (cột duplicate_of trong manifest.csv); `--keep-duplicates` để dùng đủ 3.564 ảnh.
- Chạy lại cùng lệnh sẽ huấn luyện tiếp từ epoch đang dở.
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

from src.config import BATCH_SIZE, CHECKPOINT_DIR, CLASS_NAMES, LEARNING_RATE, PROCESSED_DATA_DIR, SEED, SPLITS_DIR, TABLES_DIR, WEIGHT_DECAY
from src.dataset import BrainMRISegmentationDataset
from src.models.unet_2d import LightweightMultiTaskUNet2D, MobileNetV2MultiTaskUNet2D, StandardUNet2D
from src.utils.losses import BCEDiceLoss2D, MultiTaskLoss2D
from src.utils.metrics import compute_detailed_segmentation_metrics_2d


EXPERIMENTS = {
    "A": {"model": "light_unet", "clahe": False},
    "B": {"model": "light_unet", "clahe": True},
    "C": {"model": "light_multitask_unet", "clahe": True},
    "D": {"model": "standard_unet", "clahe": True},
    "E": {"model": "mobilenetv2_unet", "clahe": True},
    "F": {"model": "mobilenetv2_unet", "clahe": True, "strong_aug": True},
}
MODEL_NAMES = ["standard_unet", "light_multitask_unet", "light_unet", "mobilenetv2_unet"]
MULTITASK_MODELS = {"light_multitask_unet", "mobilenetv2_unet"}


def build_seg_model(name: str, base_filters: int = 32, pretrained: bool = False) -> torch.nn.Module:
    if name == "standard_unet":
        return StandardUNet2D()
    if name == "mobilenetv2_unet":
        return MobileNetV2MultiTaskUNet2D(pretrained=pretrained)
    return LightweightMultiTaskUNet2D(base_filters=base_filters, enable_classification_head=name in MULTITASK_MODELS)


def make_run_name(model: str, base_filters: int = 32, clahe: bool = True, strong_aug: bool = False, seed: int = SEED) -> str:
    """Tên lần chạy; cấu hình mặc định giữ đúng tên checkpoint mà app và script ONNX đang dùng."""
    name = model
    if model.startswith("light") and base_filters != 32:
        name += f"_f{base_filters}"
    if not clahe:
        name += "_noclahe"
    if strong_aug:
        name += "_strongaug"
    if seed != SEED:
        name += f"_seed{seed}"
    return name


def seed_everything(seed: int = SEED) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def load_duplicate_names() -> set:
    """Tên các ảnh no_tumor trùng với một ảnh khác, theo manifest.csv."""
    path = SPLITS_DIR / "manifest.csv"
    if not path.exists():
        print("[!] Không có data/splits/manifest.csv nên không lọc được ảnh trùng. Chạy lại prepare_data.py để tạo.")
        return set()
    df = pd.read_csv(path)
    return set(df.loc[df["duplicate_of"].notna(), "file"])


def load_seg_split(split: str, augment: bool, use_clahe: bool = True, keep_duplicates: bool = False,
                   strong_aug: bool = False) -> BrainMRISegmentationDataset:
    seg_dir = PROCESSED_DATA_DIR / "segmentation" / split
    labels_path = seg_dir / "labels.json"
    labels_dict = json.loads(labels_path.read_text(encoding="utf-8")) if labels_path.exists() else {}
    return BrainMRISegmentationDataset(
        images_dir=seg_dir / "images",
        masks_dir=seg_dir / "masks",
        labels_dict=labels_dict,
        use_clahe=use_clahe,
        augment=augment,
        strong_augment=strong_aug,
        exclude=None if keep_duplicates else load_duplicate_names(),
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
def evaluate_seg(model, loader, is_multitask: bool, device: torch.device, autocast) -> dict:
    model.eval()
    t_dice, t_iou, t_cnt = 0.0, 0.0, 0
    e_fp, e_clean, e_cnt = 0.0, 0, 0
    y_true, y_pred = [], []

    for images, masks, labels in loader:
        images, masks, labels = images.to(device, non_blocking=True, memory_format=torch.channels_last), masks.to(device, non_blocking=True), labels.to(device, non_blocking=True)
        with autocast():
            out = model(images)
        if is_multitask:
            seg_logits, cls_logits = out
            preds = torch.argmax(cls_logits, dim=1)
            y_pred.extend(preds.cpu().numpy().tolist())
            y_true.extend(labels.cpu().numpy().tolist())
        else:
            seg_logits = out
        seg_logits = seg_logits.float()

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
    parser.add_argument("--config", choices=list(EXPERIMENTS), help="Thí nghiệm A-F của Đầu mục 2 (thay cho --model và --no-clahe)")
    parser.add_argument("--model", type=str, default="light_multitask_unet", choices=MODEL_NAMES)
    parser.add_argument("--no-clahe", action="store_true", help="Tắt CLAHE (thí nghiệm đối chứng)")
    parser.add_argument("--base-filters", type=int, default=32, help="Số kênh khởi đầu cho light_multitask_unet (8/16/24/32/48)")
    parser.add_argument("--strong-aug", action="store_true", help="Tăng cường dữ liệu mạnh hơn (co giãn, tịnh tiến, gamma, nhiễu)")
    parser.add_argument("--epochs", type=int, default=35)
    parser.add_argument("--batch-size", type=int, default=BATCH_SIZE)
    parser.add_argument("--lr", type=float, default=LEARNING_RATE * 5)
    parser.add_argument("--amp", action="store_true", help="Bật FP16 AMP trên GPU (mặc định tắt để tránh tràn số FP16 trên Quadro T1000), BF16 trên CPU")
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--keep-duplicates", action="store_true", help="Giữ cả ảnh no_tumor trùng, như bộ dữ liệu của Đầu mục 1")
    args = parser.parse_args()
    if args.config:
        args.model, args.no_clahe = EXPERIMENTS[args.config]["model"], not EXPERIMENTS[args.config]["clahe"]
        args.strong_aug = EXPERIMENTS[args.config].get("strong_aug", False)
    use_clahe = not args.no_clahe

    seed_everything(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = bool(args.amp and device.type == "cuda")
    amp_dtype = torch.float16 if device.type == "cuda" else torch.bfloat16
    is_multitask = args.model in MULTITASK_MODELS

    def autocast():
        return torch.autocast(device.type, dtype=amp_dtype, enabled=args.amp)


    bs = min(args.batch_size, 8) if (args.model == "standard_unet" and device.type == "cuda") else args.batch_size
    run_name = make_run_name(args.model, args.base_filters, use_clahe, args.strong_aug, args.seed)
    if args.keep_duplicates:
        run_name += "_fulldata"
    print(f"[*] Thiết bị: {device} | AMP: {args.amp} | CLAHE: {use_clahe} | Run: {run_name} | BS: {bs} | Epochs: {args.epochs}")

    train_ds = load_seg_split("train", True, use_clahe, args.keep_duplicates, args.strong_aug)
    val_ds = load_seg_split("val", False, use_clahe, args.keep_duplicates)
    test_ds = load_seg_split("test", False, use_clahe, args.keep_duplicates)
    if len(train_ds) == 0:
        print("[!] Chưa có dữ liệu. Hãy chạy: python scripts/prepare_data.py --download-real")
        return

    pin = device.type == "cuda"
    train_loader = DataLoader(train_ds, batch_size=bs, shuffle=True, num_workers=0, pin_memory=pin)
    val_loader = DataLoader(val_ds, batch_size=bs, shuffle=False, num_workers=0, pin_memory=pin)
    test_loader = DataLoader(test_ds, batch_size=bs, shuffle=False, num_workers=0, pin_memory=pin)

    model = build_seg_model(args.model, args.base_filters, pretrained=True).to(device, memory_format=torch.channels_last)
    if is_multitask:
        c_weights = compute_seg_class_weights(train_ds, device)
        criterion = MultiTaskLoss2D(seg_weight=1.0, cls_weight=0.4, class_weights=c_weights, label_smoothing=0.05)
    else:
        criterion = BCEDiceLoss2D()

    params_m = round(sum(p.numel() for p in model.parameters()) / 1e6, 3)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=WEIGHT_DECAY)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs, eta_min=1e-6)
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    CHECKPOINT_DIR.mkdir(parents=True, exist_ok=True)
    best_ckpt = CHECKPOINT_DIR / f"best_seg_{run_name}.pth"
    last_ckpt = CHECKPOINT_DIR / f"last_seg_{run_name}.pth"
    best_score, start_epoch, seconds_before, history = -1.0, 1, 0.0, []
    settings = {"epochs": args.epochs, "batch_size": bs, "lr": args.lr}
    if last_ckpt.exists():
        state = torch.load(last_ckpt, map_location=device, weights_only=False)
        if state["settings"] != settings:
            sys.exit(f"[!] {last_ckpt.name} được tạo với {state['settings']}. Xóa file này để huấn luyện lại từ đầu.")
        model.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        scheduler.load_state_dict(state["scheduler"])
        scaler.load_state_dict(state["scaler"])
        best_score, start_epoch, seconds_before, history = state["best_score"], state["epoch"] + 1, state["seconds"], state["history"]
        print(f"[*] Huấn luyện tiếp từ epoch {start_epoch}")

    t0 = time.perf_counter()
    for epoch in range(start_epoch, args.epochs + 1):
        seed_everything(args.seed * 1000 + epoch)  # huấn luyện tiếp vẫn cho cùng thứ tự ảnh và phép tăng cường
        model.train()
        train_loss = 0.0
        for images, masks, labels in train_loader:
            images, masks, labels = images.to(device, non_blocking=True, memory_format=torch.channels_last), masks.to(device, non_blocking=True), labels.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)

            with autocast():
                out = model(images)
            if is_multitask:
                loss, _, _ = criterion(out[0].float(), out[1].float(), masks, labels)
            else:
                loss = criterion(out.float(), masks)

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
        vm = evaluate_seg(model, val_loader, is_multitask, device, autocast)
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
            f"NoTumor FP: {vm['empty_fp_pct']:.3f}%{cls_str}{marker}",
            flush=True,
        )
        history.append({"epoch": epoch, "train_loss": train_loss, **{f"val_{k}": v for k, v in vm.items()}})
        TABLES_DIR.mkdir(parents=True, exist_ok=True)
        pd.DataFrame(history).round(4).to_csv(TABLES_DIR / f"history_seg_{run_name}.csv", index=False)
        state = {"model": model.state_dict(), "optimizer": optimizer.state_dict(), "scheduler": scheduler.state_dict(),
                 "scaler": scaler.state_dict(), "best_score": best_score, "epoch": epoch, "history": history,
                 "seconds": seconds_before + time.perf_counter() - t0, "settings": settings}
        tmp = last_ckpt.with_suffix(".tmp")
        torch.save(state, tmp)
        tmp.replace(last_ckpt)

    train_min = round((seconds_before + time.perf_counter() - t0) / 60.0, 2)
    model.load_state_dict(torch.load(best_ckpt, map_location=device, weights_only=True))
    tm = evaluate_seg(model, test_loader, is_multitask, device, autocast)

    print(f"\n[+] KẾT QUẢ TẬP TEST ĐỘC LẬP ({run_name} | {params_m}M params | {train_min} min):")
    print(f"    Tumor-only Dice : {tm['tumor_dice']:.2f}%")
    print(f"    Tumor-only IoU  : {tm['tumor_iou']:.2f}%")
    print(f"    No-Tumor FP Rate: {tm['empty_fp_pct']:.3f}% (Clean Spec: {tm['empty_spec_pct']:.2f}%)")
    if is_multitask:
        print(f"    Cls Accuracy    : {tm['cls_acc']:.2f}% | Macro-F1: {tm['cls_f1']:.2f}%")

    row = {
        "Run_Name": run_name,
        "Model": args.model,
        "Base_Filters": {"standard_unet": 64, "mobilenetv2_unet": None}.get(args.model, args.base_filters),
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
