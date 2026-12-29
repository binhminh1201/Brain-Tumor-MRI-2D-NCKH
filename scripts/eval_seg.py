"""
Đánh giá các cấu hình khoanh vùng A-F (xem scripts/train_seg.py) trên tập TEST và xuất kết quả cho báo cáo.
Số liệu chính tính trên Test đã bỏ ảnh no_tumor trùng; các cột "(cả ảnh trùng)" tính trên đủ 505 ảnh để đối chiếu với Đầu mục 1.
- outputs/tables/table2_segmentation.csv   Bảng 2 (Dice, IoU, Precision, Recall, HD95, báo động giả, Grad-CAM)
- outputs/tables/table2_by_group.csv       Dice theo loại u và theo kích thước u
- outputs/tables/table2_comparisons.csv    Chênh lệch từng cặp cấu hình, khoảng tin cậy 95% theo bệnh nhân
- outputs/figures/contours_<cấu hình>.png  Ảnh viền u: 3 ca tốt, 3 ca trung bình, 3 ca hỏng
- outputs/figures/learning_curves.png      Đường cong học
"""

import argparse
from pathlib import Path
import sys

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

ROOT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT_DIR))

from scripts.train_seg import EXPERIMENTS, build_seg_model, load_duplicate_names, load_seg_split, make_run_name
from src.config import CHECKPOINT_DIR, CLASS_NAMES, FIGURES_DIR, SEED, SPLITS_DIR, TABLES_DIR
from src.utils.gradcam import gradcam_energy_in_mask, overlay_mask_and_contour_2d
from src.utils.metrics import hd95_2d, segmentation_metrics_per_image

METRICS = ["dice", "iou", "precision", "recall"]


def experiment_run_name(config: str, seed: int) -> str:
    exp = EXPERIMENTS[config]
    return make_run_name(exp["model"], clahe=exp["clahe"], strong_aug=exp.get("strong_aug", False), seed=seed)


def evaluate(config: str, seed: int, split: str, device):
    exp = EXPERIMENTS[config]
    model = build_seg_model(exp["model"]).to(device)
    ckpt = CHECKPOINT_DIR / f"best_seg_{experiment_run_name(config, seed)}.pth"
    model.load_state_dict(torch.load(ckpt, map_location=device, weights_only=True))
    model.eval()
    ds = load_seg_split(split, False, exp["clahe"], keep_duplicates=True)
    duplicates = load_duplicate_names()
    rows, masks_out = [], {}
    for i, (images, masks, labels) in enumerate(DataLoader(ds, 8)):
        with torch.no_grad():
            out = model(images.to(device))
        seg, cls = out if isinstance(out, tuple) else (out, None)
        m = segmentation_metrics_per_image(seg, masks.to(device))
        preds = (torch.sigmoid(seg)[:, 0] > 0.5).cpu().numpy()
        for j in range(len(images)):
            name = ds.image_paths[i * 8 + j].name
            row = {"file": name, "duplicate": name in duplicates, "label": int(labels[j]), **{k: v[j].item() for k, v in m.items()}}
            row["hd95"] = hd95_2d(preds[j], masks[j, 0].numpy() > 0.5)
            row["cls_pred"] = int(cls[j].argmax()) if cls is not None else -1
            row["cam_energy"] = float("nan")
            if cls is not None and row["has_tumor"]:
                row["cam_energy"] = gradcam_energy_in_mask(model, images[j:j + 1].to(device), model.bot, masks[j, 0].numpy(), row["label"])
            rows.append(row)
            masks_out[name] = preds[j]
    return pd.DataFrame(rows), masks_out, ds, sum(p.numel() for p in model.parameters())


def cluster_bootstrap(values: np.ndarray, groups: np.ndarray, n: int = 5000) -> tuple:
    """Khoảng tin cậy 95% của trung bình, lấy mẫu lại theo BỆNH NHÂN vì các lát cắt cùng người không độc lập."""
    rng = np.random.default_rng(0)
    ids, inv = np.unique(groups, return_inverse=True)
    sums, counts = np.bincount(inv, values), np.bincount(inv)
    pick = rng.integers(0, len(ids), (n, len(ids)))
    means = sums[pick].sum(1) / counts[pick].sum(1)
    return tuple(np.percentile(means, [2.5, 97.5]))


def draw_contours(config, df, preds, ds):
    d = df[df.has_tumor].sort_values("dice", ascending=False).reset_index(drop=True)
    mid = len(d) // 2
    picks = [("Tốt", i) for i in (0, 1, 2)] + [("Trung bình", i) for i in (mid - 1, mid, mid + 1)] + [("Hỏng", i) for i in (-3, -2, -1)]
    fig, axes = plt.subplots(3, 6, figsize=(18, 9.6))
    for k, (kind, i) in enumerate(picks):
        r = d.iloc[i]
        img = cv2.cvtColor(cv2.imread(str(ds.images_dir / r.file), cv2.IMREAD_GRAYSCALE), cv2.COLOR_GRAY2RGB)
        gt = cv2.imread(str(ds.masks_dir / r.file), cv2.IMREAD_GRAYSCALE)
        a, b = axes[k // 3][(k % 3) * 2], axes[k // 3][(k % 3) * 2 + 1]
        a.imshow(img)
        a.set_title(f"{kind}: {CLASS_NAMES[r.label]}", fontsize=11)
        b.imshow(overlay_mask_and_contour_2d(img, preds[r.file].astype(np.uint8), gt))
        b.set_title(f"Dice {r.dice:.2f}", fontsize=11)
        a.axis("off")
        b.axis("off")
    fig.suptitle(f"Cấu hình {config}. Viền vàng: mô hình, viền xanh: bác sĩ", fontsize=14)
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / f"contours_{config}.png", dpi=110)
    plt.close()


def main():
    parser = argparse.ArgumentParser(description="Đánh giá các cấu hình U-Net 2D")
    parser.add_argument("--configs", nargs="+", default=list(EXPERIMENTS))
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--split", default="test", choices=["val", "test"])
    args = parser.parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    pid = pd.read_csv(SPLITS_DIR / "manifest.csv", dtype={"pid": str}).set_index("file").pid

    table, groups, per = [], [], {}
    for c in args.configs:
        df, preds, ds, n_params = evaluate(c, args.seed, args.split, device)
        df["pid"] = df.file.map(pid)
        df.to_csv(TABLES_DIR / f"per_image_{args.split}_{c}.csv", index=False)
        full, df = df, df[~df.duplicate]
        per[c] = df
        t, neg, neg_full = df[df.has_tumor], df[~df.has_tumor], full[~full.has_tumor]
        multitask = (df.cls_pred >= 0).any()
        gated = t.dice.where(t.cls_pred != 0, 0.0)  # app xóa mask khi nhánh phân loại báo "không u"
        lo, hi = cluster_bootstrap(t.dice.to_numpy(), t.pid.to_numpy())
        table.append({
            "Cấu hình": c, "Tham số (triệu)": round(n_params / 1e6, 2),
            **{k: round(t[k].mean(), 4) for k in METRICS},
            "Dice KTC95 thấp": round(lo, 4), "Dice KTC95 cao": round(hi, 4),
            "Dice trung vị": round(t.dice.median(), 4), "HD95 trung vị (px)": round(t.hd95.median(), 2),
            "Bỏ sót u (Dice=0)": int((t.dice == 0).sum()), "Số ảnh có u": len(t),
            "Pixel báo nhầm trên ảnh không u (%)": round(neg.pred_pixels.mean() / 65536 * 100, 3),
            "Báo động giả": f"{int((neg.pred_pixels > 0).sum())}/{len(neg)}",
            "Báo động giả (cả ảnh trùng)": f"{int((neg_full.pred_pixels > 0).sum())}/{len(neg_full)}",
            "Accuracy phân loại": round((df.cls_pred == df.label).mean(), 4) if multitask else "",
            "Accuracy phân loại (cả ảnh trùng)": round((full.cls_pred == full.label).mean(), 4) if multitask else "",
            "Dice khi ghép phân loại": round(gated.mean(), 4) if multitask else "",
            "Báo động giả khi ghép phân loại": f"{int(((neg.pred_pixels > 0) & (neg.cls_pred != 0)).sum())}/{len(neg)}" if multitask else "",
            "Grad-CAM trong vùng u (%)": round(t.cam_energy.mean() * 100, 1) if multitask else "",
        })
        size = pd.qcut(t.true_pixels, 3, labels=["u nhỏ", "u vừa", "u lớn"])
        for key, g in [*((CLASS_NAMES[k], g) for k, g in t.groupby("label")), *t.groupby(size, observed=True)]:
            groups.append({"Cấu hình": c, "Nhóm": key, "Số ảnh": len(g), "Dice": round(g.dice.mean(), 4), "IoU": round(g.iou.mean(), 4)})
        draw_contours(c, df, preds, ds)

    comps = []
    for x, y, what in (("B", "A", "CLAHE"), ("C", "B", "Đa nhiệm"), ("D", "B", "U-Net chuẩn thay bản nhẹ"),
                       ("E", "C", "Encoder MobileNetV2 huấn luyện sẵn"),
                       ("F", "E", "Tăng cường mạnh và huấn luyện dài hơn")):
        if x in per and y in per:
            a, b = per[x].set_index("file"), per[y].set_index("file")
            b = b.loc[a.index]
            keep = a.has_tumor
            diff = (a.dice - b.dice)[keep]
            lo, hi = cluster_bootstrap(diff.to_numpy(), a.pid[keep].to_numpy())
            comps.append({"So sánh": f"{x} - {y}", "Yếu tố": what, "Chênh lệch Dice": round(diff.mean(), 4),
                          "KTC95 thấp": round(lo, 4), "KTC95 cao": round(hi, 4)})

    suffix = "" if args.split == "test" else "_val"
    for name, rows in (("segmentation", table), ("by_group", groups), ("comparisons", comps)):
        out = pd.DataFrame(rows)
        out.to_csv(TABLES_DIR / f"table2_{name}{suffix}.csv", index=False, encoding="utf-8-sig")
        print("\n" + out.to_string(index=False))

    plt.figure(figsize=(7, 4))
    for c in args.configs:
        h = pd.read_csv(TABLES_DIR / f"history_seg_{experiment_run_name(c, args.seed)}.csv")
        plt.plot(h.epoch, h.val_tumor_dice, marker="o", label=c)
    plt.xlabel("Epoch")
    plt.ylabel("Dice trên ảnh có u, tập Val (%)")
    plt.legend(title="Cấu hình")
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "learning_curves.png", dpi=150)


if __name__ == "__main__":
    main()
