"""
Khảo sát dữ liệu cho Đầu mục 2:
- Kiểm tra rò rỉ: không mã bệnh nhân (PID) nào được nằm ở hai tập, và đếm ảnh no_tumor trùng nằm ở hai tập.
- Đo tỷ lệ diện tích khối u theo từng loại (kiểm chứng con số 2%-5% trên slide).
- Vẽ hình trước và sau CLAHE kèm histogram.
"""

from pathlib import Path
import sys

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT_DIR))

from src.config import CLASS_NAMES, FIGURES_DIR, PROCESSED_DATA_DIR, SPLITS_DIR, TABLES_DIR
from src.dataset import apply_clahe_2d
from src.utils.metrics import analyze_tumor_geometry_2d


def main():
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(SPLITS_DIR / "manifest.csv", dtype={"pid": str})
    fig_df = df[df.source == "figshare"]
    leaked = fig_df.groupby("pid").split.nunique()
    print(f"Số bệnh nhân Figshare: {fig_df.pid.nunique()} | bệnh nhân nằm ở nhiều hơn 1 tập: {(leaked > 1).sum()}")
    print(fig_df.groupby("split").pid.nunique().to_string())
    if (leaked > 1).any() or (fig_df.pid == "unknown").any():
        sys.exit("[!] Có rò rỉ bệnh nhân hoặc thiếu PID, phải chia lại tập trước khi huấn luyện")

    # Ảnh trùng: mỗi nhóm trùng có một ảnh gốc; nhóm có mặt ở Train và ở Val/Test là rò rỉ nếu dùng đủ 500 ảnh
    normal = df[df["class"] == "no_tumor"].copy()
    normal["group"] = normal.duplicate_of.fillna(normal.file)
    in_train = set(normal[normal.split == "train"].group)
    for split in ("val", "test"):
        part = normal[normal.split == split]
        print(f"Ảnh no_tumor ở {split} có ảnh trùng trong Train: {part.group.isin(in_train).sum()}/{len(part)}")
    print(f"Ảnh no_tumor sau khi lọc trùng: {normal.duplicate_of.isna().sum()}/{len(normal)}")

    seg = PROCESSED_DATA_DIR / "segmentation"
    df["area_percent"] = [
        analyze_tumor_geometry_2d(cv2.imread(str(seg / r.split / "masks" / r.file), cv2.IMREAD_GRAYSCALE))["area_ratio_percent"]
        for r in df.itertuples()
    ]
    tumor = df[df["class"] != "no_tumor"]
    print("Ảnh có u nhưng mask rỗng:", int((tumor.area_percent == 0).sum()),
          "| ảnh không u nhưng mask khác rỗng:", int((df[df["class"] == "no_tumor"].area_percent > 0).sum()))
    stats = tumor.groupby("class").area_percent.describe(percentiles=[0.25, 0.5, 0.75]).round(2)
    stats.loc["tất cả"] = tumor.area_percent.describe(percentiles=[0.25, 0.5, 0.75]).round(2)
    TABLES_DIR.mkdir(parents=True, exist_ok=True)
    stats.to_csv(TABLES_DIR / "tumor_area.csv", encoding="utf-8-sig")
    print(stats.to_string())
    print(f"Tỷ lệ ảnh có u nằm trong khoảng 2-5% diện tích: {tumor.area_percent.between(2, 5).mean():.1%}")

    plt.figure(figsize=(7, 4))
    for c in CLASS_NAMES[1:]:
        plt.hist(tumor[tumor["class"] == c].area_percent, bins=np.arange(0, 14, 0.5), histtype="step", linewidth=2, label=c)
    plt.xlabel("Diện tích u (% ảnh)")
    plt.ylabel("Số ảnh")
    plt.legend()
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "tumor_area_hist.png", dpi=150)
    plt.close()

    fig, axes = plt.subplots(4, 4, figsize=(12, 12))
    train = df[df.split == "train"]
    for row, c in zip(axes, CLASS_NAMES):
        sub = train[train["class"] == c]
        name = sub.iloc[len(sub) // 2].file
        img = cv2.imread(str(seg / "train" / "images" / name), cv2.IMREAD_GRAYSCALE)
        enh = apply_clahe_2d(img)[:, :, 0]
        for ax, im, title in ((row[0], img, f"{c}: gốc"), (row[1], enh, f"{c}: sau CLAHE")):
            ax.imshow(im, cmap="gray", vmin=0, vmax=255)
            ax.set_title(title)
            ax.axis("off")
        for ax, im, title in ((row[2], img, "Histogram gốc"), (row[3], enh, "Histogram sau CLAHE")):
            ax.hist(im[im > 5], bins=64, range=(0, 255), color="#4a6fa5")
            ax.set_title(title)
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "clahe_before_after.png", dpi=130)


if __name__ == "__main__":
    main()
