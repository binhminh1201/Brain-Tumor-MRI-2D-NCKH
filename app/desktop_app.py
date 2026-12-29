"""
Ứng dụng Desktop Offline Chẩn đoán U não MRI 2D (Tkinter + ONNX Runtime):
- Chạy 100% offline trên CPU, KHÔNG cần PyTorch/GPU/Internet khi đóng gói thành .exe.
- Hỗ trợ đa định dạng: .jpg, .jpeg, .png, .mat (Figshare) — đọc tốt đường dẫn tiếng Việt và kéo-thả (nếu có tkinterdnd2).
- Tự động nhận diện 2 loại mô hình ONNX trong `outputs/checkpoints/`:
  1. Multi-Task 2D U-Net (`light_multitask_unet_2d_fp32.onnx` / `_int8.onnx`): Phân loại 4 lớp + Khoanh vùng khối u + Diện tích u.
  2. Classifier 2D (`mobilenet_v2_cls_fp32.onnx` / `_int8.onnx` / bất kỳ file `.onnx` 4 lớp): Phân loại 4 lớp.
"""

from pathlib import Path
import sys
import time
import tkinter as tk
from tkinter import filedialog, messagebox, ttk
from typing import Dict, Optional

import cv2
import numpy as np
import onnxruntime as ort
from PIL import Image, ImageTk

# Hỗ trợ chạy cả trong repo và khi đóng gói PyInstaller (--add-data)
BASE_DIR = Path(getattr(sys, "_MEIPASS", Path(__file__).resolve().parent.parent))
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

from src.config import CLASS_LABELS_VI, CLASS_NAMES, IMAGE_SIZE
from src.mri_io import (
    analyze_tumor_area_np,
    clip_normalize_2d,
    overlay_mask_contour_np,
    preprocess_mri_2d_numpy,
    read_mri_2d_file,
    standardize_mri_and_mask_2d,
)

try:
    from tkinterdnd2 import DND_FILES, TkinterDnD
    BaseTk, HAS_DND = TkinterDnD.Tk, True
except Exception:
    BaseTk, HAS_DND = tk.Tk, False

PANEL_SIZE = 256
BAR_W, BAR_H = 340, 18

DEFAULT_ONNX_CANDIDATES = [
    BASE_DIR / "outputs" / "checkpoints" / "mobilenetv2_unet_2d_fp32.onnx",
    BASE_DIR / "outputs" / "checkpoints" / "light_multitask_unet_2d_fp32.onnx",
    BASE_DIR / "outputs" / "checkpoints" / "light_multitask_unet_2d_int8.onnx",
    BASE_DIR / "outputs" / "checkpoints" / "mobilenet_v2_cls_fp32.onnx",
    BASE_DIR / "outputs" / "checkpoints" / "mobilenet_v2_cls_int8.onnx",
    BASE_DIR / "model" / "mobilenetv2_unet_2d_fp32.onnx",
    BASE_DIR / "model" / "light_multitask_unet_2d_fp32.onnx",
    BASE_DIR / "model" / "mobilenet_v2_cls_fp32.onnx",
]


def softmax_np(logits: np.ndarray) -> np.ndarray:
    shifted = logits - np.max(logits)
    exps = np.exp(shifted)
    return exps / np.sum(exps)


def sigmoid_np(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(x, -30.0, 30.0)))


class OnnxBrainEngine:
    """Bộ suy luận ONNX Runtime 100% offline trên CPU (tự nhận diện Multi-Task U-Net hoặc Classifier)."""

    def __init__(self, model_path: Path):
        self.model_path = Path(model_path)
        sess_opts = ort.SessionOptions()
        sess_opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        self.session = ort.InferenceSession(str(self.model_path), sess_opts, providers=["CPUExecutionProvider"])
        self.input_name = self.session.get_inputs()[0].name
        self.output_names = [o.name for o in self.session.get_outputs()]
        self.is_multitask = len(self.output_names) >= 2

    def analyze(self, file_path: Path, seg_threshold: float = 0.50, crop_brain: bool = True) -> Dict:
        raw_img, gt_mask, meta = read_mri_2d_file(file_path)
        orig_u8 = clip_normalize_2d(raw_img)
        if crop_brain:
            std_img, std_gt_mask = standardize_mri_and_mask_2d(
                raw_img, mask=gt_mask, target_size=IMAGE_SIZE, crop_brain=True
            )
        else:
            std_img = cv2.resize(orig_u8, IMAGE_SIZE, interpolation=cv2.INTER_AREA)
            std_gt_mask = (
                cv2.resize(((gt_mask > 0).astype(np.uint8) * 255), IMAGE_SIZE, interpolation=cv2.INTER_NEAREST)
                if gt_mask is not None
                else None
            )
        chw, processed_rgb = preprocess_mri_2d_numpy(
            std_img,
            target_size=IMAGE_SIZE,
            use_clahe=True,
            apply_crop=False,
            normalize_imagenet=True,
        )
        inp = chw[None, :, :, :].astype(np.float32)

        t0 = time.perf_counter()
        outputs = self.session.run(None, {self.input_name: inp})
        latency_ms = (time.perf_counter() - t0) * 1000.0

        pred_mask_bin = None
        contour_vis = None
        area_info = None

        if self.is_multitask:
            seg_logits = outputs[0][0, 0]
            cls_logits = outputs[1][0]
            probs = softmax_np(cls_logits)
            top_idx = int(np.argmax(probs))
            seg_prob = sigmoid_np(seg_logits)
            pred_mask_bin = (seg_prob >= seg_threshold).astype(np.uint8)
            if CLASS_NAMES[top_idx] == "no_tumor":
                pred_mask_bin = np.zeros_like(pred_mask_bin)
            contour_vis = overlay_mask_contour_np(processed_rgb, pred_mask_bin, gt_mask=std_gt_mask)
            area_info = analyze_tumor_area_np(pred_mask_bin)
        else:
            cls_logits = outputs[0][0]
            probs = softmax_np(cls_logits)
            if std_gt_mask is not None:
                contour_vis = overlay_mask_contour_np(processed_rgb, np.zeros(IMAGE_SIZE, dtype=np.uint8), gt_mask=std_gt_mask)

        return {
            "original": orig_u8,
            "processed": processed_rgb,
            "contour": contour_vis,
            "probs": probs,
            "area": area_info,
            "latency_ms": latency_ms,
            "meta": meta,
        }


class BrainTumorDesktopApp(BaseTk):
    def __init__(self):
        super().__init__()
        self.title("NCKH MRI 2D - Phát hiện, Khoanh vùng & Phân loại U não (ONNX Offline)")
        self.geometry("1220x690")
        self.minsize(1120, 630)
        self._photos = []
        self.engine: Optional[OnnxBrainEngine] = None
        self.last_image_path: Optional[Path] = None

        self._build_ui()
        self._auto_load_model()

        if HAS_DND:
            self.drop_target_register(DND_FILES)
            self.dnd_bind("<<Drop>>", self._on_drop)

    def _build_ui(self):
        top = ttk.Frame(self, padding=10)
        top.pack(fill="x")

        ttk.Button(top, text="Chọn ảnh MRI…", command=self.choose_image).pack(side="left")
        ttk.Button(top, text="Đổi model ONNX…", command=self.choose_model).pack(side="left", padx=(8, 0))

        self.var_crop = tk.BooleanVar(value=True)
        ttk.Checkbutton(top, text="Tự cắt khung hộp sọ", variable=self.var_crop, command=self._rerun_last).pack(side="left", padx=(14, 0))

        self.lbl_model = ttk.Label(top, text="Model: chưa nạp", foreground="#1d4ed8")
        self.lbl_model.pack(side="right")

        sub = ttk.Frame(self, padding=(10, 0, 10, 6))
        sub.pack(fill="x")
        self.lbl_file = ttk.Label(sub, text="Chưa chọn ảnh (.png, .jpg, .mat)" + (" — hỗ trợ kéo thả vào cửa sổ" if HAS_DND else ""), foreground="#555")
        self.lbl_file.pack(side="left")

        body = ttk.Frame(self, padding=(10, 0, 10, 0))
        body.pack(fill="both", expand=True)

        left = ttk.LabelFrame(body, text="Trực quan hóa MRI 2D (256x256)", padding=8)
        left.pack(side="left", fill="y", padx=(0, 10))

        self.cv_orig = self._make_panel(left, "1. Ảnh MRI gốc", 0)
        self.cv_proc = self._make_panel(left, "2. Chuẩn hóa + CLAHE 2D", 1)
        self.cv_seg = self._make_panel(left, "3. Khoanh vùng U-Net (Vàng: AI | Xanh: GT)", 2)

        right = ttk.LabelFrame(body, text="Kết quả Suy luận Offline (ONNX CPU)", padding=12)
        right.pack(side="left", fill="both", expand=True)

        self.lbl_verdict = ttk.Label(right, text="Chưa có kết quả", font=("Segoe UI", 13, "bold"), wraplength=360)
        self.lbl_verdict.pack(anchor="w")

        self.lbl_metrics = ttk.Label(right, text="", foreground="#444", wraplength=360)
        self.lbl_metrics.pack(anchor="w", pady=(4, 12))

        self.bars = tk.Canvas(right, width=BAR_W + 16, height=4 * (BAR_H + 34), highlightthickness=0)
        self.bars.pack(anchor="w")
        self._draw_bars(None)

        self.lbl_extra = ttk.Label(right, text="", foreground="#047857", wraplength=360, font=("Segoe UI", 9, "bold"))
        self.lbl_extra.pack(anchor="w", pady=(12, 0))

        ttk.Label(
            self,
            wraplength=1160,
            foreground="#666",
            padding=(10, 6),
            text="Lưu ý NCKH: Hệ thống chỉ phục vụ nghiên cứu học thuật, không thay thế chẩn đoán lâm sàng của bác sĩ. "
                 "Hỗ trợ ảnh .png, .jpg và hồ sơ .mat chuẩn Figshare.",
        ).pack(fill="x")

        self.status = ttk.Label(self, relief="sunken", anchor="w", padding=(8, 3))
        self.status.pack(fill="x", side="bottom")

    def _make_panel(self, parent, title: str, col: int) -> tk.Canvas:
        fr = ttk.Frame(parent)
        fr.grid(row=0, column=col, padx=5)
        cv = tk.Canvas(fr, width=PANEL_SIZE, height=PANEL_SIZE, bg="#111", highlightthickness=0)
        cv.pack()
        ttk.Label(fr, text=title, wraplength=PANEL_SIZE).pack(pady=(5, 0))
        return cv

    def _show_image(self, canvas: tk.Canvas, arr: Optional[np.ndarray]):
        canvas.delete("all")
        if arr is None:
            canvas.create_text(PANEL_SIZE // 2, PANEL_SIZE // 2, text="Chế độ Classifier\n(không có Mask)", fill="#888", justify="center")
            return
        im = Image.fromarray(arr)
        im.thumbnail((PANEL_SIZE, PANEL_SIZE))
        ph = ImageTk.PhotoImage(im)
        self._photos.append(ph)
        self._photos = self._photos[-9:]
        canvas.create_image(PANEL_SIZE // 2, PANEL_SIZE // 2, image=ph)

    def _draw_bars(self, probs: Optional[np.ndarray]):
        c = self.bars
        c.delete("all")
        order = list(range(len(CLASS_NAMES))) if probs is None else list(np.argsort(-probs))
        for row, i in enumerate(order):
            y = row * (BAR_H + 34)
            p = 0.0 if probs is None else float(probs[i])
            name = CLASS_LABELS_VI[CLASS_NAMES[i]]
            c.create_text(0, y + 8, anchor="w", text=name, font=("Segoe UI", 9))
            c.create_text(BAR_W, y + 8, anchor="e", text=f"{p * 100:.1f}%", font=("Segoe UI", 9, "bold"))
            c.create_rectangle(0, y + 20, BAR_W, y + 20 + BAR_H - 4, fill="#e5e7eb", outline="")
            fill = "#4f46e5" if (row == 0 and probs is not None) else "#9ca3af"
            c.create_rectangle(0, y + 20, max(1, BAR_W * p), y + 20 + BAR_H - 4, fill=fill, outline="")

    def _auto_load_model(self):
        for candidate in DEFAULT_ONNX_CANDIDATES:
            if candidate.exists():
                self._load_model(candidate)
                return
        self.status.config(text="Chưa tìm thấy file .onnx mặc định. Bấm 'Đổi model ONNX…' để chọn file.")

    def _load_model(self, path: Path):
        try:
            self.engine = OnnxBrainEngine(path)
            mode = "Multi-Task U-Net (Phân loại + Khoanh vùng)" if self.engine.is_multitask else "Classifier 4 lớp"
            size_mb = path.stat().st_size / (1024 * 1024)
            self.lbl_model.config(text=f"Model: {path.name} ({size_mb:.2f} MB) | {mode}")
            self.status.config(text=f"Sẵn sàng ({mode}). Chọn ảnh MRI hoặc kéo thả file vào cửa sổ.")
            self._rerun_last()
        except Exception as e:
            messagebox.showerror("Lỗi nạp model ONNX", str(e))

    def choose_model(self):
        path = filedialog.askopenfilename(
            title="Chọn file mô hình ONNX",
            initialdir=str(BASE_DIR / "outputs" / "checkpoints"),
            filetypes=[("ONNX Model", "*.onnx"), ("Tất cả", "*.*")],
        )
        if path:
            self._load_model(Path(path))

    def choose_image(self):
        path = filedialog.askopenfilename(
            title="Chọn ảnh MRI 2D",
            filetypes=[("Ảnh MRI 2D", "*.png *.jpg *.jpeg *.mat"), ("Tất cả", "*.*")],
        )
        if path:
            self.run_inference(Path(path))

    def _on_drop(self, event):
        files = self.tk.splitlist(event.data)
        if files:
            self.run_inference(Path(files[0]))

    def _rerun_last(self):
        if self.last_image_path and self.last_image_path.exists() and self.engine is not None:
            self.run_inference(self.last_image_path)

    def run_inference(self, path: Path):
        if self.engine is None:
            messagebox.showwarning("Chưa có model", "Hãy bấm 'Đổi model ONNX…' để nạp file .onnx trước.")
            return
        self.last_image_path = path
        self.status.config(text=f"Đang suy luận: {path.name} …")
        self.update_idletasks()
        try:
            res = self.engine.analyze(path, crop_brain=self.var_crop.get())
        except Exception as e:
            self.status.config(text="Lỗi xử lý ảnh")
            messagebox.showerror("Không xử lý được ảnh MRI", str(e))
            return

        probs = res["probs"]
        top_idx = int(np.argmax(probs))
        top_key = CLASS_NAMES[top_idx]

        self.lbl_file.config(text=f"Tệp đang xem: {path}")
        self._show_image(self.cv_orig, res["original"])
        self._show_image(self.cv_proc, res["processed"])
        self._show_image(self.cv_seg, res["contour"])
        self._draw_bars(probs)

        self.lbl_verdict.config(text=f"Dự đoán: {CLASS_LABELS_VI[top_key]} ({probs[top_idx] * 100:.1f}%)")
        metric_lines = [f"Thời gian suy luận CPU: {res['latency_ms']:.2f} ms/ảnh"]
        if res["area"] is not None:
            metric_lines.append(
                f"Diện tích vùng u 2D: {res['area']['tumor_pixels']} px ({res['area']['area_ratio_percent']}%)"
            )
        if probs[top_idx] < 0.70:
            metric_lines.append("Cảnh báo: Độ tin cậy thấp (<70%), cần kiểm tra thêm.")
        self.lbl_metrics.config(text="\n".join(metric_lines))

        meta = res["meta"]
        if meta is not None:
            ok_str = "KHỚP dự đoán" if meta["label"] == top_key else "KHÔNG khớp dự đoán"
            gt_name = CLASS_LABELS_VI.get(meta["label"], meta["label"])
            self.lbl_extra.config(text=f"Nhãn bác sĩ (.mat): {gt_name}\nMã bệnh nhân (PID): {meta['pid']} → {ok_str}")
        else:
            self.lbl_extra.config(text="")

        self.status.config(text=f"Hoàn tất ({res['latency_ms']:.1f} ms): {path.name}")


if __name__ == "__main__":
    BrainTumorDesktopApp().mainloop()
