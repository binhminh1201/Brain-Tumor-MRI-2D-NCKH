"""
Hệ thống Thiết bị Biên 2 Chế Độ (Dual-Mode Edge AI Server) — Chạy 100% Offline trên ARM64/CPU:
- KHÔNG phụ thuộc PyTorch (chỉ dùng numpy, opencv-python-headless, onnxruntime, pillow, h5py tùy chọn).
- Hỗ trợ chuyển đổi trực tiếp giữa 2 chế độ vận hành thật:
  1. Chế độ 1 (smartphone): Ứng dụng cầm tay trực tiếp trên màn hình điện thoại (100% offline, full luồng CPU).
  2. Chế độ 2 (sbc): Giả lập Vi máy tính nhúng Linux (Raspberry Pi / Orange Pi) chạy Headless LAN Server
     kèm Telemetry thời gian thực (IP LAN, khóa luồng CPU 1/2/4 threads, RAM RSS, nhiệt độ SoC, Inference Log).

Chạy:
    python edge/edge_app.py --port 8000
"""

import argparse
import base64
from collections import deque
from datetime import datetime
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import os
from pathlib import Path
import platform
import socket
import sys
import tempfile
import threading
import time
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np
import onnxruntime as ort

# Tìm thư mục gốc (hỗ trợ cả chạy trong repo `d:\ComputerVision` lẫn chạy độc lập trên Android `/sdcard/BrainTumorEdge`)
THIS_DIR = Path(__file__).resolve().parent
ROOT_DIR = THIS_DIR.parent if (THIS_DIR.parent / "src" / "mri_io.py").exists() else THIS_DIR
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.config import CLASS_LABELS_VI, CLASS_NAMES, IMAGE_SIZE
from src.mri_io import (
    analyze_tumor_area_np,
    clip_normalize_2d,
    overlay_mask_contour_np,
    preprocess_mri_2d_numpy,
    read_mri_2d_file,
    standardize_mri_and_mask_2d,
)


def softmax_np(logits: np.ndarray) -> np.ndarray:
    shifted = logits - np.max(logits)
    exps = np.exp(shifted)
    return exps / np.sum(exps)


def sigmoid_np(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(x, -30.0, 30.0)))


def img_to_png_b64(arr: np.ndarray) -> str:
    if arr.ndim == 3:
        bgr = cv2.cvtColor(arr, cv2.COLOR_RGB2BGR)
    else:
        bgr = arr
    ok, buf = cv2.imencode(".png", bgr)
    if not ok:
        return ""
    return "data:image/png;base64," + base64.b64encode(buf.tobytes()).decode("ascii")


def get_lan_ip() -> str:
    try:
        s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        s.settimeout(0.2)
        s.connect(("10.255.255.255", 1))
        ip = s.getsockname()[0]
        s.close()
        return ip
    except Exception:
        return "127.0.0.1"


def read_system_telemetry() -> Dict[str, Optional[float]]:
    """Đọc RAM tiến trình (RSS), RAM hệ thống và nhiệt độ SoC trực tiếp từ Linux/Android kernel."""
    ram_rss_mb: Optional[float] = None
    mem_total_mb: Optional[float] = None
    mem_avail_mb: Optional[float] = None
    soc_temp_c: Optional[float] = None

    # 1. Process RSS
    try:
        if Path("/proc/self/status").exists():
            for line in Path("/proc/self/status").read_text(errors="ignore").splitlines():
                if line.startswith("VmRSS:"):
                    ram_rss_mb = round(int(line.split()[1]) / 1024.0, 1)
                    break
        else:
            import ctypes
            from ctypes import wintypes

            class PROCESS_MEMORY_COUNTERS(ctypes.Structure):
                _fields_ = [
                    ("cb", wintypes.DWORD),
                    ("PageFaultCount", wintypes.DWORD),
                    ("PeakWorkingSetSize", ctypes.c_size_t),
                    ("WorkingSetSize", ctypes.c_size_t),
                    ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
                    ("QuotaPagedPoolUsage", ctypes.c_size_t),
                    ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
                    ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                    ("PagefileUsage", ctypes.c_size_t),
                    ("PeakPagefileUsage", ctypes.c_size_t),
                ]

            pmc = PROCESS_MEMORY_COUNTERS()
            pmc.cb = ctypes.sizeof(pmc)
            k32 = ctypes.windll.kernel32
            psapi = ctypes.windll.psapi
            k32.GetCurrentProcess.restype = wintypes.HANDLE
            psapi.GetProcessMemoryInfo.argtypes = [wintypes.HANDLE, ctypes.POINTER(PROCESS_MEMORY_COUNTERS), wintypes.DWORD]
            psapi.GetProcessMemoryInfo.restype = wintypes.BOOL
            handle = k32.GetCurrentProcess()
            if psapi.GetProcessMemoryInfo(handle, ctypes.byref(pmc), pmc.cb):
                ram_rss_mb = round(pmc.WorkingSetSize / (1024.0 * 1024.0), 1)
    except Exception:
        pass

    # 2. System MemInfo (Linux/Android)
    try:
        if Path("/proc/meminfo").exists():
            for line in Path("/proc/meminfo").read_text(errors="ignore").splitlines():
                if line.startswith("MemTotal:"):
                    mem_total_mb = round(int(line.split()[1]) / 1024.0, 0)
                elif line.startswith("MemAvailable:"):
                    mem_avail_mb = round(int(line.split()[1]) / 1024.0, 0)
    except Exception:
        pass

    # 3. SoC Temperature (Android / Raspberry Pi / Orange Pi)
    for tz in [
        Path("/sys/class/thermal/thermal_zone0/temp"),
        Path("/sys/class/thermal/thermal_zone1/temp"),
        Path("/sys/devices/virtual/thermal/thermal_zone0/temp"),
    ]:
        try:
            if tz.exists():
                raw = float(tz.read_text().strip())
                soc_temp_c = round(raw / 1000.0 if raw > 200 else raw, 1)
                break
        except Exception:
            continue

    return {
        "ram_rss_mb": ram_rss_mb,
        "mem_total_mb": mem_total_mb,
        "mem_avail_mb": mem_avail_mb,
        "soc_temp_c": soc_temp_c,
    }


class DualModeEdgeRuntime:
    """Quản lý session ONNX Runtime với khả năng đổi model, khóa luồng CPU và ghi nhật ký thời gian thực."""

    def __init__(self, models_dir: Path, samples_dir: Path):
        self.models_dir = models_dir
        self.samples_dir = samples_dir
        self.lock = threading.Lock()
        self.mode = "smartphone"  # 'smartphone' | 'sbc'
        self.threads = 0  # 0 = Auto (full CPU), 1/2/4 = khóa luồng mô phỏng SBC yếu
        self.model_path: Optional[Path] = None
        self.session: Optional[ort.InferenceSession] = None
        self.input_name: str = "input"
        self.is_multitask: bool = False
        self.total_requests: int = 0
        self.total_latency_ms: float = 0.0
        self.recent_logs: deque = deque(maxlen=25)

        models = self.list_models()
        preferred = [
            "mobilenetv2_unet_2d_fp32.onnx",
            "light_multitask_unet_2d_fp32.onnx",
            "light_multitask_unet_2d_int8.onnx",
            "mobilenet_v2_cls_fp32.onnx",
        ]
        chosen = None
        for p_name in preferred:
            for m in models:
                if m["name"] == p_name:
                    chosen = m["name"]
                    break
            if chosen:
                break
        if chosen is None and models:
            chosen = models[0]["name"]
        if chosen:
            self.configure(mode="smartphone", model_name=chosen, threads=0)

    def list_models(self) -> List[Dict]:
        items = []
        if self.models_dir.exists():
            for p in sorted(self.models_dir.glob("*.onnx")):
                items.append({
                    "name": p.name,
                    "size_mb": round(p.stat().st_size / (1024.0 * 1024.0), 2),
                })
        return items

    def list_samples(self) -> List[str]:
        if not self.samples_dir.exists():
            return []
        exts = {".png", ".jpg", ".jpeg", ".mat"}
        return [p.name for p in sorted(self.samples_dir.iterdir()) if p.is_file() and p.suffix.lower() in exts]

    def configure(self, mode: Optional[str] = None, model_name: Optional[str] = None, threads: Optional[int] = None) -> Dict:
        with self.lock:
            if mode in ("smartphone", "sbc"):
                self.mode = mode
                if threads is None:
                    # Khi chuyển sang Smartphone mặc định dùng Auto (full), khi sang SBC mặc định giữ hoặc khóa 2 luồng nếu đang Auto
                    if mode == "smartphone":
                        threads = 0
                    elif mode == "sbc" and self.threads == 0:
                        threads = 2

            target_model = self.model_path
            if model_name:
                cand = self.models_dir / Path(model_name).name
                if not cand.exists():
                    raise FileNotFoundError(f"Không tìm thấy model ONNX: {cand.name}")
                target_model = cand

            target_threads = self.threads if threads is None else max(0, int(threads))
            need_reload = (
                self.session is None
                or target_model != self.model_path
                or target_threads != self.threads
            )

            if need_reload and target_model is not None:
                opts = ort.SessionOptions()
                opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
                if target_threads > 0:
                    opts.intra_op_num_threads = target_threads
                    opts.inter_op_num_threads = 1
                self.session = ort.InferenceSession(str(target_model), opts, providers=["CPUExecutionProvider"])
                self.input_name = self.session.get_inputs()[0].name
                self.is_multitask = len(self.session.get_outputs()) >= 2
                self.model_path = target_model
                self.threads = target_threads

            return self.get_status_unlocked()

    def get_status(self) -> Dict:
        with self.lock:
            return self.get_status_unlocked()

    def get_status_unlocked(self) -> Dict:
        tel = read_system_telemetry()
        avg_lat = round(self.total_latency_ms / self.total_requests, 2) if self.total_requests > 0 else 0.0
        return {
            "host_ip": get_lan_ip(),
            "hostname": socket.gethostname(),
            "arch": platform.machine(),
            "os": f"{platform.system()} {platform.release()}",
            "cpu_count": os.cpu_count() or 1,
            "mode": self.mode,
            "threads": self.threads,
            "threads_label": f"Auto ({os.cpu_count() or 1} luồng)" if self.threads == 0 else f"Khóa {self.threads} luồng (SBC Profile)",
            "model": self.model_path.name if self.model_path else None,
            "model_size_mb": round(self.model_path.stat().st_size / (1024.0 * 1024.0), 2) if self.model_path else 0.0,
            "is_multitask": self.is_multitask,
            "total_requests": self.total_requests,
            "avg_latency_ms": avg_lat,
            "available_models": self.list_models(),
            "sample_files": self.list_samples(),
            "recent_logs": list(self.recent_logs),
            **tel,
        }

    def predict_file(
        self,
        file_path: Path,
        display_name: str,
        client_ip: str,
        crop_brain: bool = True,
        seg_threshold: float = 0.50,
    ) -> Dict:
        with self.lock:
            if self.session is None:
                raise RuntimeError("Chưa nạp mô hình ONNX nào.")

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
            latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)

            area_info = None
            contour_vis = None

            if self.is_multitask:
                seg_logits = outputs[0][0, 0]
                cls_logits = outputs[1][0]
                probs = softmax_np(cls_logits)
                top_idx = int(np.argmax(probs))
                pred_bin = (sigmoid_np(seg_logits) >= seg_threshold).astype(np.uint8)
                if CLASS_NAMES[top_idx] == "no_tumor":
                    pred_bin = np.zeros_like(pred_bin)
                contour_vis = overlay_mask_contour_np(processed_rgb, pred_bin, gt_mask=std_gt_mask)
                area_info = analyze_tumor_area_np(pred_bin)
            else:
                cls_logits = outputs[0][0]
                probs = softmax_np(cls_logits)
                top_idx = int(np.argmax(probs))
                if std_gt_mask is not None:
                    contour_vis = overlay_mask_contour_np(
                        processed_rgb, np.zeros(IMAGE_SIZE, dtype=np.uint8), gt_mask=std_gt_mask
                    )

            top_key = CLASS_NAMES[top_idx]
            tel = read_system_telemetry()

            self.total_requests += 1
            self.total_latency_ms += latency_ms

            log_entry = {
                "time": datetime.now().strftime("%H:%M:%S"),
                "client": client_ip,
                "file": display_name,
                "mode": self.mode,
                "model": self.model_path.name if self.model_path else "-",
                "threads": self.threads if self.threads > 0 else (os.cpu_count() or 1),
                "pred": CLASS_LABELS_VI[top_key],
                "conf": round(float(probs[top_idx] * 100.0), 1),
                "latency_ms": latency_ms,
                "temp_c": tel["soc_temp_c"],
            }
            self.recent_logs.appendleft(log_entry)

            probs_list = [
                {
                    "key": CLASS_NAMES[i],
                    "label_vi": CLASS_LABELS_VI[CLASS_NAMES[i]],
                    "prob_pct": round(float(probs[i] * 100.0), 2),
                }
                for i in range(len(CLASS_NAMES))
            ]
            probs_list.sort(key=lambda x: -x["prob_pct"])

            return {
                "pred_key": top_key,
                "pred_label_vi": CLASS_LABELS_VI[top_key],
                "confidence_pct": round(float(probs[top_idx] * 100.0), 2),
                "probs": probs_list,
                "latency_ms": latency_ms,
                "fps": round(1000.0 / latency_ms, 1) if latency_ms > 0 else 0.0,
                "area": area_info,
                "meta": meta,
                "mode": self.mode,
                "model": self.model_path.name if self.model_path else None,
                "threads_used": self.threads if self.threads > 0 else (os.cpu_count() or 1),
                "is_multitask": self.is_multitask,
                "orig_b64": img_to_png_b64(cv2.resize(orig_u8, IMAGE_SIZE)),
                "proc_b64": img_to_png_b64(processed_rgb),
                "contour_b64": img_to_png_b64(contour_vis) if contour_vis is not None else None,
                **tel,
            }


HTML_PAGE = r"""<!DOCTYPE html>
<html lang="vi">
<head>
<meta charset="UTF-8" />
<meta name="viewport" content="width=device-width, initial-scale=1.0" />
<title>NCKH MRI 2D — Dual-Mode Edge AI</title>
<style>
  :root {
    --bg: #0f172a; --card: #1e293b; --border: #334155;
    --fg: #f8fafc; --muted: #94a3b8; --accent: #38bdf8;
    --ok: #22c55e; --warn: #f59e0b; --danger: #ef4444;
  }
  * { box-sizing: border-box; }
  body {
    margin: 0; font-family: system-ui, -apple-system, Segoe UI, Roboto, sans-serif;
    background: var(--bg); color: var(--fg); line-height: 1.45;
  }
  .wrap { max-width: 1120px; margin: 0 auto; padding: 14px; }
  .header {
    display: flex; flex-wrap: wrap; justify-content: space-between; align-items: center;
    gap: 10px; padding-bottom: 12px; border-bottom: 1px solid var(--border);
  }
  h1 { margin: 0; font-size: 18px; }
  .sub { font-size: 12px; color: var(--muted); }
  .mode-switch { display: flex; gap: 6px; background: var(--card); padding: 4px; border-radius: 10px; border: 1px solid var(--border); }
  .mode-btn {
    border: 0; padding: 8px 12px; border-radius: 7px; font-size: 13px; font-weight: 600;
    cursor: pointer; background: transparent; color: var(--muted);
  }
  .mode-btn.active { background: var(--accent); color: #0b1120; }
  .grid { display: grid; grid-template-columns: repeat(auto-fit, minmax(150px, 1fr)); gap: 8px; margin-top: 12px; }
  .stat { background: var(--card); border: 1px solid var(--border); border-radius: 10px; padding: 10px 12px; }
  .stat .k { font-size: 11px; color: var(--muted); text-transform: uppercase; letter-spacing: .04em; }
  .stat .v { font-size: 16px; font-weight: 700; margin-top: 2px; color: var(--fg); }
  .panel { background: var(--card); border: 1px solid var(--border); border-radius: 12px; padding: 14px; margin-top: 12px; }
  .panel h2 { margin: 0 0 10px 0; font-size: 15px; display: flex; justify-content: space-between; align-items: center; }
  .row { display: flex; flex-wrap: wrap; gap: 10px; align-items: center; }
  select, button, input[type="file"] {
    background: #0b1220; color: var(--fg); border: 1px solid var(--border);
    border-radius: 8px; padding: 8px 10px; font-size: 13px;
  }
  button.primary { background: var(--accent); color: #0b1120; border: 0; font-weight: 700; cursor: pointer; }
  button.secondary { background: #334155; color: var(--fg); border: 0; font-weight: 600; cursor: pointer; }
  button:disabled { opacity: .5; cursor: not-allowed; }
  .imgs { display: grid; grid-template-columns: repeat(auto-fit, minmax(210px, 1fr)); gap: 10px; margin-top: 12px; }
  .img-box { background: #0b1220; border: 1px solid var(--border); border-radius: 10px; padding: 8px; text-align: center; }
  .img-box img { width: 100%; max-width: 256px; aspect-ratio: 1/1; object-fit: contain; background: #000; border-radius: 6px; }
  .img-box .cap { font-size: 12px; color: var(--muted); margin-top: 6px; }
  .bar-row { margin: 8px 0; }
  .bar-lbl { display: flex; justify-content: space-between; font-size: 13px; margin-bottom: 3px; }
  .bar-bg { height: 10px; background: #0b1220; border-radius: 99px; overflow: hidden; }
  .bar-fg { height: 100%; background: var(--accent); border-radius: 99px; }
  .badge { display: inline-block; padding: 2px 8px; border-radius: 99px; font-size: 11px; font-weight: 700; }
  .badge.ok { background: rgba(34,197,94,.2); color: var(--ok); }
  .badge.warn { background: rgba(245,158,11,.2); color: var(--warn); }
  table { width: 100%; border-collapse: collapse; font-size: 12px; margin-top: 8px; }
  th, td { text-align: left; padding: 7px 6px; border-bottom: 1px solid var(--border); }
  th { color: var(--muted); font-weight: 600; }
  .notes { display: grid; grid-template-columns: repeat(auto-fit, minmax(280px, 1fr)); gap: 10px; font-size: 13px; }
  .note-card { background: #0b1220; border: 1px solid var(--border); border-radius: 10px; padding: 10px 12px; }
  .note-card b { color: var(--accent); }
  .hidden { display: none !important; }
  code { background: #0b1220; padding: 2px 6px; border-radius: 5px; color: var(--accent); }
</style>
</head>
<body>
<div class="wrap">
  <div class="header">
    <div>
      <h1>🧠 NCKH U Não MRI 2D — Dual-Mode Edge AI</h1>
      <div class="sub" id="hw-line">Đang đọc thông số phần cứng thiết bị biên...</div>
    </div>
    <div class="mode-switch">
      <button id="btn-smartphone" class="mode-btn active" onclick="switchMode('smartphone')">📱 Chế độ 1: Smartphone On-Device</button>
      <button id="btn-sbc" class="mode-btn" onclick="switchMode('sbc')">🖥️ Chế độ 2: Vi máy tính SBC (LAN)</button>
    </div>
  </div>

  <!-- Live Telemetry Strip -->
  <div class="grid">
    <div class="stat"><div class="k">Chế độ hiện tại</div><div class="v" id="st-mode">-</div></div>
    <div class="stat"><div class="k">Địa chỉ LAN API</div><div class="v" id="st-ip">-</div></div>
    <div class="stat"><div class="k">Model ONNX</div><div class="v" id="st-model">-</div></div>
    <div class="stat"><div class="k">Luồng CPU (Profile)</div><div class="v" id="st-threads">-</div></div>
    <div class="stat"><div class="k">RAM tiến trình / Trống</div><div class="v" id="st-ram">-</div></div>
    <div class="stat"><div class="k">Nhiệt độ SoC</div><div class="v" id="st-temp">-</div></div>
  </div>

  <!-- Hardware & Model Controls -->
  <div class="panel">
    <h2>⚙️ Cấu hình Thiết bị Biên & Tài nguyên CPU <span class="badge ok" id="st-badge">Offline Ready</span></h2>
    <div class="row">
      <label class="sub">Model ONNX:
        <select id="sel-model" onchange="applyConfig()"></select>
      </label>
      <label class="sub">Profile CPU:
        <select id="sel-threads" onchange="applyConfig()">
          <option value="0">Auto — Full CPU (Smartphone)</option>
          <option value="4">Khóa 4 luồng (≈ Raspberry Pi 4)</option>
          <option value="2">Khóa 2 luồng (≈ Orange Pi Zero 3)</option>
          <option value="1">Khóa 1 luồng (Thiết bị cực yếu)</option>
        </select>
      </label>
      <label class="sub">
        <input type="checkbox" id="chk-crop" checked /> Tự cắt hộp sọ (Otsu + Pad Square)
      </label>
    </div>
  </div>

  <!-- SBC Telemetry Banner (Mode 2) -->
  <div id="sbc-banner" class="panel hidden">
    <h2>🖥️ Bảng điều khiển Hộp Thiết bị Biên (SBC Headless LAN Server)</h2>
    <div class="sub" style="margin-bottom:8px;">
      Đặt điện thoại trên bàn làm <b>Hộp biên Linux ARM64</b>. Từ <b>Laptop bác sĩ / máy Hội đồng</b> (nối chung Wi-Fi/Hotspot nội bộ, không cần Internet), mở địa chỉ <code id="sbc-url">http://...</code> để gửi ảnh MRI sang thiết bị biên xử lý. Bảng dưới tự cập nhật mỗi 2 giây:
    </div>
    <div style="overflow-x:auto;">
      <table>
        <thead><tr><th>Giờ</th><th>Client IP</th><th>Ảnh MRI</th><th>Model</th><th>Threads</th><th>Dự đoán</th><th>Latency</th><th>Temp</th></tr></thead>
        <tbody id="log-body"><tr><td colspan="8" style="color:var(--muted)">Chưa có yêu cầu suy luận nào.</td></tr></tbody>
      </table>
    </div>
  </div>

  <!-- Diagnostic Panel -->
  <div class="panel">
    <h2 id="diag-title">🩺 Chẩn đoán MRI 2D Trực tiếp (Offline 100%)</h2>
    <div class="row">
      <input type="file" id="file-input" accept=".png,.jpg,.jpeg,.mat" />
      <button class="primary" id="btn-run-file" onclick="runUpload()">Phân tích ảnh đã chọn</button>
      <select id="sel-sample"></select>
      <button class="secondary" id="btn-run-sample" onclick="runSample()">Chạy ảnh MRI mẫu</button>
    </div>

    <div id="res-box" class="hidden" style="margin-top:14px;">
      <div class="row" style="justify-content:space-between; align-items:flex-start;">
        <div>
          <div style="font-size:18px; font-weight:800;" id="res-verdict">-</div>
          <div class="sub" id="res-metrics">-</div>
          <div style="font-size:13px; color:var(--ok); font-weight:600; margin-top:4px;" id="res-meta"></div>
        </div>
      </div>
      <div id="res-bars" style="margin-top:10px; max-width:520px;"></div>
      <div class="imgs">
        <div class="img-box"><img id="img-orig" /><div class="cap">1. Ảnh MRI 2D Gốc</div></div>
        <div class="img-box"><img id="img-proc" /><div class="cap">2. Chuẩn hóa + CLAHE (256×256)</div></div>
        <div class="img-box" id="box-contour"><img id="img-contour" /><div class="cap">3. Khoanh vùng U-Net (Vàng: AI | Xanh: GT)</div></div>
      </div>
    </div>
  </div>

  <!-- Academic Defense Notes (Auto-switches with Mode 1 / Mode 2) -->
  <div class="panel">
    <h2>🎓 Phân tích Ưu / Nhược điểm & Định hướng Khắc phục (Phục vụ thuyết trình Hội đồng)</h2>
    <div id="notes-smartphone" class="notes">
      <div class="note-card"><b>Ưu điểm (Smartphone On-Device):</b><br>• Chi phí phần cứng bổ sung = 0 đồng, tích hợp sẵn màn hình cảm ứng + pin + ARM64 mạnh.<br>• Bật chế độ máy bay chạy 100% offline, cơ động cho bác sĩ tuyến xã / xe khám lưu động.</div>
      <div class="note-card"><b>Thiếu sót thực tế:</b><br>• Vỏ kín + pin Li-Po nên chạy tải nặng 24/7 sẽ nóng và giảm xung (<i>thermal throttling</i>).<br>• Không có cổng LAN dây (RJ45) nối trực tiếp máy chụp MRI/PACS; Android sandbox dễ bóp tiến trình nền.</div>
      <div class="note-card"><b>Định hướng khắc phục:</b><br>• Dùng đúng vai trò sàng lọc nhanh theo ca (<i>on-demand</i>).<br>• Đóng gói <code>.apk</code> native bằng <code>onnxruntime-android</code> + tăng tốc NNAPI, loại bỏ overhead của lớp Termux.</div>
    </div>
    <div id="notes-sbc" class="notes hidden">
      <div class="note-card"><b>Ưu điểm (Vi máy tính nhúng SBC — Pi / Orange Pi):</b><br>• Đặt cố định tại phòng chụp, phục vụ nhiều máy trạm bác sĩ qua mạng LAN nội bộ, chạy 24/7 không lo chai pin.<br>• Phù hợp làm <b>Edge Worker</b> trong mạng <b>Federated Learning (FedAvg)</b> đồng bộ <code>state_dict</code> về Aggregator.</div>
      <div class="note-card"><b>Thiếu sót thực tế:</b><br>• Tốn chi phí mua bo mạch + nguồn 5V/3A–5A + vỏ tản nhiệt + cấu hình mạng nội bộ.<br>• Khi khóa 1–2 luồng CPU (mô phỏng SBC giá rẻ), mô hình nặng bị trễ lớn — chứng minh bắt buộc phải nén tìm <b>Điểm vàng</b>.<br>• Lớp mô phỏng Linux <code>proot</code> trên Android có overhead nhẹ và thiếu cổng vật lý RJ45/GPIO.</div>
      <div class="note-card"><b>Định hướng khắc phục:</b><br>• Triển khai thực địa trên <b>Orange Pi Zero 3 (H618 2–4GB)</b> hoặc <b>Raspberry Pi 4/5</b> chạy Debian thuần + <code>systemd</code> + tản nhiệt chủ động, cắm dây LAN nối thẳng trạm PACS và cập nhật <code>state_dict</code> định kỳ ban đêm.</div>
    </div>
  </div>
</div>

<script>
let currentMode = "smartphone";
let initializedSelects = false;

async function fetchStatus() {
  const res = await fetch("/api/status");
  const d = await res.json();
  currentMode = d.mode;
  const port = location.port || "8000";
  const lanUrl = `http://${d.host_ip}:${port}`;

  document.getElementById("hw-line").textContent = `${d.arch} · ${d.os} · ${d.cpu_count} CPU cores · Tổng lượt suy luận: ${d.total_requests} (TB ${d.avg_latency_ms} ms)`;
  document.getElementById("st-mode").textContent = d.mode === "smartphone" ? "📱 Smartphone" : "🖥️ SBC Server";
  document.getElementById("st-ip").textContent = d.host_ip + ":" + port;
  document.getElementById("st-model").textContent = d.model ? `${d.model.replace('.onnx','')} (${d.model_size_mb} MB)` : "Chưa có";
  document.getElementById("st-threads").textContent = d.threads_label;
  document.getElementById("st-ram").textContent = (d.ram_rss_mb ?? "-") + " MB" + (d.mem_avail_mb ? ` / trống ${d.mem_avail_mb} MB` : "");
  document.getElementById("st-temp").textContent = d.soc_temp_c !== null ? `${d.soc_temp_c} °C` : "N/A (PC)";
  document.getElementById("sbc-url").textContent = lanUrl;

  document.getElementById("btn-smartphone").classList.toggle("active", d.mode === "smartphone");
  document.getElementById("btn-sbc").classList.toggle("active", d.mode === "sbc");
  document.getElementById("sbc-banner").classList.toggle("hidden", d.mode !== "sbc");
  document.getElementById("notes-smartphone").classList.toggle("hidden", d.mode !== "smartphone");
  document.getElementById("notes-sbc").classList.toggle("hidden", d.mode !== "sbc");
  document.getElementById("diag-title").textContent = d.mode === "smartphone"
    ? "🩺 Chẩn đoán MRI 2D Trực tiếp trên Smartphone (Offline 100%)"
    : "📡 Gửi ảnh MRI tới Hộp Thiết bị Biên SBC (Client LAN Tester)";

  if (!initializedSelects) {
    const selM = document.getElementById("sel-model");
    selM.innerHTML = d.available_models.map(m => `<option value="${m.name}">${m.name} (${m.size_mb} MB)</option>`).join("");
    if (d.model) selM.value = d.model;

    const selS = document.getElementById("sel-sample");
    selS.innerHTML = d.sample_files.length
      ? d.sample_files.map(s => `<option value="${s}">${s}</option>`).join("")
      : `<option value="">(Không có ảnh mẫu)</option>`;
    initializedSelects = true;
  } else {
    if (d.model) document.getElementById("sel-model").value = d.model;
  }
  document.getElementById("sel-threads").value = String(d.threads);

  const tbody = document.getElementById("log-body");
  if (d.recent_logs && d.recent_logs.length) {
    tbody.innerHTML = d.recent_logs.map(l => `
      <tr>
        <td>${l.time}</td><td><code>${l.client}</code></td><td>${l.file}</td>
        <td>${l.model.replace('.onnx','')}</td><td>${l.threads}T</td>
        <td><b>${l.pred}</b> (${l.conf}%)</td><td><b>${l.latency_ms} ms</b></td>
        <td>${l.temp_c !== null ? l.temp_c + '°C' : '-'}</td>
      </tr>
    `).join("");
  }
}

async function switchMode(mode) {
  const defaultThreads = mode === "smartphone" ? 0 : 2;
  await fetch("/api/config", {
    method: "POST",
    headers: {"Content-Type": "application/json"},
    body: JSON.stringify({ mode, threads: defaultThreads })
  });
  await fetchStatus();
}

async function applyConfig() {
  const model = document.getElementById("sel-model").value;
  const threads = parseInt(document.getElementById("sel-threads").value, 10);
  await fetch("/api/config", {
    method: "POST",
    headers: {"Content-Type": "application/json"},
    body: JSON.stringify({ mode: currentMode, model, threads })
  });
  await fetchStatus();
}

function renderResult(r) {
  document.getElementById("res-box").classList.remove("hidden");
  document.getElementById("res-verdict").textContent = `Kết luận: ${r.pred_label_vi} (${r.confidence_pct}%)`;
  let mTxt = `Latency: ${r.latency_ms} ms (${r.fps} FPS) · CPU: ${r.threads_used} luồng · Model: ${r.model}`;
  if (r.area) mTxt += ` · Diện tích u: ${r.area.tumor_pixels} px (${r.area.area_ratio_percent}%)`;
  if (r.ram_rss_mb) mTxt += ` · RAM: ${r.ram_rss_mb} MB`;
  if (r.soc_temp_c !== null) mTxt += ` · SoC: ${r.soc_temp_c}°C`;
  document.getElementById("res-metrics").textContent = mTxt;

  if (r.meta) {
    const ok = r.meta.label === r.pred_key ? "KHỚP dự đoán" : "CHƯA KHỚP dự đoán";
    document.getElementById("res-meta").textContent = `Hồ sơ Figshare .mat — Nhãn bác sĩ: ${r.meta.label} | PID: ${r.meta.pid} → ${ok}`;
  } else {
    document.getElementById("res-meta").textContent = "";
  }

  document.getElementById("res-bars").innerHTML = r.probs.map((p, idx) => `
    <div class="bar-row">
      <div class="bar-lbl"><span>${p.label_vi}</span><b>${p.prob_pct}%</b></div>
      <div class="bar-bg"><div class="bar-fg" style="width:${Math.max(1, p.prob_pct)}%; background:${idx === 0 ? 'var(--accent)' : '#64748b'}"></div></div>
    </div>
  `).join("");

  document.getElementById("img-orig").src = r.orig_b64;
  document.getElementById("img-proc").src = r.proc_b64;
  const cBox = document.getElementById("box-contour");
  if (r.contour_b64) {
    cBox.classList.remove("hidden");
    document.getElementById("img-contour").src = r.contour_b64;
  } else {
    cBox.classList.add("hidden");
  }
}

async function runSample() {
  const name = document.getElementById("sel-sample").value;
  if (!name) return alert("Chưa có ảnh mẫu.");
  const crop_brain = document.getElementById("chk-crop").checked;
  const btn = document.getElementById("btn-run-sample");
  btn.disabled = true; btn.textContent = "Đang chạy...";
  try {
    const res = await fetch("/api/predict", {
      method: "POST",
      headers: {"Content-Type": "application/json"},
      body: JSON.stringify({ sample_name: name, crop_brain })
    });
    const d = await res.json();
    if (d.error) throw new Error(d.error);
    renderResult(d);
    await fetchStatus();
  } catch (e) {
    alert("Lỗi: " + e.message);
  } finally {
    btn.disabled = false; btn.textContent = "Chạy ảnh MRI mẫu";
  }
}

async function runUpload() {
  const inp = document.getElementById("file-input");
  if (!inp.files.length) return alert("Hãy chọn file ảnh MRI (.png, .jpg, .mat) trước.");
  const file = inp.files[0];
  const crop_brain = document.getElementById("chk-crop").checked;
  const btn = document.getElementById("btn-run-file");
  btn.disabled = true; btn.textContent = "Đang phân tích...";
  try {
    const b64 = await new Promise((resolve, reject) => {
      const fr = new FileReader();
      fr.onload = () => resolve(fr.result.split(",")[1]);
      fr.onerror = reject;
      fr.readAsDataURL(file);
    });
    const res = await fetch("/api/predict", {
      method: "POST",
      headers: {"Content-Type": "application/json"},
      body: JSON.stringify({ filename: file.name, image_b64: b64, crop_brain })
    });
    const d = await res.json();
    if (d.error) throw new Error(d.error);
    renderResult(d);
    await fetchStatus();
  } catch (e) {
    alert("Lỗi: " + e.message);
  } finally {
    btn.disabled = false; btn.textContent = "Phân tích ảnh đã chọn";
  }
}

fetchStatus();
setInterval(() => { if (currentMode === "sbc") fetchStatus(); }, 2000);
</script>
</body>
</html>
"""


def make_handler(runtime: DualModeEdgeRuntime):
    class EdgeHandler(BaseHTTPRequestHandler):
        def log_message(self, fmt, *args):
            pass

        def _send_json(self, payload: Dict, status: int = 200):
            body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            if self.path == "/" or self.path.startswith("/?"):
                body = HTML_PAGE.encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
            elif self.path == "/api/status":
                self._send_json(runtime.get_status())
            else:
                self._send_json({"error": "Not found"}, status=404)

        def do_POST(self):
            length = int(self.headers.get("Content-Length", "0"))
            raw = self.rfile.read(length) if length > 0 else b"{}"
            try:
                data = json.loads(raw.decode("utf-8"))
            except Exception as e:
                self._send_json({"error": f"JSON không hợp lệ: {e}"}, status=400)
                return

            if self.path == "/api/config":
                try:
                    status = runtime.configure(
                        mode=data.get("mode"),
                        model_name=data.get("model"),
                        threads=data.get("threads"),
                    )
                    self._send_json(status)
                except Exception as e:
                    self._send_json({"error": str(e)}, status=400)
                return

            if self.path == "/api/predict":
                client_ip = self.client_address[0]
                crop_brain = bool(data.get("crop_brain", True))
                seg_threshold = float(data.get("seg_threshold", 0.50))
                try:
                    if data.get("sample_name"):
                        sample_path = runtime.samples_dir / Path(data["sample_name"]).name
                        if not sample_path.exists():
                            raise FileNotFoundError(f"Không thấy ảnh mẫu: {sample_path.name}")
                        result = runtime.predict_file(
                            sample_path,
                            display_name=sample_path.name,
                            client_ip=client_ip,
                            crop_brain=crop_brain,
                            seg_threshold=seg_threshold,
                        )
                    elif data.get("image_b64"):
                        fname = Path(data.get("filename", "upload.png")).name
                        suffix = Path(fname).suffix or ".png"
                        raw_bytes = base64.b64decode(data["image_b64"])
                        with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as tmp:
                            tmp.write(raw_bytes)
                            tmp_path = Path(tmp.name)
                        try:
                            result = runtime.predict_file(
                                tmp_path,
                                display_name=fname,
                                client_ip=client_ip,
                                crop_brain=crop_brain,
                                seg_threshold=seg_threshold,
                            )
                        finally:
                            tmp_path.unlink(missing_ok=True)
                    else:
                        raise ValueError("Thiếu 'sample_name' hoặc 'image_b64'.")
                    self._send_json(result)
                except Exception as e:
                    self._send_json({"error": str(e)}, status=500)
                return

            self._send_json({"error": "Not found"}, status=404)

    return EdgeHandler


def main():
    parser = argparse.ArgumentParser(description="Dual-Mode Edge AI Server (Smartphone / SBC) cho MRI 2D")
    parser.add_argument("--host", default="0.0.0.0", help="Địa chỉ lắng nghe (mặc định 0.0.0.0 cho LAN)")
    parser.add_argument("--port", type=int, default=8000, help="Cổng HTTP (mặc định 8000)")
    parser.add_argument("--models-dir", type=str, default="", help="Thư mục chứa file .onnx")
    parser.add_argument("--samples-dir", type=str, default="", help="Thư mục chứa ảnh MRI mẫu")
    args = parser.parse_args()

    default_models = THIS_DIR / "models" if (THIS_DIR / "models").exists() else (ROOT_DIR / "outputs" / "checkpoints")
    default_samples = (
        THIS_DIR / "samples"
        if (THIS_DIR / "samples").exists()
        else (ROOT_DIR / "data" / "processed" / "segmentation" / "test" / "images")
    )

    models_dir = Path(args.models_dir) if args.models_dir else default_models
    samples_dir = Path(args.samples_dir) if args.samples_dir else default_samples

    runtime = DualModeEdgeRuntime(models_dir=models_dir, samples_dir=samples_dir)
    server = ThreadingHTTPServer((args.host, args.port), make_handler(runtime))
    lan_ip = get_lan_ip()

    print("=" * 72)
    print("  DUAL-MODE EDGE AI SERVER (SMARTPHONE ON-DEVICE <-> SBC LAN SERVER)")
    print("=" * 72)
    print(f"  * Thư mục model ONNX : {models_dir} ({len(runtime.list_models())} model)")
    print(f"  * Thư mục ảnh mẫu    : {samples_dir} ({len(runtime.list_samples())} ảnh)")
    print(f"  * Chế độ 1 (Trên ĐT) : http://127.0.0.1:{args.port}")
    print(f"  * Chế độ 2 (Qua LAN) : http://{lan_ip}:{args.port}")
    print("=" * 72)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\n[*] Đã dừng Edge Server.")
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
