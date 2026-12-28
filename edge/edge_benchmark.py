"""
Kịch bản Đo Benchmark Thực Tế Trên Thiết Bị Biên ARM64 / CPU Hạn Chế (ZERO PyTorch):
- Quét toàn bộ file .onnx theo các mức khóa luồng CPU (1 thread, 2 threads, 4 threads, Auto).
- Đo Latency trung bình (ms), P95 (ms), FPS, Peak RAM tiến trình (MB) và Nhiệt độ SoC (°C) trước/sau.
- Xuất bảng CSV `edge_arm64_benchmark.csv` để đưa thẳng vào Báo cáo & Bài báo NCKH.

Chạy trên điện thoại (Termux/Debian) hoặc PC:
    python edge/edge_benchmark.py --runs 25
"""

import argparse
import csv
import os
from pathlib import Path
import platform
import sys
import time
import numpy as np
import onnxruntime as ort

THIS_DIR = Path(__file__).resolve().parent
ROOT_DIR = THIS_DIR.parent if (THIS_DIR.parent / "src" / "mri_io.py").exists() else THIS_DIR
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from edge.edge_app import read_system_telemetry
from src.config import IMAGE_SIZE


def run_single_benchmark(onnx_path: Path, threads: int, runs: int = 25, warmup: int = 5) -> dict:
    opts = ort.SessionOptions()
    opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    if threads > 0:
        opts.intra_op_num_threads = threads
        opts.inter_op_num_threads = 1

    t_before = read_system_telemetry()
    session = ort.InferenceSession(str(onnx_path), opts, providers=["CPUExecutionProvider"])
    in_name = session.get_inputs()[0].name
    outputs_meta = session.get_outputs()
    is_mt = len(outputs_meta) >= 2
    is_seg_only = (not is_mt) and (len(outputs_meta[0].shape) == 4)
    task_label = "MultiTask U-Net" if is_mt else ("Segmentation U-Net" if is_seg_only else "Classifier")

    dummy = np.random.randn(1, 3, IMAGE_SIZE[0], IMAGE_SIZE[1]).astype(np.float32)
    for _ in range(warmup):
        session.run(None, {in_name: dummy})

    latencies = []
    for _ in range(runs):
        t0 = time.perf_counter()
        session.run(None, {in_name: dummy})
        latencies.append((time.perf_counter() - t0) * 1000.0)

    t_after = read_system_telemetry()
    avg_ms = float(np.mean(latencies))
    p95_ms = float(np.percentile(latencies, 95))
    fps = 1000.0 / avg_ms if avg_ms > 0 else 0.0

    profile_name = (
        f"Auto ({os.cpu_count()}T - Smartphone)"
        if threads == 0
        else (f"{threads}T (SBC Pi4)" if threads == 4 else (f"{threads}T (SBC OrangePi)" if threads == 2 else "1T (Ultra-Low)"))
    )

    return {
        "Device_Arch": f"{platform.machine()} ({platform.system()})",
        "Model": onnx_path.name,
        "Task": task_label,
        "Size_MB": round(onnx_path.stat().st_size / (1024.0 * 1024.0), 2),
        "Profile": profile_name,
        "Threads": threads if threads > 0 else (os.cpu_count() or 1),
        "Avg_ms": round(avg_ms, 2),
        "P95_ms": round(p95_ms, 2),
        "FPS": round(fps, 1),
        "RAM_RSS_MB": t_after["ram_rss_mb"],
        "Temp_Before_C": t_before["soc_temp_c"],
        "Temp_After_C": t_after["soc_temp_c"],
    }


def main():
    parser = argparse.ArgumentParser(description="Đo Benchmark ONNX trên thiết bị biên ARM64/CPU")
    parser.add_argument("--models-dir", type=str, default="")
    parser.add_argument("--runs", type=int, default=20)
    parser.add_argument("--threads", type=str, default="1,2,4,0", help="Danh sách luồng CPU cần đo (0 = Auto)")
    parser.add_argument("--out", type=str, default="edge_arm64_benchmark.csv")
    args = parser.parse_args()

    default_models = THIS_DIR / "models" if (THIS_DIR / "models").exists() else (ROOT_DIR / "outputs" / "checkpoints")
    models_dir = Path(args.models_dir) if args.models_dir else default_models
    thread_list = [int(x.strip()) for x in args.threads.split(",") if x.strip()]

    onnx_files = sorted(models_dir.glob("*.onnx"))
    if not onnx_files:
        print(f"[!] Không tìm thấy file .onnx nào tại: {models_dir}")
        return

    print(f"[*] Thiết bị: {platform.machine()} ({platform.system()}) | CPU cores: {os.cpu_count()}")
    print(f"[*] Đo {len(onnx_files)} model × {len(thread_list)} mức luồng ({args.runs} vòng/mốc)...\n")

    rows = []
    for p in onnx_files:
        for th in thread_list:
            r = run_single_benchmark(p, threads=th, runs=args.runs)
            rows.append(r)
            print(
                f"  {r['Model']:36s} | {r['Profile']:22s} | "
                f"{r['Avg_ms']:7.2f} ms (P95: {r['P95_ms']:6.2f}) | {r['FPS']:5.1f} FPS | "
                f"RAM: {r['RAM_RSS_MB']} MB | Temp: {r['Temp_After_C']}°C"
            )

    out_path = Path(args.out)
    with open(out_path, "w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    print(f"\n[+] Đã lưu kết quả Benchmark thiết bị biên tại: {out_path.resolve()}")


if __name__ == "__main__":
    main()
