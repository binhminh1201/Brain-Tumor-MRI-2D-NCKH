#!/usr/bin/env bash
# Kịch bản cài đặt & chạy nhanh Dual-Mode Edge AI thuần Native ARM64 trên Android Termux
# (KHÔNG cần proot, KHÔNG cần PyTorch — chạy trực tiếp sát phần cứng Snapdragon ARM64!)
# Cách dùng trong Termux:
#   bash /sdcard/BrainTumorEdge/edge/setup_termux_edge.sh install
#   bash /sdcard/BrainTumorEdge/edge/setup_termux_edge.sh run
#   bash /sdcard/BrainTumorEdge/edge/setup_termux_edge.sh bench

set -euo pipefail

CMD="${1:-run}"
EDGE_SRC="/sdcard/BrainTumorEdge"

if [ "$CMD" = "install" ]; then
  echo "[1/2] Cài gói prebuilt Native ARM64 (onnxruntime, opencv, numpy, pillow, h5py)..."
  yes | pkg update -y || true
  pkg install -y x11-repo
  pkg install -y libc++ dbus python python-numpy python-pillow python-h5py python-onnxruntime opencv-python
  mkdir -p "${PREFIX:-/data/data/com.termux/files/usr}/lib/plugin"
  echo "[2/2] Kiểm tra import nhanh..."
  python -c "import cv2, numpy, onnxruntime as ort, h5py, PIL; print('NATIVE_ARM64_OK | ORT:', ort.__version__, '| CV2:', cv2.__version__)"
  exit 0
fi

if [ "$CMD" = "run" ]; then
  echo "[*] Khởi chạy Dual-Mode Edge Server (Native ARM64) trên cổng 8000..."
  cd "$EDGE_SRC"
  exec python edge/edge_app.py --host 0.0.0.0 --port 8000 --models-dir "$EDGE_SRC/models" --samples-dir "$EDGE_SRC/samples"
fi

if [ "$CMD" = "bench" ]; then
  echo "[*] Chạy Benchmark Native ARM64 (1T / 2T / 4T / Auto)..."
  cd "$EDGE_SRC"
  python edge/edge_benchmark.py --models-dir "$EDGE_SRC/models" --runs 10 --out "$EDGE_SRC/edge_arm64_benchmark.csv"
  echo "[+] File kết quả nằm tại: $EDGE_SRC/edge_arm64_benchmark.csv"
  exit 0
fi

echo "Cách dùng: bash $0 [install | run | bench]"
