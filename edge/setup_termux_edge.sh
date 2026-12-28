#!/usr/bin/env bash
# Kịch bản cài đặt & chạy nhanh Dual-Mode Edge AI trên Android (Termux -> Debian ARM64)
# Cách dùng trong Termux trên Redmi Note 8:
#   termux-setup-storage
#   bash /sdcard/BrainTumorEdge/edge/setup_termux_edge.sh install
#   bash /sdcard/BrainTumorEdge/edge/setup_termux_edge.sh run
#   bash /sdcard/BrainTumorEdge/edge/setup_termux_edge.sh bench

set -euo pipefail

CMD="${1:-run}"
EDGE_SRC="/sdcard/BrainTumorEdge"

if [ "$CMD" = "install" ]; then
  echo "[1/3] Cài proot-distro và Debian ARM64 trong Termux..."
  pkg update -y
  pkg install -y proot-distro
  if ! proot-distro list 2>/dev/null | grep -q "debian.*installed"; then
    proot-distro install debian
  fi

  echo "[2/3] Cài Python 3 + thư viện ONNX siêu nhẹ trong Debian ARM64 (KHÔNG cài PyTorch)..."
  proot-distro login debian --shared-tmp -- bash -c '
    set -e
    apt-get update -y
    apt-get install -y python3 python3-pip python3-venv libglib2.0-0 libgl1
    python3 -m venv /root/edge_venv
    /root/edge_venv/bin/pip install --upgrade pip
    /root/edge_venv/bin/pip install numpy opencv-python-headless onnxruntime pillow h5py
  '
  echo "[3/3] Hoàn tất! Chạy ứng dụng bằng lệnh:"
  echo "  bash /sdcard/BrainTumorEdge/edge/setup_termux_edge.sh run"
  exit 0
fi

if [ "$CMD" = "run" ]; then
  echo "[*] Khởi chạy Dual-Mode Edge Server trên cổng 8000..."
  proot-distro login debian --shared-tmp --bind "$EDGE_SRC:/opt/BrainTumorEdge" -- bash -c '
    cd /opt/BrainTumorEdge
    /root/edge_venv/bin/python edge/edge_app.py --host 0.0.0.0 --port 8000 --models-dir /opt/BrainTumorEdge/models --samples-dir /opt/BrainTumorEdge/samples
  '
  exit 0
fi

if [ "$CMD" = "bench" ]; then
  echo "[*] Chạy Benchmark ARM64 (1T / 2T / 4T / Auto)..."
  proot-distro login debian --shared-tmp --bind "$EDGE_SRC:/opt/BrainTumorEdge" -- bash -c '
    cd /opt/BrainTumorEdge
    /root/edge_venv/bin/python edge/edge_benchmark.py --models-dir /opt/BrainTumorEdge/models --runs 20 --out /opt/BrainTumorEdge/edge_arm64_benchmark.csv
  '
  echo "[+] File kết quả nằm tại: /sdcard/BrainTumorEdge/edge_arm64_benchmark.csv"
  exit 0
fi

echo "Cách dùng: bash $0 [install | run | bench]"
