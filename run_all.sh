#!/usr/bin/env bash
set -eo pipefail

PYTHON_BIN="${PYTHON:-python3}"
if [ -d ".venv" ]; then
  PYTHON_BIN=".venv/bin/python"
fi

echo "======================================================="
echo " VisionGuard End-to-End PCB Defect Pipeline Execution  "
echo "======================================================="

echo "[1/5] Downloading / preparing dataset..."
$PYTHON_BIN scripts/download_data.py

echo "[2/5] Training YOLOv8 model..."
$PYTHON_BIN scripts/train.py --epochs 15

echo "[3/5] Evaluating model on validation split..."
$PYTHON_BIN scripts/eval.py

echo "[4/5] Exporting model formats (ONNX / TensorRT)..."
$PYTHON_BIN scripts/export.py

echo "[5/5] Benchmarking inference latency across batch sizes..."
$PYTHON_BIN scripts/benchmark.py

echo "======================================================="
echo " Pipeline execution completed successfully!            "
echo " Results written to results/ directory.                "
echo "======================================================="
