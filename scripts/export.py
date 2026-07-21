import os
import sys
from ultralytics import YOLO

def main():
    model_path = "./model_assets/pcb_defect_model/weights/best.pt"
    if not os.path.exists(model_path):
        print(f"ERROR: Model not found at {model_path}. Run training first.", file=sys.stderr)
        sys.exit(1)

    print(f"Loading trained model from {model_path}...")
    model = YOLO(model_path)

    # 1. Export to ONNX with dynamic batch size support
    print("Exporting model to ONNX format (dynamic batch=True)...")
    try:
        onnx_path = model.export(format="onnx", dynamic=True)
        print(f"ONNX export successful: {onnx_path}")
    except Exception as e:
        print(f"ERROR: ONNX export failed: {e}", file=sys.stderr)
        sys.exit(1)

    # 2. Export to TensorRT with FP16 quantization (optional GPU-only step)
    print("Exporting model to TensorRT engine with FP16 quantization (GPU-only)...")
    try:
        engine_path = model.export(format="engine", half=True, dynamic=True)
        print(f"TensorRT export successful: {engine_path}")
    except Exception as e:
        print(f"TensorRT export skipped or failed (TensorRT/CUDA environment required): {e}")
        print("Continuing pipeline: TensorRT engine export is optional and skipped on non-TensorRT targets.")

if __name__ == "__main__":
    main()
