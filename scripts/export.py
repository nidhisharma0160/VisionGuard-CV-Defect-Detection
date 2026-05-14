import os
from ultralytics import YOLO

def main():
    model_path = "./model_assets/pcb_defect_model/weights/best.pt"
    if not os.path.exists(model_path):
        print(f"Model not found at {model_path}. Please run training first.")
        return

    print(f"Loading trained model from {model_path}...")
    model = YOLO(model_path)

    # 1. Export to ONNX
    print("Exporting to ONNX...")
    model.export(format="onnx")

    # 2. Export to TensorRT with FP16 quantization
    print("Exporting to TensorRT with FP16...")
    try:
        model.export(format="engine", half=True)
        print("TensorRT export successful.")
    except Exception as e:
        print(f"TensorRT export failed. Make sure you are running this in an environment with TensorRT installed and an NVIDIA GPU. Error: {e}")

if __name__ == "__main__":
    main()
