import os
import time
import numpy as np
from ultralytics import YOLO

def measure_latency(model, img, num_runs=100):
    # Warmup
    for _ in range(10):
        _ = model(img, verbose=False)
    
    start_time = time.time()
    for _ in range(num_runs):
        _ = model(img, verbose=False)
    end_time = time.time()
    
    avg_latency = ((end_time - start_time) / num_runs) * 1000 # in ms
    return avg_latency

def main():
    base_path = "./model_assets/pcb_defect_model/weights"
    pt_path = f"{base_path}/best.pt"
    onnx_path = f"{base_path}/best.onnx"
    trt_path = f"{base_path}/best.engine"
    
    if not os.path.exists(pt_path):
        print("PyTorch model not found. Run training first.")
        return

    # Create a dummy image for benchmarking
    dummy_img = np.zeros((640, 640, 3), dtype=np.uint8)

    print("Benchmarking PyTorch model...")
    pt_model = YOLO(pt_path)
    pt_latency = measure_latency(pt_model, dummy_img)
    print(f"PyTorch Latency: {pt_latency:.2f} ms")

    if os.path.exists(onnx_path):
        print("Benchmarking ONNX model...")
        onnx_model = YOLO(onnx_path)
        onnx_latency = measure_latency(onnx_model, dummy_img)
        print(f"ONNX Latency: {onnx_latency:.2f} ms")
    else:
        onnx_latency = "N/A"
        print("ONNX model not found.")

    if os.path.exists(trt_path):
        print("Benchmarking TensorRT model...")
        try:
            trt_model = YOLO(trt_path)
            trt_latency = measure_latency(trt_model, dummy_img)
            print(f"TensorRT Latency: {trt_latency:.2f} ms")
        except Exception as e:
            trt_latency = "N/A"
            print(f"Failed to load TensorRT model: {e}")
    else:
        trt_latency = "N/A"
        print("TensorRT model not found.")

    print("\n--- Latency Benchmark Summary ---")
    print(f"PyTorch:  {pt_latency} ms" if isinstance(pt_latency, str) else f"PyTorch:  {pt_latency:.2f} ms")
    print(f"ONNX:     {onnx_latency} ms" if isinstance(onnx_latency, str) else f"ONNX:     {onnx_latency:.2f} ms")
    print(f"TensorRT: {trt_latency} ms" if isinstance(trt_latency, str) else f"TensorRT: {trt_latency:.2f} ms")

if __name__ == "__main__":
    main()
