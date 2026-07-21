import os
import sys
import glob
import time
import csv
import numpy as np
from PIL import Image
import matplotlib.pyplot as plt
from ultralytics import YOLO

def load_real_val_images(val_dir="./data/pcb_defects/valid/images", num_required=8):
    """Loads real validation images from dataset directory."""
    image_paths = glob.glob(os.path.join(val_dir, "*.jpg")) + glob.glob(os.path.join(val_dir, "*.png"))
    if not image_paths:
        val_dir_alt = "./data/pcb_defects/val/images"
        image_paths = glob.glob(os.path.join(val_dir_alt, "*.jpg")) + glob.glob(os.path.join(val_dir_alt, "*.png"))
        
    if not image_paths:
        print(f"ERROR: No real validation images found in {val_dir}. Run download_data.py first.", file=sys.stderr)
        sys.exit(1)

    loaded_images = []
    for i in range(num_required):
        img_path = image_paths[i % len(image_paths)]
        img = Image.open(img_path).convert("RGB")
        loaded_images.append(np.array(img))
        
    print(f"Loaded {len(image_paths)} real validation images for benchmarking (using batch samples).")
    return loaded_images


def measure_batch_latency(model, batch_images, num_runs=200, warmup=10):
    """Measures mean, p50, and p95 latency over num_runs iterations."""
    for _ in range(warmup):
        _ = model(batch_images, verbose=False)

    latencies = []
    for _ in range(num_runs):
        t0 = time.perf_counter()
        _ = model(batch_images, verbose=False)
        t1 = time.perf_counter()
        latencies.append((t1 - t0) * 1000.0)

    mean_ms = float(np.mean(latencies))
    p50_ms = float(np.percentile(latencies, 50))
    p95_ms = float(np.percentile(latencies, 95))
    return round(mean_ms, 2), round(p50_ms, 2), round(p95_ms, 2)


def main():
    base_path = "./model_assets/pcb_defect_model/weights"
    pt_path = f"{base_path}/best.pt"
    onnx_path = f"{base_path}/best.onnx"
    trt_path = f"{base_path}/best.engine"

    if not os.path.exists(pt_path):
        print(f"ERROR: PyTorch model not found at {pt_path}. Run training first.", file=sys.stderr)
        sys.exit(1)

    os.makedirs("./results", exist_ok=True)
    images = load_real_val_images(num_required=8)

    formats = [
        ("PyTorch", pt_path),
        ("ONNX", onnx_path),
        ("TensorRT", trt_path)
    ]

    batch_sizes = [1, 4, 8]
    benchmark_results = []

    print("\nStarting Latency Benchmark on Real Validation Images (>=200 runs)...")
    print("-" * 65)
    print(f"{'Format':<10} | {'Batch':<6} | {'Mean (ms)':<10} | {'P50 (ms)':<10} | {'P95 (ms)':<10}")
    print("-" * 65)

    for fmt_name, path in formats:
        if not os.path.exists(path):
            print(f"Skipping {fmt_name}: model file {path} not found.")
            continue

        try:
            print(f"Loading {fmt_name} model from {path}...")
            model = YOLO(path)
            for b in batch_sizes:
                try:
                    batch_sample = images[:b]
                    mean_ms, p50_ms, p95_ms = measure_batch_latency(model, batch_sample, num_runs=200, warmup=10)
                    print(f"{fmt_name:<10} | {b:<6} | {mean_ms:<10.2f} | {p50_ms:<10.2f} | {p95_ms:<10.2f}")
                    benchmark_results.append({
                        "format": fmt_name,
                        "batch_size": b,
                        "mean_ms": mean_ms,
                        "p50_ms": p50_ms,
                        "p95_ms": p95_ms
                    })
                except Exception as ex:
                    print(f"Failed benchmarking {fmt_name} at batch size {b}: {ex}")
        except Exception as e:
            print(f"Failed loading {fmt_name}: {e}")

    csv_path = "./results/latency.csv"
    with open(csv_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["format", "batch_size", "mean_ms", "p50_ms", "p95_ms"])
        writer.writeheader()
        writer.writerows(benchmark_results)
    print(f"\nLatency results written to {csv_path}")

    if benchmark_results:
        plt.figure(figsize=(9, 5))
        available_formats = sorted(list(set(r["format"] for r in benchmark_results)))
        x = np.arange(len(batch_sizes))
        width = 0.25
        
        fig, ax = plt.subplots(figsize=(8, 5))
        
        for idx, fmt in enumerate(available_formats):
            fmt_data = {r["batch_size"]: r["mean_ms"] for r in benchmark_results if r["format"] == fmt}
            fmt_means = [fmt_data.get(b, 0.0) for b in batch_sizes]
            offset = (idx - len(available_formats) / 2 + 0.5) * width
            rects = ax.bar(x + offset, fmt_means, width, label=fmt)
            ax.bar_label(rects, padding=3, fmt='%.1f')

        ax.set_ylabel('Mean Latency (ms)')
        ax.set_title('VisionGuard Latency Benchmark on Real Validation Images')
        ax.set_xticks(x)
        ax.set_xticklabels([f'Batch {b}' for b in batch_sizes])
        ax.legend()
        ax.grid(axis='y', linestyle='--', alpha=0.7)
        
        plt.tight_layout()
        plot_path = "./results/latency.png"
        plt.savefig(plot_path, dpi=300)
        plt.close()
        print(f"Latency bar chart saved to {plot_path}")

if __name__ == "__main__":
    main()
