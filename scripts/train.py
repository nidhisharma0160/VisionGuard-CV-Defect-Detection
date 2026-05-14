import os
from ultralytics import YOLO

def main():
    # Define paths
    data_yaml = os.path.abspath("./data/pcb_defects/data.yaml")
    
    if not os.path.exists(data_yaml):
        print(f"Dataset configuration not found at {data_yaml}")
        print("Please run scripts/download_data.py first.")
        return

    # Load a pretrained YOLOv8 model (nano version for speed)
    print("Loading YOLOv8n model...")
    model = YOLO("yolov8n.pt")

    # Train the model
    print("Starting training...")
    # device=0 implies the first NVIDIA GPU. If you run this on Mac, it will use CPU or MPS automatically if device is not specified.
    # To make it robust across environments, we let ultralytics auto-select the best device.
    results = model.train(
        data=data_yaml,
        epochs=50,
        imgsz=640,
        batch=16,
        project="model_assets",
        name="pcb_defect_model",
        exist_ok=True
    )

    print("Training completed.")
    print("Validating model...")
    
    # Validate to get per-class metrics
    metrics = model.val()
    print("Validation metrics:")
    print(metrics.box.map50) # mAP50
    print("Per-class metrics are saved in the model_assets/pcb_defect_model directory.")

if __name__ == "__main__":
    main()
