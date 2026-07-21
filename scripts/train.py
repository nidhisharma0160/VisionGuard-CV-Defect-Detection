import os
import sys
import shutil
import argparse
import yaml
from ultralytics import YOLO

def main():
    parser = argparse.ArgumentParser(description="Train YOLOv8 PCB Defect Detection model.")
    parser.add_argument("--epochs", type=int, default=15, help="Number of training epochs")
    parser.add_argument("--batch", type=int, default=16, help="Batch size")
    parser.add_argument("--imgsz", type=int, default=640, help="Image size")
    parser.add_argument("--data", type=str, default="./data/pcb_defects/data.yaml", help="Path to data.yaml")
    args = parser.parse_args()

    data_yaml = os.path.abspath(args.data)
    
    if not os.path.exists(data_yaml):
        print(f"ERROR: Dataset configuration not found at {data_yaml}", file=sys.stderr)
        print("Please run scripts/download_data.py first.", file=sys.stderr)
        sys.exit(1)

    with open(data_yaml, 'r') as f:
        data_cfg = yaml.safe_load(f)
    
    class_names = data_cfg.get('names', [])
    num_classes = data_cfg.get('nc', len(class_names))
    print(f"Loaded dataset configuration from {data_yaml}: {num_classes} classes -> {class_names}")

    print("Loading YOLOv8n base model...")
    model = YOLO("yolov8n.pt")

    print(f"Starting training for {args.epochs} epochs...")
    train_results = model.train(
        data=data_yaml,
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        project="model_assets",
        name="pcb_defect_model",
        exist_ok=True
    )

    save_dir = str(train_results.save_dir)
    target_weights_dir = os.path.join("model_assets", "pcb_defect_model", "weights")
    target_best_weights = os.path.join(target_weights_dir, "best.pt")

    actual_best_weights = os.path.join(save_dir, "weights", "best.pt")
    
    if os.path.exists(actual_best_weights):
        os.makedirs(target_weights_dir, exist_ok=True)
        if os.path.abspath(actual_best_weights) != os.path.abspath(target_best_weights):
            shutil.copy2(actual_best_weights, target_best_weights)
            
    if not os.path.exists(target_best_weights):
        print(f"ERROR: Expected model weights file at {target_best_weights} was not found.", file=sys.stderr)
        sys.exit(1)

    print(f"Training completed successfully. Weights saved at {target_best_weights}")

if __name__ == "__main__":
    main()
