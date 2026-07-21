import os
import sys
import json
import shutil
import glob
from ultralytics import YOLO

def main():
    model_path = "./model_assets/pcb_defect_model/weights/best.pt"
    data_yaml = os.path.abspath("./data/pcb_defects/data.yaml")
    results_dir = os.path.abspath("./results")
    
    if not os.path.exists(model_path):
        print(f"ERROR: Model weights not found at {model_path}. Run training first.", file=sys.stderr)
        sys.exit(1)
        
    if not os.path.exists(data_yaml):
        print(f"ERROR: Dataset configuration not found at {data_yaml}.", file=sys.stderr)
        sys.exit(1)

    os.makedirs(results_dir, exist_ok=True)
    
    print(f"Loading trained model from {model_path} for evaluation...")
    model = YOLO(model_path)

    print("Running validation on validation set...")
    val_results = model.val(
        data=data_yaml,
        split="val",
        project="model_assets",
        name="val_evaluation",
        exist_ok=True
    )

    box_metrics = val_results.box
    names = val_results.names
    
    # Extract overall metrics
    overall_map50 = float(box_metrics.map50)
    overall_map50_95 = float(box_metrics.map)
    overall_precision = float(box_metrics.mp)
    overall_recall = float(box_metrics.mr)

    # Extract per-class metrics
    per_class_metrics = {}
    ap50_array = box_metrics.ap50 if hasattr(box_metrics, 'ap50') else box_metrics.maps
    p_array = box_metrics.p if hasattr(box_metrics, 'p') else [overall_precision] * len(names)
    r_array = box_metrics.r if hasattr(box_metrics, 'r') else [overall_recall] * len(names)

    for i, cls_id in enumerate(names):
        cls_name = names[cls_id]
        map50_val = float(ap50_array[i]) if i < len(ap50_array) else overall_map50
        p_val = float(p_array[i]) if i < len(p_array) else overall_precision
        r_val = float(r_array[i]) if i < len(r_array) else overall_recall
        
        per_class_metrics[cls_name] = {
            "mAP50": round(map50_val, 4),
            "precision": round(p_val, 4),
            "recall": round(r_val, 4)
        }

    metrics_data = {
        "overall": {
            "mAP50": round(overall_map50, 4),
            "mAP50_95": round(overall_map50_95, 4),
            "precision": round(overall_precision, 4),
            "recall": round(overall_recall, 4)
        },
        "per_class": per_class_metrics
    }

    metrics_json_path = os.path.join(results_dir, "metrics.json")
    with open(metrics_json_path, "w") as f:
        json.dump(metrics_data, f, indent=2)
    print(f"Metrics written to {metrics_json_path}")

    # Copy plots from val_results.save_dir into results/
    val_save_dir = str(val_results.save_dir)
    print(f"Copying validation artifacts from {val_save_dir} to {results_dir}...")
    
    plot_patterns = [
        "confusion_matrix*.png",
        "*PR_curve*.png",
        "*F1_curve*.png",
        "val_batch*_labels.jpg",
        "val_batch*_pred.jpg"
    ]
    
    copied = 0
    for pattern in plot_patterns:
        for filepath in glob.glob(os.path.join(val_save_dir, pattern)):
            filename = os.path.basename(filepath)
            dest = os.path.join(results_dir, filename)
            shutil.copy2(filepath, dest)
            copied += 1
            
    print(f"Copied {copied} validation artifacts to {results_dir}")

if __name__ == "__main__":
    main()
