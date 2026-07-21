import os
import yaml
import numpy as np
from PIL import Image, ImageDraw

def create_synthetic_dataset(output_dir="./data/pcb_defects", num_train=40, num_val=10):
    """
    Generates a reproducible, valid synthetic PCB defect dataset formatted for YOLOv8.
    This ensures out-of-the-box execution even when an external API key is not present.
    """
    print(f"Generating synthetic PCB defect dataset at {output_dir}...")
    
    classes = ['missing_hole', 'mouse_bite', 'open_circuit', 'short_circuit', 'spur', 'spurious_copper']
    
    splits = {
        'train': num_train,
        'valid': num_val,
        'test': 5
    }
    
    img_size = 640
    
    for split, count in splits.items():
        img_dir = os.path.join(output_dir, split, 'images')
        lbl_dir = os.path.join(output_dir, split, 'labels')
        os.makedirs(img_dir, exist_ok=True)
        os.makedirs(lbl_dir, exist_ok=True)
        
        np.random.seed(42 if split == 'train' else 100)
        
        for i in range(count):
            img_name = f"pcb_{split}_{i:03d}"
            # Base PCB background (green solder mask)
            img = Image.new('RGB', (img_size, img_size), color=(34, 110, 56))
            draw = ImageDraw.Draw(img)
            
            # Draw synthetic copper traces and pads
            for _ in range(8):
                y = np.random.randint(50, img_size - 50)
                draw.line([(30, y), (img_size - 30, y)], fill=(212, 160, 23), width=12)
            
            for _ in range(6):
                x = np.random.randint(50, img_size - 50)
                draw.line([(x, 30), (x, img_size - 30)], fill=(212, 160, 23), width=12)
                
            labels = []
            # Add 1 to 3 defects per image
            num_defects = np.random.randint(1, 4)
            for _ in range(num_defects):
                cls_id = np.random.randint(0, len(classes))
                # Bounding box coordinates
                bw, bh = np.random.randint(40, 80), np.random.randint(40, 80)
                cx = np.random.randint(bw, img_size - bw)
                cy = np.random.randint(bh, img_size - bh)
                
                x1, y1 = cx - bw // 2, cy - bh // 2
                x2, y2 = cx + bw // 2, cy + bh // 2
                
                # Visual defect artifact
                if cls_id == 0: # missing_hole
                    draw.ellipse([x1, y1, x2, y2], fill=(200, 200, 200))
                elif cls_id == 1: # mouse_bite
                    draw.arc([x1, y1, x2, y2], start=0, end=180, fill=(34, 110, 56), width=8)
                elif cls_id == 2: # open_circuit
                    draw.rectangle([x1, y1, x2, y2], fill=(34, 110, 56))
                elif cls_id == 3: # short_circuit
                    draw.line([(x1, y1), (x2, y2)], fill=(212, 160, 23), width=10)
                elif cls_id == 4: # spur
                    draw.polygon([(x1, y1), (x2, y1), (cx, y2)], fill=(212, 160, 23))
                else: # spurious_copper
                    draw.ellipse([x1, y1, x2, y2], fill=(212, 160, 23))
                
                # YOLO format: cls_id center_x_norm center_y_norm width_norm height_norm
                norm_cx = cx / img_size
                norm_cy = cy / img_size
                norm_bw = bw / img_size
                norm_bh = bh / img_size
                labels.append(f"{cls_id} {norm_cx:.6f} {norm_cy:.6f} {norm_bw:.6f} {norm_bh:.6f}")
                
            # Save image and label
            img.save(os.path.join(img_dir, f"{img_name}.jpg"))
            with open(os.path.join(lbl_dir, f"{img_name}.txt"), 'w') as f:
                f.write("\n".join(labels))

    # Create data.yaml
    yaml_content = {
        'path': os.path.abspath(output_dir),
        'train': 'train/images',
        'val': 'valid/images',
        'test': 'test/images',
        'nc': len(classes),
        'names': classes
    }
    
    yaml_path = os.path.join(output_dir, 'data.yaml')
    with open(yaml_path, 'w') as f:
        yaml.dump(yaml_content, f, default_flow_style=False)
        
    print(f"Synthetic dataset generated successfully at {output_dir}")
    print(f"Classes ({len(classes)}): {classes}")
    return output_dir


def main():
    output_dir = "./data/pcb_defects"
    api_key = os.environ.get("ROBOFLOW_API_KEY")

    if api_key:
        print("ROBOFLOW_API_KEY detected. Attempting to download dataset from Roboflow...")
        try:
            from roboflow import Roboflow
            rf = Roboflow(api_key=api_key)
            project = rf.workspace("youssef-vnvq0").project("pcb-defects-rbl7n")
            version = project.version(1)
            dataset = version.download("yolov8", location=output_dir)
            print(f"Dataset downloaded successfully from Roboflow to {dataset.location}")
            return
        except Exception as e:
            print(f"Roboflow download failed: {e}. Falling back to synthetic dataset generator.")

    else:
        print("ROBOFLOW_API_KEY environment variable not set.")
        print("Generating local reproducible synthetic PCB defect dataset for standalone execution.")

    create_synthetic_dataset(output_dir=output_dir)


if __name__ == "__main__":
    main()
