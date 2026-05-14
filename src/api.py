import os
import io
import time
import numpy as np
from PIL import Image
from fastapi import FastAPI, File, UploadFile
from fastapi.responses import JSONResponse
from typing import List
from ultralytics import YOLO

app = FastAPI(title="VisionGuard PCB Defect API", version="1.0.0")

# Global model instance
model = None

@app.on_event("startup")
def load_model():
    global model
    base_path = "./model_assets/pcb_defect_model/weights"
    trt_path = f"{base_path}/best.engine"
    pt_path = f"{base_path}/best.pt"

    # Prefer TensorRT, fallback to PyTorch
    if os.path.exists(trt_path):
        print(f"Loading TensorRT model from {trt_path}")
        try:
            model = YOLO(trt_path)
            # Warmup
            model(np.zeros((640, 640, 3), dtype=np.uint8), verbose=False)
        except Exception as e:
            print(f"Failed to load TensorRT model: {e}")
            if os.path.exists(pt_path):
                print(f"Falling back to PyTorch model: {pt_path}")
                model = YOLO(pt_path)
    elif os.path.exists(pt_path):
        print(f"Loading PyTorch model from {pt_path}")
        model = YOLO(pt_path)
    else:
        print("WARNING: No trained model found. Inference will fail.")

@app.post("/predict")
async def predict_batch(files: List[UploadFile] = File(...)):
    if model is None:
        return JSONResponse(status_code=500, content={"error": "Model not loaded on server."})
    
    images = []
    original_sizes = []
    
    try:
        # Read and preprocess all uploaded images
        for file in files:
            contents = await file.read()
            image = Image.open(io.BytesIO(contents)).convert("RGB")
            original_sizes.append(image.size)
            # Convert PIL image to numpy array for ultralytics
            images.append(np.array(image))
            
        if not images:
            return JSONResponse(status_code=400, content={"error": "No images provided."})

        start_time = time.time()
        
        # Batched inference
        results = model(images)
        
        inference_time = (time.time() - start_time) * 1000
        
        response_data = []
        for i, result in enumerate(results):
            # Extract bounding boxes, confidence, and class IDs
            boxes = result.boxes.xyxy.cpu().numpy().tolist() # [xmin, ymin, xmax, ymax]
            confs = result.boxes.conf.cpu().numpy().tolist()
            classes = result.boxes.cls.cpu().numpy().tolist()
            
            # Map class IDs to names
            class_names = [model.names[int(cls_id)] for cls_id in classes]
            
            detections = []
            for box, conf, cls_name in zip(boxes, confs, class_names):
                detections.append({
                    "box": box,
                    "confidence": conf,
                    "class": cls_name
                })
            
            response_data.append({
                "filename": files[i].filename,
                "original_size": {"width": original_sizes[i][0], "height": original_sizes[i][1]},
                "detections": detections
            })
            
        return {
            "inference_time_ms": inference_time,
            "batch_size": len(images),
            "results": response_data
        }
        
    except Exception as e:
        return JSONResponse(status_code=500, content={"error": str(e)})

@app.get("/health")
def health_check():
    return {"status": "ok", "model_loaded": model is not None}
