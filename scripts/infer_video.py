import os
import sys
import argparse
from collections import deque
import numpy as np
import cv2
from PIL import Image, ImageDraw
from ultralytics import YOLO

def generate_sample_video(output_path="sample_pcb_video.mp4", duration_sec=5, fps=30):
    """
    Generates a synthetic PCB video clip for testing video inference pipeline.
    """
    print(f"Generating synthetic sample video clip: {output_path} ({duration_sec}s @ {fps}fps)...")
    width, height = 640, 640
    total_frames = duration_sec * fps
    
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    out = cv2.VideoWriter(output_path, fourcc, fps, (width, height))
    
    for i in range(total_frames):
        # Create base green PCB image
        img = Image.new('RGB', (width, height), color=(34, 110, 56))
        draw = ImageDraw.Draw(img)
        
        # Static copper traces
        for y in range(80, height, 100):
            draw.line([(20, y), (width - 20, y)], fill=(212, 160, 23), width=10)
            
        # Moving defect (simulating PCB moving along conveyor belt)
        cx = int((i * 4) % width)
        cy = int(280 + np.sin(i * 0.1) * 40)
        bw, bh = 50, 50
        
        # Missing hole defect (grey circle)
        draw.ellipse([cx - bw//2, cy - bh//2, cx + bw//2, cy + bh//2], fill=(200, 200, 200))
        
        # Convert PIL to OpenCV BGR
        frame = cv2.cvtColor(np.array(img), cv2.COLOR_RGB2BGR)
        out.write(frame)
        
    out.release()
    print(f"Sample video created at {output_path}")
    return output_path


def compute_iou(box1, box2):
    """Computes IoU between two boxes [x1, y1, x2, y2]."""
    x1 = max(box1[0], box2[0])
    y1 = max(box1[1], box2[1])
    x2 = min(box1[2], box2[2])
    y2 = min(box1[3], box2[3])
    
    inter_area = max(0, x2 - x1) * max(0, y2 - y1)
    box1_area = (box1[2] - box1[0]) * (box1[3] - box1[1])
    box2_area = (box2[2] - box2[0]) * (box2[3] - box2[1])
    
    union_area = box1_area + box2_area - inter_area
    if union_area == 0:
        return 0.0
    return inter_area / union_area


class TemporalBoxSmoother:
    """Applies moving average temporal smoothing to detected bounding boxes over N frames."""
    def __init__(self, window_size=5, iou_thresh=0.3):
        self.window_size = window_size
        self.iou_thresh = iou_thresh
        self.history = deque(maxlen=window_size) # stores lists of detections

    def smooth(self, current_detections):
        """
        current_detections: list of dicts {'cls': str, 'box': [x1, y1, x2, y2], 'conf': float}
        """
        self.history.append(current_detections)
        
        if len(self.history) == 1:
            return current_detections

        smoothed_detections = []
        for det in current_detections:
            cls_name = det['cls']
            box = det['box']
            conf = det['conf']
            
            # Find matching boxes in history
            matching_boxes = [box]
            for past_frame in list(self.history)[:-1]:
                best_match = None
                best_iou = 0.0
                for past_det in past_frame:
                    if past_det['cls'] == cls_name:
                        iou = compute_iou(box, past_det['box'])
                        if iou > best_iou and iou >= self.iou_thresh:
                            best_iou = iou
                            best_match = past_det['box']
                if best_match is not None:
                    matching_boxes.append(best_match)
                    
            # Compute average box coordinates
            avg_box = np.mean(matching_boxes, axis=0).tolist()
            smoothed_detections.append({
                'cls': cls_name,
                'box': avg_box,
                'conf': conf
            })
            
        return smoothed_detections


def main():
    parser = argparse.ArgumentParser(description="VisionGuard Video Inference with Temporal Box Smoothing")
    parser.add_argument("--input_video", type=str, default="", help="Path to input video clip")
    parser.add_argument("--output_video", type=str, default="./results/annotated_output.mp4", help="Path to output video clip")
    parser.add_argument("--model", type=str, default="./model_assets/pcb_defect_model/weights/best.pt", help="Path to model weights")
    parser.add_argument("--smooth_frames", type=int, default=5, help="Number of frames for temporal smoothing window")
    parser.add_argument("--conf", type=float, default=0.25, help="Confidence threshold")
    args = parser.parse_args()

    input_path = args.input_video
    if not input_path or not os.path.exists(input_path):
        print(f"Input video '{input_path}' not specified or not found.")
        input_path = generate_sample_video("sample_pcb_video.mp4")

    if not os.path.exists(args.model):
        print(f"ERROR: Model weights not found at {args.model}. Run training first.", file=sys.stderr)
        sys.exit(1)

    os.makedirs(os.path.dirname(os.path.abspath(args.output_video)), exist_ok=True)

    print(f"Loading model from {args.model}...")
    model = YOLO(args.model)

    cap = cv2.VideoCapture(input_path)
    if not cap.isOpened():
        print(f"ERROR: Could not open video file {input_path}", file=sys.stderr)
        sys.exit(1)

    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    print(f"Processing video: {input_path} ({width}x{height} @ {fps:.1f} fps, {total_frames} frames)")
    print(f"Temporal box smoothing window: {args.smooth_frames} frames")

    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    out = cv2.VideoWriter(args.output_video, fourcc, fps, (width, height))

    smoother = TemporalBoxSmoother(window_size=args.smooth_frames)
    frame_idx = 0

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        frame_idx += 1
        # Run detection
        results = model(frame, conf=args.conf, verbose=False)[0]
        
        raw_detections = []
        for box_data in results.boxes:
            coords = box_data.xyxy.cpu().numpy()[0].tolist()
            conf = float(box_data.conf.cpu().numpy()[0])
            cls_id = int(box_data.cls.cpu().numpy()[0])
            cls_name = model.names[cls_id]
            raw_detections.append({
                'cls': cls_name,
                'box': coords,
                'conf': conf
            })

        # Apply temporal smoothing
        smoothed_detections = smoother.smooth(raw_detections)

        # Draw annotated frame
        annotated_frame = frame.copy()
        for det in smoothed_detections:
            x1, y1, x2, y2 = [int(v) for v in det['box']]
            cls_name = det['cls']
            conf = det['conf']

            # Draw bounding box
            cv2.rectangle(annotated_frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
            label = f"{cls_name} {conf:.2f}"
            
            # Label background & text
            (w, h), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
            cv2.rectangle(annotated_frame, (x1, y1 - 20), (x1 + w, y1), (0, 255, 0), -1)
            cv2.putText(annotated_frame, label, (x1, y1 - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 1)

        # Overlay Info Banner
        banner_text = f"VisionGuard Video Inference | Frame: {frame_idx}/{total_frames} | Smooth Window: {args.smooth_frames}"
        cv2.rectangle(annotated_frame, (0, 0), (width, 30), (0, 0, 0), -1)
        cv2.putText(annotated_frame, banner_text, (10, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 1)

        out.write(annotated_frame)

    cap.release()
    out.release()
    print(f"Video inference completed successfully. Annotated output saved to {args.output_video}")


if __name__ == "__main__":
    main()
