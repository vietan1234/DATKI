# -*- coding: utf-8 -*-
"""
Export YOLOv8 detections to JSON format.

Usage:
    python scripts/export_detections.py --run baseline
    python scripts/export_detections.py --run baseline --source videos/uav0000009_03358_v.mp4

This script runs YOLOv8 inference on the source video and exports detections
to a structured JSON file for dashboard analysis.

Output format:
{
    "video_source": "...",
    "model": "...",
    "fps": 30.0,
    "total_frames": 1000,
    "frames": [
        {
            "frame_index": 0,
            "time_sec": 0.0,
            "detections": [
                {
                    "class_id": 0,
                    "class_name": "person",
                    "conf": 0.85,
                    "bbox_xyxy": [x1, y1, x2, y2]
                }
            ]
        }
    ]
}
"""

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict, List

# Add src to path for utils
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

try:
    import cv2
    from ultralytics import YOLO
except ImportError as e:
    print(f"Error: Missing dependency: {e}")
    print("Run: pip install ultralytics opencv-python")
    sys.exit(1)


# Default configuration
DEFAULT_MODEL = "yolov8n.pt"
DEFAULT_CONF = 0.25
DEFAULT_IOU = 0.45
DEFAULT_DEVICE = "0"  # GPU 0, use "cpu" if no GPU

# Classes we care about for traffic detection
TRAFFIC_CLASSES = {"person", "bicycle", "car", "motorcycle", "bus", "truck"}


def get_project_root() -> Path:
    """Get project root directory."""
    return Path(__file__).resolve().parents[1]


def find_source_video(run_name: str, videos_dir: Path) -> Path:
    """Find source video for a run. Tries outputs/<run>/ first, then videos/."""
    root = get_project_root()
    outputs_dir = root / "outputs" / run_name
    
    # Check if there's a video in outputs/<run>/
    if outputs_dir.exists():
        for ext in ["*.mp4", "*.avi"]:
            videos = list(outputs_dir.glob(ext))
            # Filter out slow versions for source
            videos = [v for v in videos if "_slow" not in v.stem]
            if videos:
                return videos[0]
    
    # Fallback to videos/ directory
    for ext in ["*.mp4", "*.avi"]:
        videos = list(videos_dir.glob(ext))
        if videos:
            return videos[0]
    
    return None


def get_class_name(names: Any, cls_id: int) -> str:
    """Get class name from model names dict."""
    try:
        if isinstance(names, dict):
            return names.get(cls_id, str(cls_id))
        return names[int(cls_id)]
    except Exception:
        return str(cls_id)


def run_inference(
    source: Path,
    model_path: str,
    conf: float,
    iou: float,
    device: str,
    output_json: Path,
    filter_classes: bool = True,
) -> Dict[str, Any]:
    """Run YOLOv8 inference and export detections to JSON."""
    
    print(f"Loading model: {model_path}")
    model = YOLO(model_path)
    
    print(f"Opening video: {source}")
    cap = cv2.VideoCapture(str(source))
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open video: {source}")
    
    fps = cap.get(cv2.CAP_PROP_FPS)
    if not fps or fps <= 0:
        fps = 30.0
    
    total_frames_est = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    
    print(f"Video FPS: {fps:.1f}, Estimated frames: {total_frames_est}")
    print(f"Running inference (conf={conf}, iou={iou}, device={device})...")
    
    frame_logs: List[Dict[str, Any]] = []
    frame_index = 0
    
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        
        # Run detection
        results = model.predict(
            source=frame,
            conf=conf,
            iou=iou,
            device=device,
            verbose=False,
        )
        
        r = results[0]
        detections: List[Dict[str, Any]] = []
        
        if r.boxes is not None and len(r.boxes) > 0:
            xyxy_list = r.boxes.xyxy.tolist()
            cls_list = r.boxes.cls.tolist()
            conf_list = r.boxes.conf.tolist()
            
            for i in range(len(xyxy_list)):
                cls_id = int(cls_list[i])
                cls_name = get_class_name(r.names, cls_id)
                
                # Filter to traffic classes if requested
                if filter_classes and cls_name not in TRAFFIC_CLASSES:
                    continue
                
                detections.append({
                    "class_id": cls_id,
                    "class_name": cls_name,
                    "conf": round(float(conf_list[i]), 4),
                    "bbox_xyxy": [round(float(v), 2) for v in xyxy_list[i]],
                })
        
        frame_logs.append({
            "frame_index": frame_index,
            "time_sec": round(frame_index / fps, 3),
            "detections": detections,
        })
        
        frame_index += 1
        
        # Progress indicator
        if frame_index % 100 == 0:
            print(f"  Processed {frame_index}/{total_frames_est} frames...")
    
    cap.release()
    
    # Build output payload
    payload = {
        "video_source": str(source),
        "model": model_path,
        "conf_threshold": conf,
        "iou_threshold": iou,
        "fps": fps,
        "total_frames": frame_index,
        "frames": frame_logs,
    }
    
    # Save JSON
    output_json.parent.mkdir(parents=True, exist_ok=True)
    with output_json.open("w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)
    
    print(f"\nDone! Processed {frame_index} frames.")
    print(f"Output: {output_json}")
    
    return payload


def main():
    parser = argparse.ArgumentParser(description="Export YOLOv8 detections to JSON")
    parser.add_argument("--run", required=True, help="Run name (e.g., baseline, finetune)")
    parser.add_argument("--source", default=None, help="Source video path (auto-detect if not specified)")
    parser.add_argument("--model", default=DEFAULT_MODEL, help="Model path or name")
    parser.add_argument("--conf", type=float, default=DEFAULT_CONF, help="Confidence threshold")
    parser.add_argument("--iou", type=float, default=DEFAULT_IOU, help="IoU threshold")
    parser.add_argument("--device", default=DEFAULT_DEVICE, help="Device (0, 1, cpu)")
    parser.add_argument("--no-filter", action="store_true", help="Don't filter to traffic classes")
    args = parser.parse_args()
    
    root = get_project_root()
    
    # Determine source video
    if args.source:
        source = Path(args.source)
        if not source.is_absolute():
            source = root / source
    else:
        source = find_source_video(args.run, root / "videos")
    
    if source is None or not source.exists():
        print(f"Error: Cannot find source video for run '{args.run}'")
        print(f"Specify with --source or place video in videos/ directory")
        return 1
    
    # Output path
    output_json = root / "outputs" / args.run / "detections.json"
    
    try:
        run_inference(
            source=source,
            model_path=args.model,
            conf=args.conf,
            iou=args.iou,
            device=args.device,
            output_json=output_json,
            filter_classes=not args.no_filter,
        )
        return 0
    except Exception as e:
        print(f"Error: {e}")
        return 1


if __name__ == "__main__":
    sys.exit(main())
