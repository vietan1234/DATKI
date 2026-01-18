# -*- coding: utf-8 -*-
"""
Run YOLOv8 detection on the prepared video and save to outputs/

Usage:
    python .\\scripts\\run_detect.py

Input:
    videos/uav0000009_03358_v.mp4

Output:
    outputs/baseline/ (Ultralytics output folder)
"""

from pathlib import Path
from ultralytics import YOLO


# ====== FIXED CONFIG (for project DATKI) ======
SOURCE_VIDEO = Path("videos/uav0000009_03358_v.mp4")
MODEL = "yolov8n.pt"          # pretrained
DEVICE = "0"                  # GPU 0; set "cpu" if needed
CONF = 0.25
IOU = 0.45

PROJECT_DIR = "outputs"
RUN_NAME = "baseline"         # baseline vs finetune later


def main():
    if not SOURCE_VIDEO.exists():
        raise SystemExit(f"Source video not found: {SOURCE_VIDEO}")

    model = YOLO(MODEL)

    results = model.predict(
        source=str(SOURCE_VIDEO),
        device=DEVICE,
        conf=CONF,
        iou=IOU,
        save=True,
        project=PROJECT_DIR,
        name=RUN_NAME,
        exist_ok=True,
        verbose=True,
    )

    save_dir = Path(results[0].save_dir)
    print("OK")
    print(f"  Source video : {SOURCE_VIDEO}")
    print(f"  Model        : {MODEL}")
    print(f"  Device       : {DEVICE}")
    print(f"  conf / iou   : {CONF} / {IOU}")
    print(f"  Saved to     : {save_dir}")


if __name__ == "__main__":
    main()
