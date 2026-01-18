# -*- coding: utf-8 -*-
"""
Convert VisDrone image sequence to video (MP4)

Usage (Windows):
    python .\\scripts\\tools\\visdrone_to_video.py

Input:
    data/visdrone/VID/VisDrone2019-VID-test-dev/sequences/uav0000009_03358_v/

Output:
    videos/uav0000009_03358_v.mp4
"""

import cv2
from pathlib import Path


# ====== FIXED PATHS (for project DATKI) ======
FRAMES_DIR = Path(
    "data/visdrone/VID/VisDrone2019-VID-test-dev/sequences/uav0000370_00001_v"
)
OUTPUT_VIDEO = Path("videos/uav0000370_00001_v.mp4")
FPS = 30


def main():
    if not FRAMES_DIR.exists():
        raise SystemExit(f"Frames folder not found: {FRAMES_DIR}")

    images = sorted(FRAMES_DIR.glob("*.jpg"))
    if not images:
        raise SystemExit(f"No JPG images found in {FRAMES_DIR}")

    first = cv2.imread(str(images[0]))
    if first is None:
        raise SystemExit(f"Cannot read image: {images[0]}")

    h, w = first.shape[:2]
    OUTPUT_VIDEO.parent.mkdir(parents=True, exist_ok=True)

    writer = cv2.VideoWriter(
        str(OUTPUT_VIDEO),
        cv2.VideoWriter_fourcc(*"mp4v"),
        FPS,
        (w, h),
    )

    for img_path in images:
        frame = cv2.imread(str(img_path))
        if frame is None:
            raise SystemExit(f"Cannot read image: {img_path}")
        writer.write(frame)

    writer.release()

    print("OK")
    print(f"  Frames folder : {FRAMES_DIR}")
    print(f"  Output video  : {OUTPUT_VIDEO}")
    print(f"  Frames count  : {len(images)}")
    print(f"  Resolution   : {w}x{h}")
    print(f"  FPS          : {FPS}")


if __name__ == "__main__":
    main()
