# -*- coding: utf-8 -*-
"""
Slow down the latest output video (keep FPS, duplicate frames)

Usage:
    python .\\scripts\\slow_one.py

Input:
    latest video under outputs/baseline/ (.avi or .mp4)

Output:
    same folder, new file: *_slowx<DUP>.<ext>
"""

import cv2
from pathlib import Path


# ====== FIXED CONFIG ======
RUN_DIR = Path("outputs/baseline")  # where run_detect.py saves videos
DUP = 4  # slow factor (3..6 recommended)


def find_latest_video(folder: Path) -> Path:
    # Support common output formats from Ultralytics/OpenCV
    videos = list(folder.rglob("*.avi")) + list(folder.rglob("*.mp4"))
    if not videos:
        raise SystemExit(f"No video (.avi/.mp4) found in: {folder}")
    videos.sort(key=lambda p: p.stat().st_mtime)
    return videos[-1]


def fourcc_for_suffix(suffix: str) -> int:
    # Use reasonable codecs per container
    s = suffix.lower()
    if s == ".avi":
        return cv2.VideoWriter_fourcc(*"XVID")
    # default mp4
    return cv2.VideoWriter_fourcc(*"mp4v")


def main():
    if not RUN_DIR.exists():
        raise SystemExit(f"Run folder not found: {RUN_DIR}")

    inp = find_latest_video(RUN_DIR)

    cap = cv2.VideoCapture(str(inp))
    if not cap.isOpened():
        raise SystemExit(f"Cannot open video: {inp}")

    fps = cap.get(cv2.CAP_PROP_FPS) or 30
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    # Keep the same container extension as input (.avi stays .avi, .mp4 stays .mp4)
    out = inp.with_name(inp.stem + f"_slowx{DUP}" + inp.suffix)

    vw = cv2.VideoWriter(
        str(out),
        fourcc_for_suffix(inp.suffix),
        float(fps),
        (w, h),
    )

    if not vw.isOpened():
        cap.release()
        raise SystemExit(f"Cannot create VideoWriter for: {out}")

    n = 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        for _ in range(DUP):
            vw.write(frame)
        n += 1

    cap.release()
    vw.release()

    print("OK")
    print(f"  Input   : {inp}")
    print(f"  Output  : {out}")
    print(f"  Frames  : {n}")
    print(f"  FPS     : {fps} (kept)")
    print(f"  Slow    : x{DUP} (frame duplication)")


if __name__ == "__main__":
    main()
