# Đồ án 1: Phát hiện & Theo dõi đối tượng giao thông từ UAV (UAV-based Traffic Object Detection & Tracking)

## Overview
This repository provides a clean, runnable starter project for UAV-based traffic object detection and tracking.
It includes a YOLOv8 detection demo and a lightweight IoU tracking pipeline that can be upgraded later.
No datasets or weights are included; add your own files in `videos/` and `weights/`.

## Repository structure
- `configs/`: configuration files (YAML)
- `data/`: placeholder (ignored by git)
- `docs/`: reports and notes
- `outputs/`: generated results (`logs/`, `videos/`)
- `scripts/`: setup and run helpers
- `src/`: source code
- `videos/`: input videos (e.g., `demo.mp4`)
- `weights/`: model weights (e.g., `yolov8n.pt`)

## Setup

### Windows (PowerShell)
```powershell
.\scripts\setup_win.ps1
```

### Ubuntu
```bash
bash scripts/setup_ubuntu.sh
```

### Install PyTorch (required separately)
CPU:
```bash
pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
```

CUDA (example):
```bash
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121
```

## Run detection demo
```bash
python src/run_detect.py --source videos/demo.mp4 --model weights/yolov8n.pt
```

Check CLI options:
```bash
python src/run_detect.py --help
```

## Run tracking demo (IoU tracker)
```bash
python src/run_track.py --source videos/demo.mp4 --model weights/yolov8n.pt --tracker iou
```

## Outputs
- Videos: `outputs/videos/`
- Logs: `outputs/logs/`

## Troubleshooting
- If CUDA available is False, install the correct torch build and update the NVIDIA driver.
- If a video cannot open, check the path and codec availability.
