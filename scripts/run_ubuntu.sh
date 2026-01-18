#!/usr/bin/env bash
set -e

VIDEO="${1:-videos/demo.mp4}"
MODEL="${2:-weights/yolov8n.pt}"
DEVICE="${3:-auto}"
CONF="${4:-0.25}"
IOU="${5:-0.45}"

if [ -f ".venv/bin/activate" ]; then
  source .venv/bin/activate
fi

python3 src/run_detect.py --source "$VIDEO" --model "$MODEL" --device "$DEVICE" --conf "$CONF" --iou "$IOU"
