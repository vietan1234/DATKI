param(
  [string]$Video = "videos/demo.mp4",
  [string]$Model = "weights/yolov8n.pt",
  [string]$Device = "auto",
  [double]$Conf = 0.25,
  [double]$Iou = 0.45
)

if (Test-Path ".\\.venv\\Scripts\\Activate.ps1") {
  . .\\.venv\\Scripts\\Activate.ps1
}

python src/run_detect.py --source $Video --model $Model --device $Device --conf $Conf --iou $Iou
