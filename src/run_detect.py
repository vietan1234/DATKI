from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Dict, Optional

from utils import FPSMeter, ensure_dir, get_repo_root, load_yaml, resolve_path, safe_print_error


DEFAULT_CONFIG: Dict[str, Any] = {
    "video_source": "videos/demo.mp4",
    "model_path": "weights/yolov8n.pt",
    "device": "auto",
    "conf_thres": 0.25,
    "iou_thres": 0.45,
    "imgsz": 640,
    "show": True,
    "save_video": False,
    "save_json": False,
    "output_video": "outputs/videos/detect_out.mp4",
    "output_json": "outputs/logs/detect_out.json",
    "classes": ["person", "bicycle", "car", "motorbike", "bus", "truck"],
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="UAV traffic object detection demo.")
    parser.add_argument("--config", default="configs/config.yaml", help="Path to YAML config.")
    parser.add_argument("--source", default=None, help="Video path or camera index.")
    parser.add_argument("--model", default=None, help="Model path or model name.")
    parser.add_argument("--device", default=None, help="auto|cpu|cuda|0|1")
    parser.add_argument("--conf", type=float, default=None, help="Confidence threshold.")
    parser.add_argument("--iou", type=float, default=None, help="IoU threshold.")
    parser.add_argument("--imgsz", type=int, default=None, help="Inference image size.")
    show_group = parser.add_mutually_exclusive_group()
    show_group.add_argument("--show", dest="show", action="store_true", help="Show video window.")
    show_group.add_argument(
        "--no-show", dest="show", action="store_false", help="Disable video window."
    )
    show_group.set_defaults(show=None)
    parser.add_argument(
        "--save-video",
        nargs="?",
        const="__AUTO__",
        default=None,
        help="Enable video saving (optional path).",
    )
    parser.add_argument(
        "--save-json",
        nargs="?",
        const="__AUTO__",
        default=None,
        help="Enable JSON logging (optional path).",
    )
    parser.add_argument(
        "--max-frames",
        type=int,
        default=0,
        help="Max frames to process (0 = all).",
    )
    return parser.parse_args()


def get_class_name(names: Any, cls_id: int) -> str:
    try:
        if isinstance(names, dict):
            return names.get(cls_id, str(cls_id))
        return names[int(cls_id)]
    except Exception:
        return str(cls_id)


def resolve_video_source(root: Path, source_value: str) -> Optional[object]:
    source_path = resolve_path(root, source_value)
    if source_path.exists():
        return str(source_path)
    if source_value.isdigit():
        return int(source_value)
    return None


def main() -> int:
    args = parse_args()
    root = get_repo_root()

    config_path = resolve_path(root, args.config)
    cfg = DEFAULT_CONFIG.copy()
    cfg.update(load_yaml(config_path))

    if args.source:
        cfg["video_source"] = args.source
    if args.model:
        cfg["model_path"] = args.model
    if args.device:
        cfg["device"] = args.device
    if args.conf is not None:
        cfg["conf_thres"] = float(args.conf)
    if args.iou is not None:
        cfg["iou_thres"] = float(args.iou)
    if args.imgsz is not None:
        cfg["imgsz"] = int(args.imgsz)
    if args.show is not None:
        cfg["show"] = bool(args.show)

    save_video = bool(cfg.get("save_video", False))
    output_video = str(cfg.get("output_video", DEFAULT_CONFIG["output_video"]))
    if args.save_video is not None:
        save_video = True
        if args.save_video != "__AUTO__":
            output_video = args.save_video

    save_json = bool(cfg.get("save_json", False))
    output_json = str(cfg.get("output_json", DEFAULT_CONFIG["output_json"]))
    if args.save_json is not None:
        save_json = True
        if args.save_json != "__AUTO__":
            output_json = args.save_json

    source_value = str(cfg.get("video_source", DEFAULT_CONFIG["video_source"]))
    cap_source = resolve_video_source(root, source_value)
    if cap_source is None:
        safe_print_error(f"Error: video source not found: {source_value}")
        return 1

    model_value = str(cfg.get("model_path", DEFAULT_CONFIG["model_path"]))
    model_path = resolve_path(root, model_value)
    if model_path.exists():
        model_arg = str(model_path)
    elif Path(model_value).name == model_value and model_value.endswith(".pt"):
        model_arg = model_value
    else:
        safe_print_error(
            "Error: model path not found. Provide a valid path or a model name like 'yolov8n.pt'."
        )
        return 1

    device_value = cfg.get("device", "auto")
    if isinstance(device_value, str) and device_value.lower() == "auto":
        device_value = None

    try:
        import cv2
    except Exception as exc:
        safe_print_error(f"Error: opencv-python is not installed: {exc}")
        return 1

    try:
        from ultralytics import YOLO
    except Exception as exc:
        safe_print_error(f"Error: ultralytics is not installed: {exc}")
        return 1

    try:
        model = YOLO(model_arg)
    except Exception as exc:
        safe_print_error(f"Error: failed to load model '{model_arg}': {exc}")
        return 1

    cap = cv2.VideoCapture(cap_source)
    if not cap.isOpened():
        safe_print_error("Error: cannot open video source. Check path/codec or camera index.")
        return 1

    fps = cap.get(cv2.CAP_PROP_FPS)
    if not fps or fps <= 0 or fps != fps:
        fps = 25.0

    fps_meter = FPSMeter()
    frame_logs = []
    writer = None
    show = bool(cfg.get("show", True))
    max_frames = int(args.max_frames or 0)

    try:
        frame_index = 0
        while True:
            ret, frame = cap.read()
            if not ret:
                break

            if save_video and writer is None:
                height, width = frame.shape[:2]
                out_path = resolve_path(root, output_video)
                ensure_dir(out_path.parent)
                fourcc = cv2.VideoWriter_fourcc(*"mp4v")
                writer = cv2.VideoWriter(str(out_path), fourcc, fps, (width, height))
                if not writer.isOpened():
                    safe_print_error(f"Error: cannot open video writer: {out_path}")
                    return 1

            results = model.predict(
                source=frame,
                conf=float(cfg.get("conf_thres", 0.25)),
                iou=float(cfg.get("iou_thres", 0.45)),
                imgsz=int(cfg.get("imgsz", 640)),
                device=device_value,
                verbose=False,
            )
            r = results[0]
            annotated = r.plot()

            fps_value = fps_meter.update()
            cv2.putText(
                annotated,
                f"FPS: {fps_value:.1f}",
                (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.8,
                (0, 255, 0),
                2,
                cv2.LINE_AA,
            )

            if save_json:
                detections = []
                boxes = r.boxes
                if boxes is not None and len(boxes) > 0:
                    xyxy_list = boxes.xyxy.tolist()
                    cls_list = boxes.cls.tolist()
                    conf_list = boxes.conf.tolist()
                    for i in range(len(xyxy_list)):
                        cls_id = int(cls_list[i])
                        detections.append(
                            {
                                "class_id": cls_id,
                                "class_name": get_class_name(r.names, cls_id),
                                "conf": float(conf_list[i]),
                                "bbox_xyxy": [float(v) for v in xyxy_list[i]],
                            }
                        )
                frame_logs.append(
                    {
                        "frame_index": frame_index,
                        "time_sec": frame_index / fps,
                        "detections": detections,
                    }
                )

            if save_video and writer is not None:
                writer.write(annotated)

            if show:
                cv2.imshow("Detection", annotated)
                key = cv2.waitKey(1) & 0xFF
                if key == 27:
                    break

            frame_index += 1
            if max_frames > 0 and frame_index >= max_frames:
                break
    finally:
        cap.release()
        if writer is not None:
            writer.release()
        if show:
            cv2.destroyAllWindows()

    if save_json:
        out_json = resolve_path(root, output_json)
        ensure_dir(out_json.parent)
        payload = {
            "video_source": source_value,
            "fps": fps,
            "frames": frame_logs,
        }
        with out_json.open("w", encoding="utf-8") as f:
            json.dump(payload, f, ensure_ascii=False, indent=2)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
