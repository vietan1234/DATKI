# -*- coding: utf-8 -*-
"""
Build metrics from detections.json

Usage:
    python scripts/build_metrics.py --run baseline

This script reads detections.json and generates:
- metrics.csv: Per-frame statistics
- summary.json: Aggregate statistics for the run

Output metrics.csv columns:
    frame_index, time_sec, total_detections, person, car, truck, bus, motorcycle, bicycle, avg_conf, min_conf, max_conf

Output summary.json:
{
    "run_name": "baseline",
    "total_frames": 1000,
    "total_detections": 5000,
    "avg_detections_per_frame": 5.0,
    "class_counts": {"person": 2000, "car": 3000, ...},
    "confidence": {"mean": 0.75, "median": 0.78, "min": 0.25, "max": 0.99, "std": 0.15},
    "fps": 30.0,
    "duration_sec": 33.33
}
"""

import argparse
import csv
import json
import statistics
import sys
from pathlib import Path
from typing import Any, Dict, List


def get_project_root() -> Path:
    """Get project root directory."""
    return Path(__file__).resolve().parents[1]


def load_detections(json_path: Path) -> Dict[str, Any]:
    """Load detections from JSON file."""
    with json_path.open("r", encoding="utf-8") as f:
        return json.load(f)


def build_metrics(data: Dict[str, Any], run_name: str) -> tuple:
    """
    Build metrics from detections data.
    
    Returns:
        (per_frame_metrics: List[Dict], summary: Dict)
    """
    frames = data.get("frames", [])
    fps = data.get("fps", 30.0)
    
    # Track all confidence values and class counts
    all_confs: List[float] = []
    class_counts: Dict[str, int] = {}
    per_frame_metrics: List[Dict[str, Any]] = []
    
    # Define traffic classes we track
    traffic_classes = ["person", "bicycle", "car", "motorcycle", "bus", "truck"]
    
    for frame in frames:
        frame_idx = frame.get("frame_index", 0)
        time_sec = frame.get("time_sec", 0.0)
        detections = frame.get("detections", [])
        
        # Count per class for this frame
        frame_class_counts = {cls: 0 for cls in traffic_classes}
        frame_confs: List[float] = []
        
        for det in detections:
            cls_name = det.get("class_name", "unknown")
            conf = det.get("conf", 0.0)
            
            all_confs.append(conf)
            frame_confs.append(conf)
            
            # Update class counts
            if cls_name in frame_class_counts:
                frame_class_counts[cls_name] += 1
            
            # Global class counts
            class_counts[cls_name] = class_counts.get(cls_name, 0) + 1
        
        # Frame metrics
        frame_metric = {
            "frame_index": frame_idx,
            "time_sec": round(time_sec, 3),
            "total_detections": len(detections),
            **frame_class_counts,
            "avg_conf": round(statistics.mean(frame_confs), 4) if frame_confs else 0.0,
            "min_conf": round(min(frame_confs), 4) if frame_confs else 0.0,
            "max_conf": round(max(frame_confs), 4) if frame_confs else 0.0,
        }
        per_frame_metrics.append(frame_metric)
    
    # Build summary
    total_frames = len(frames)
    total_detections = sum(m["total_detections"] for m in per_frame_metrics)
    duration_sec = total_frames / fps if fps > 0 else 0
    
    # Confidence statistics
    if all_confs:
        conf_stats = {
            "mean": round(statistics.mean(all_confs), 4),
            "median": round(statistics.median(all_confs), 4),
            "min": round(min(all_confs), 4),
            "max": round(max(all_confs), 4),
            "std": round(statistics.stdev(all_confs), 4) if len(all_confs) > 1 else 0.0,
        }
    else:
        conf_stats = {"mean": 0.0, "median": 0.0, "min": 0.0, "max": 0.0, "std": 0.0}
    
    summary = {
        "run_name": run_name,
        "video_source": data.get("video_source", ""),
        "model": data.get("model", ""),
        "total_frames": total_frames,
        "total_detections": total_detections,
        "avg_detections_per_frame": round(total_detections / total_frames, 2) if total_frames > 0 else 0.0,
        "class_counts": class_counts,
        "confidence": conf_stats,
        "fps": fps,
        "duration_sec": round(duration_sec, 2),
    }
    
    return per_frame_metrics, summary


def save_metrics_csv(metrics: List[Dict[str, Any]], output_path: Path):
    """Save per-frame metrics to CSV."""
    if not metrics:
        print("Warning: No metrics to save")
        return
    
    fieldnames = list(metrics[0].keys())
    
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(metrics)
    
    print(f"Saved: {output_path}")


def save_summary_json(summary: Dict[str, Any], output_path: Path):
    """Save summary to JSON."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    
    print(f"Saved: {output_path}")


def print_summary(summary: Dict[str, Any]):
    """Print summary to console."""
    print("\n" + "=" * 50)
    print(f"Run: {summary['run_name']}")
    print("=" * 50)
    print(f"  Total frames     : {summary['total_frames']}")
    print(f"  Total detections : {summary['total_detections']}")
    print(f"  Avg per frame    : {summary['avg_detections_per_frame']:.2f}")
    print(f"  Duration         : {summary['duration_sec']:.2f}s @ {summary['fps']:.1f} FPS")
    print("\nClass distribution:")
    for cls, count in sorted(summary['class_counts'].items(), key=lambda x: -x[1]):
        pct = 100 * count / summary['total_detections'] if summary['total_detections'] > 0 else 0
        print(f"  {cls:12s}: {count:6d} ({pct:5.1f}%)")
    print("\nConfidence statistics:")
    conf = summary['confidence']
    print(f"  Mean   : {conf['mean']:.4f}")
    print(f"  Median : {conf['median']:.4f}")
    print(f"  Std    : {conf['std']:.4f}")
    print(f"  Range  : [{conf['min']:.4f}, {conf['max']:.4f}]")
    print("=" * 50)


def main():
    parser = argparse.ArgumentParser(description="Build metrics from detections.json")
    parser.add_argument("--run", required=True, help="Run name (e.g., baseline, finetune)")
    parser.add_argument("--input", default=None, help="Input detections.json path (auto-detect if not specified)")
    args = parser.parse_args()
    
    root = get_project_root()
    run_dir = root / "outputs" / args.run
    
    # Find detections.json
    if args.input:
        json_path = Path(args.input)
        if not json_path.is_absolute():
            json_path = root / json_path
    else:
        json_path = run_dir / "detections.json"
    
    if not json_path.exists():
        print(f"Error: detections.json not found: {json_path}")
        print(f"Run export_detections.py first to generate it.")
        return 1
    
    print(f"Loading: {json_path}")
    data = load_detections(json_path)
    
    print("Building metrics...")
    per_frame_metrics, summary = build_metrics(data, args.run)
    
    # Save outputs
    save_metrics_csv(per_frame_metrics, run_dir / "metrics.csv")
    save_summary_json(summary, run_dir / "summary.json")
    
    # Print summary
    print_summary(summary)
    
    return 0


if __name__ == "__main__":
    sys.exit(main())
