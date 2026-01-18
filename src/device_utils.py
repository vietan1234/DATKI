# -*- coding: utf-8 -*-
"""
Device detection utilities for YOLOv8 dashboard.
Detects available CUDA GPUs and CPU devices.
"""

from typing import List, Tuple


def get_available_devices() -> List[Tuple[str, str]]:
    """
    Detect all available compute devices (GPU/CPU).
    
    Returns:
        List of tuples: (device_id, display_name)
        Example: [("0", "NVIDIA GeForce RTX 3050 Laptop GPU"), ("cpu", "CPU")]
    """
    devices = []
    
    try:
        import torch
        
        if torch.cuda.is_available():
            for i in range(torch.cuda.device_count()):
                name = torch.cuda.get_device_name(i)
                devices.append((str(i), f"GPU {i}: {name}"))
        
        # Always add CPU as fallback
        devices.append(("cpu", "CPU"))
        
    except ImportError:
        # If torch not available, just return CPU
        devices.append(("cpu", "CPU (torch not installed)"))
    
    return devices


def get_device_options_for_selectbox() -> List[str]:
    """
    Get device options formatted for Streamlit selectbox.
    
    Returns:
        List of display strings for dropdown.
    """
    devices = get_available_devices()
    return [display for _, display in devices]


def parse_device_from_selection(selection: str) -> str:
    """
    Parse device ID from selectbox display string.
    
    Args:
        selection: The display string from selectbox (e.g., "GPU 0: RTX 3050")
    
    Returns:
        Device ID for YOLO (e.g., "0" or "cpu")
    """
    if selection.startswith("GPU"):
        # Extract GPU number: "GPU 0: ..." -> "0"
        parts = selection.split(":")
        if parts:
            gpu_part = parts[0].replace("GPU", "").strip()
            return gpu_part
    return "cpu"


if __name__ == "__main__":
    # Test device detection
    print("Available devices:")
    for device_id, name in get_available_devices():
        print(f"  {device_id}: {name}")
    
    print("\nSelectbox options:")
    for opt in get_device_options_for_selectbox():
        print(f"  - {opt}")
