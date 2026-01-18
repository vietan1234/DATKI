from __future__ import annotations

import sys
import time
from collections import deque
from datetime import datetime
from pathlib import Path
from typing import Deque, Union


def get_repo_root() -> Path:
    return Path(__file__).resolve().parents[1]


def safe_print_error(msg: str) -> None:
    print(msg, file=sys.stderr)


def load_yaml(path: Path) -> dict:
    if not path.exists():
        safe_print_error(f"Warning: config file not found: {path}")
        return {}
    try:
        import yaml
    except Exception as exc:
        safe_print_error(f"Warning: pyyaml is not available: {exc}")
        return {}
    try:
        with path.open("r", encoding="utf-8") as f:
            data = yaml.safe_load(f)
        return data if isinstance(data, dict) else {}
    except Exception as exc:
        safe_print_error(f"Warning: failed to read YAML: {path}: {exc}")
        return {}


def resolve_path(root: Path, p: Union[str, Path]) -> Path:
    path = Path(p)
    return path if path.is_absolute() else (root / path)


def ensure_dir(path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True)


def now_ts() -> str:
    return datetime.now().strftime("%Y%m%d_%H%M%S")


class FPSMeter:
    def __init__(self, window_sec: float = 1.0) -> None:
        self.window_sec = window_sec
        self.times: Deque[float] = deque()

    def update(self) -> float:
        now = time.time()
        self.times.append(now)
        while self.times and (now - self.times[0]) > self.window_sec:
            self.times.popleft()
        if len(self.times) <= 1:
            return 0.0
        span = self.times[-1] - self.times[0]
        if span <= 0:
            return 0.0
        return (len(self.times) - 1) / span
