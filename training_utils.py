"""
Training utilities for HookNet
"""
import json
import os
import random
import sys
import subprocess
import time
from pathlib import Path
from typing import Optional

import numpy as np
import psutil
import torch


def ensure_package(pkg: str, import_name: Optional[str] = None) -> None:
    """
    Ensure a package is installed, install if missing.
    
    Args:
        pkg: Package name to install
        import_name: Name to import (if different from package name)
    """
    name = import_name or pkg
    try:
        __import__(name)
    except ImportError:
        subprocess.check_call([sys.executable, "-m", "pip", "install", pkg])


def maybe_mount_drive() -> None:
    """
    If running in Google Colab and /content/drive is not mounted, mount it.
    If not in Colab, silently do nothing.
    """
    if os.path.exists("/content") and not os.path.exists("/content/drive"):
        try:
            from google.colab import drive  # type: ignore
            drive.mount("/content/drive")
        except Exception:
            pass


def set_seed(seed: int) -> None:
    """
    Set random seeds for reproducibility.
    
    Args:
        seed: Random seed value
    """
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def seed_worker(worker_id: int) -> None:
    """
    Make DataLoader workers deterministic.
    
    Args:
        worker_id: Worker ID (provided by PyTorch)
    """
    worker_seed = torch.initial_seed() % 2**32
    np.random.seed(worker_seed)
    random.seed(worker_seed)


def print_ram_usage(prefix: str = "") -> None:
    """
    Print current RAM usage.
    
    Args:
        prefix: Optional prefix for the output message
    """
    mem = psutil.virtual_memory()
    used_gb = mem.used / 1e9
    total_gb = mem.total / 1e9
    if prefix:
        prefix = prefix.rstrip() + " "
    print(f"{prefix}RAM usage: {used_gb:.2f} GB / {total_gb:.2f} GB ({mem.percent}%)")


def append_jsonl(path: Path, record: dict) -> None:
    """
    Append a record to a JSONL file.
    
    Args:
        path: Path to JSONL file
        record: Dictionary to append
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a", encoding="utf-8") as f:
        f.write(json.dumps(record, ensure_ascii=False) + "\n")


def crop_like_2d(y: torch.Tensor, pred: torch.Tensor) -> torch.Tensor:
    """
    Crop a (B,H,W) label tensor to the spatial size of pred (B,C,h,w).
    
    Args:
        y: Label tensor (B, H, W)
        pred: Prediction tensor (B, C, h, w)
        
    Returns:
        Cropped label tensor
    """
    ph, pw = pred.shape[-2:]
    H, W = y.shape[-2:]
    sh = (H - ph) // 2
    sw = (W - pw) // 2
    return y[..., sh : sh + ph, sw : sw + pw]
