"""
Checkpoint utilities for saving and loading training state
"""
import time
from pathlib import Path
from typing import Tuple

import torch
import torch.nn as nn


def save_checkpoint(
    path: Path,
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    scheduler: torch.optim.lr_scheduler._LRScheduler,
    scaler: torch.amp.GradScaler,
    epoch: int,
    best_val: float,
    patience_counter: int,
    config_dict: dict = None,
) -> None:
    """
    Save a training checkpoint.
    
    Args:
        path: Path to save checkpoint
        model: Model to save
        optimizer: Optimizer state
        scheduler: Scheduler state
        scaler: GradScaler state
        epoch: Current epoch number
        best_val: Best validation metric so far
        patience_counter: Early stopping patience counter
        config_dict: Optional config dictionary to save
    """
    ckpt = {
        "epoch": int(epoch),
        "best_val": float(best_val),
        "patience_counter": int(patience_counter),
        "model": model.state_dict(),
        "optimizer": optimizer.state_dict(),
        "scheduler": scheduler.state_dict(),
        "scaler": scaler.state_dict(),
        "time": time.time(),
    }
    
    if config_dict is not None:
        ckpt["config"] = config_dict
    
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(ckpt, str(path))


def load_checkpoint(
    path: Path,
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    scheduler: torch.optim.lr_scheduler._LRScheduler,
    scaler: torch.amp.GradScaler,
    device: torch.device,
) -> Tuple[int, float, int]:
    """
    Load a training checkpoint.
    
    Args:
        path: Path to checkpoint
        model: Model to load state into
        optimizer: Optimizer to load state into
        scheduler: Scheduler to load state into
        scaler: GradScaler to load state into
        device: Device to map checkpoint to
        
    Returns:
        Tuple of (epoch, best_val, patience_counter)
    """
    ckpt = torch.load(str(path), map_location=device)
    model.load_state_dict(ckpt["model"])
    optimizer.load_state_dict(ckpt["optimizer"])
    scheduler.load_state_dict(ckpt["scheduler"])
    scaler.load_state_dict(ckpt["scaler"])
    
    epoch = int(ckpt.get("epoch", 0))
    best_val = float(ckpt.get("best_val", float("inf")))
    patience_counter = int(ckpt.get("patience_counter", 0))
    
    return epoch, best_val, patience_counter
