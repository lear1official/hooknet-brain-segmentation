"""
Data utilities for HookNet training
"""
import json
import random
import shutil
from pathlib import Path
from typing import List, Optional, Tuple

import nibabel as nib
import numpy as np


def strip_known_suffix(name: str) -> str:
    """
    Convert filename to a unified stem by stripping known scale suffixes.
    
    Args:
        name: Filename to process
        
    Returns:
        Stem without scale suffixes
    """
    known = [
        "_x1.nii.gz",
        "_x2.nii.gz",
        "_x4.nii.gz",
        "_x1_x2.nii.gz",
        "_x1_x4.nii.gz",
        ".nii.gz",
    ]
    for suf in known:
        if name.endswith(suf):
            return name[: -len(suf)]
    # fallback
    if name.endswith(".gz"):
        return name.split(".")[0]
    return Path(name).stem


def find_file_smart(root: Path, subdir: str, stem: str, candidates: List[str]) -> Optional[Path]:
    """
    Try multiple filename suffixes under root/subdir.
    
    Args:
        root: Root directory
        subdir: Subdirectory (e.g., 'images' or 'labels')
        stem: File stem
        candidates: List of possible suffixes to try
        
    Returns:
        First existing path, or None if not found
    """
    base = root / subdir
    for suffix in candidates:
        cand = base / f"{stem}{suffix}"
        if cand.exists():
            return cand
    return None


def load_nifti_float2d(path: Path) -> np.ndarray:
    """
    Load a NIfTI file as a 2D float32 array.
    
    Args:
        path: Path to NIfTI file
        
    Returns:
        2D numpy array
    """
    img = nib.load(str(path))
    arr = np.asanyarray(img.dataobj).squeeze()
    if arr.ndim != 2:
        # Allow a common "H,W,1" case
        if arr.ndim == 3 and arr.shape[-1] == 1:
            arr = arr[..., 0]
        else:
            raise RuntimeError(f"Expected 2D array. Got {arr.shape} from {path}")
    return arr.astype(np.float32)


def scan_valid_stems_all_scales(x1_root: Path, x2_root: Path, x4_root: Path) -> List[str]:
    """
    Scan x1/images for NIfTI files, then keep only stems that have
    all required images and labels at x1/x2/x4.
    
    Args:
        x1_root: Path to x1 scale data
        x2_root: Path to x2 scale data
        x4_root: Path to x4 scale data
        
    Returns:
        List of valid file stems
    """
    x1_img_pats = ["_x1.nii.gz", ".nii.gz"]
    x2_img_pats = ["_x2.nii.gz", "_x1_x2.nii.gz"]
    x4_img_pats = ["_x4.nii.gz", "_x1_x4.nii.gz"]

    x1_lbl_pats = ["_seg_x1.nii.gz", "_seg.nii.gz"]
    x2_lbl_pats = ["_seg_x2.nii.gz", "_seg_x1_x2.nii.gz"]
    x4_lbl_pats = ["_seg_x4.nii.gz", "_seg_x1_x4.nii.gz"]

    src_files = sorted((x1_root / "images").glob("*.nii.gz"))
    if not src_files:
        raise RuntimeError(f"No .nii.gz files found under: {x1_root / 'images'}")

    valid: List[str] = []
    missing: List[Tuple[str, str]] = []

    for p in src_files:
        stem = strip_known_suffix(p.name)

        # Check images at all scales
        if not find_file_smart(x1_root, "images", stem, x1_img_pats):
            missing.append((stem, "x1 image"))
            continue
        if not find_file_smart(x2_root, "images", stem, x2_img_pats):
            missing.append((stem, "x2 image"))
            continue
        if not find_file_smart(x4_root, "images", stem, x4_img_pats):
            missing.append((stem, "x4 image"))
            continue

        # Check labels at all scales
        if not find_file_smart(x1_root, "labels", stem, x1_lbl_pats):
            missing.append((stem, "x1 label"))
            continue
        if not find_file_smart(x2_root, "labels", stem, x2_lbl_pats):
            missing.append((stem, "x2 label"))
            continue
        if not find_file_smart(x4_root, "labels", stem, x4_lbl_pats):
            missing.append((stem, "x4 label"))
            continue

        valid.append(stem)

    if not valid:
        raise RuntimeError("No valid samples found. Check folder structure and filename patterns.")

    if missing:
        print(f"Found {len(valid)} valid stems. Skipped {len(missing)} stems due to missing files.")
        for s, what in missing[:10]:
            print(f"  Skipped: {s} ({what} missing)")
        if len(missing) > 10:
            print("  ...")

    return valid


def get_data_splits(all_stems: List[str], save_path: Path, seed: int = 42) -> Tuple[List[str], List[str], List[str]]:
    """
    Fixed split logic: load from JSON if exists, else create new split.
    
    Args:
        all_stems: All available file stems
        save_path: Path to splits.json
        seed: Random seed for reproducibility
        
    Returns:
        Tuple of (train_stems, val_stems, test_stems)
    """
    all_set = set(all_stems)

    if save_path.exists():
        with open(save_path, "r") as f:
            splits = json.load(f)
        train = [s for s in splits.get("train", []) if s in all_set]
        val = [s for s in splits.get("val", []) if s in all_set]
        test = [s for s in splits.get("test", []) if s in all_set]

        used = set(train) | set(val) | set(test)
        dropped = (set(splits.get("train", [])) | set(splits.get("val", [])) | set(splits.get("test", []))) - all_set
        new = all_set - used

        if dropped:
            print(f"Split file contained {len(dropped)} stems not present anymore; they were dropped.")
        if new:
            print(f"Dataset has {len(new)} new stems not present in splits.json; they will be ignored to keep split fixed.")

        if not train or not val:
            raise RuntimeError("Loaded splits result in empty train/val after filtering. Delete splits.json to regenerate.")

        return train, val, test

    # Create new splits
    rng = random.Random(seed)
    all_sorted = sorted(all_stems)
    rng.shuffle(all_sorted)

    n = len(all_sorted)
    n_train = int(0.70 * n)
    n_val = int(0.15 * n)

    train = all_sorted[:n_train]
    val = all_sorted[n_train : n_train + n_val]
    test = all_sorted[n_train + n_val :]

    with open(save_path, "w") as f:
        json.dump({"train": train, "val": val, "test": test}, f, indent=2)

    return train, val, test


def cache_data_to_local_ssd(
    x1_src: Path, x2_src: Path, x4_src: Path,
    x1_dst: Path, x2_dst: Path, x4_dst: Path,
    use_cache: bool = True
) -> Tuple[Path, Path, Path]:
    """
    Copy dataset folders from Drive to local SSD (Colab /content) for faster I/O.
    
    Args:
        x1_src, x2_src, x4_src: Source paths
        x1_dst, x2_dst, x4_dst: Destination paths
        use_cache: Whether to use caching
        
    Returns:
        Tuple of (x1_path, x2_path, x4_path) to use
    """
    if not use_cache:
        return x1_src, x2_src, x4_src

    def _copytree(src: Path, dst: Path) -> None:
        if not src.exists():
            raise FileNotFoundError(f"Source dataset folder not found: {src}")
        dst.parent.mkdir(parents=True, exist_ok=True)
        if dst.exists() and any(dst.rglob("*.nii.gz")):
            return
        shutil.copytree(src, dst, dirs_exist_ok=True)

    _copytree(x1_src, x1_dst)
    _copytree(x2_src, x2_dst)
    _copytree(x4_src, x4_dst)
    
    return x1_dst, x2_dst, x4_dst
