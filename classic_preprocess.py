"""
Per-image z-score whitening + brightness CLAHE preprocessing for
iroc_new_references and iroc_new_queries.

Order: z-score whiten each RGB channel independently (subtract that
channel's mean, divide by its std - simple standardization, no
cross-channel decorrelation/rotation like PCA whitening does), rescale to
0-255, then convert to LAB and run CLAHE on the L (brightness) channel
only, before recombining with the original A/B channels and converting
back to BGR.

Note: whitening stats (mean + std per channel) are computed PER IMAGE,
independently. That's simplest and keeps every image self-normalized, but
means the "meaning" of each channel's scale can drift slightly
image-to-image. If you need descriptors from these outputs to be directly
comparable across the whole reference set, consider computing shared
stats from a pooled sample of reference pixels instead - happy to extend
this to that if useful.

Usage:
  python zscore_whiten_clahe.py \
      --dir iroc_new_references \
      --out_dir iroc_new_references_processed

Install: pip install opencv-python numpy
"""

import argparse
import concurrent.futures
import os
from functools import partial
from pathlib import Path

import cv2
import numpy as np

IMG_EXTS = {".jpg", ".jpeg", ".png", ".tif", ".tiff", ".bmp"}


def zscore_whiten(img_float: np.ndarray, eps: float = 1e-6) -> np.ndarray:
    """Standardize each channel independently: (x - mean) / std."""
    # Compute mean and std directly across height and width (axes 0 and 1)
    # This avoids the expensive .reshape() memory allocation.
    mean = img_float.mean(axis=(0, 1))
    std = img_float.std(axis=(0, 1))
    return (img_float - mean) / (std + eps)


def to_uint8(img: np.ndarray) -> np.ndarray:
    """Whitened values are unbounded/signed - min-max rescale to 0-255."""
    min_val = img.min()
    max_val = img.max()
    ptp = max_val - min_val  # Peak-to-peak range
    
    if ptp > 0:
        # Perform scaling in a single pass rather than multiple array operations
        img = (img - min_val) * (255.0 / ptp)
    else:
        img = img - min_val
        
    return img.astype(np.uint8)


def apply_clahe_on_brightness(img_u8: np.ndarray, clip_limit: float, tile_size: int) -> np.ndarray:
    """CLAHE on the L (brightness) channel only, in LAB space."""
    lab = cv2.cvtColor(img_u8, cv2.COLOR_BGR2LAB)
    l, a, b = cv2.split(lab)
    
    clahe = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=(tile_size, tile_size))
    l_eq = clahe.apply(l)
    
    merged = cv2.merge((l_eq, a, b))
    return cv2.cvtColor(merged, cv2.COLOR_LAB2BGR)


def _process_single_worker(path: Path, out_dir: Path, clip_limit: float, tile_size: int) -> bool:
    """Worker function to process a single image. Returns True if successful."""
    out_path = out_dir / path.name
    
    img = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if img is None:
        print(f"  WARNING: could not read {path}, skipping")
        return False
        
    whitened = zscore_whiten(img.astype(np.float32))
    whitened_u8 = to_uint8(whitened)
    result = apply_clahe_on_brightness(whitened_u8, clip_limit, tile_size)
    
    cv2.imwrite(str(out_path), result)
    return True


def process_dir(in_dir: str, out_dir: str, clip_limit: float, tile_size: int) -> None:
    in_dir, out_dir = Path(in_dir), Path(out_dir)
    paths = sorted(p for p in in_dir.glob("*") if p.suffix.lower() in IMG_EXTS)
    
    if not paths:
        print(f"WARNING: no images found in {in_dir}")
        return
        
    out_dir.mkdir(parents=True, exist_ok=True)
    print(f"Processing {len(paths)} images across {os.cpu_count()} CPU cores...")

    # Bind the static arguments to the worker function
    worker_func = partial(
        _process_single_worker, 
        out_dir=out_dir, 
        clip_limit=float(clip_limit), 
        tile_size=tile_size
    )

    # Distribute the work across all available CPU cores
    successful_count = 0
    with concurrent.futures.ProcessPoolExecutor() as executor:
        results = executor.map(worker_func, paths)
        successful_count = sum(1 for r in results if r)

    print(f"{in_dir} -> {out_dir}: {successful_count}/{len(paths)} images processed")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dir", default="test_flight_references")
    parser.add_argument("--out_dir", default="test_flight_references_processed")
    parser.add_argument("--clip_limit", type=float, default=2.0, help="CLAHE clip limit")
    parser.add_argument("--tile_size", type=int, default=8, help="CLAHE tile grid size (square)")
    args = parser.parse_args()

    process_dir(args.dir, args.out_dir, clip_limit=args.clip_limit, tile_size=args.tile_size)

if __name__ == "__main__":
    main()