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
      --ref_dir iroc_new_references --query_dir iroc_new_queries \
      --out_ref_dir iroc_new_references_processed \
      --out_query_dir iroc_new_queries_processed

Install: pip install opencv-python numpy
"""

import argparse
from pathlib import Path

import cv2
import numpy as np

IMG_EXTS = {".jpg", ".jpeg", ".png", ".tif", ".tiff", ".bmp"}


def zscore_whiten(img_float: np.ndarray, eps: float = 1e-6) -> np.ndarray:
    """Standardize each channel independently: (x - mean) / std. Unlike
    PCA whitening, this doesn't rotate into a decorrelated basis - each
    output channel stays aligned with its original RGB channel, just
    recentered and rescaled to unit variance."""
    flat = img_float.reshape(-1, img_float.shape[-1])
    mean = flat.mean(axis=(0)) # Compute the mean of each column of the imagee
    std = flat.std(axis=(0)) # Compute the std deviation for each of the pixel values in each column of the image 
    return (img_float - mean) / (std + eps)


def to_uint8(img: np.ndarray) -> np.ndarray:
    """Whitened values are unbounded/signed - min-max rescale to 0-255
    per image so CLAHE (which expects 8-bit input) has something valid."""
    img = img - img.min()
    max_val = img.max()
    if max_val > 0:
        img = img / max_val
    return (img * 255.0).astype(np.uint8)


def apply_clahe_on_brightness(img_u8: np.ndarray, clip_limit: float, tile_size: int) -> np.ndarray:
    """CLAHE on the L (brightness) channel only, in LAB space, then
    recombine with the original A/B (color) channels and convert back."""
    lab = cv2.cvtColor(img_u8, cv2.COLOR_BGR2LAB)
    l, a, b = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=(tile_size, tile_size))
    l_eq = clahe.apply(l)
    merged = cv2.merge((l_eq, a, b))
    return cv2.cvtColor(merged, cv2.COLOR_LAB2BGR)


def process_image(path: Path, out_path: Path, clip_limit: float, tile_size: int) -> None:
    img = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if img is None:
        print(f"  WARNING: could not read {path}, skipping")
        return
    whitened = zscore_whiten(img.astype(np.float32))
    whitened_u8 = to_uint8(whitened)
    result = apply_clahe_on_brightness(whitened_u8, clip_limit, tile_size)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out_path), result)


def process_dir(in_dir: str, out_dir: str, clip_limit: float, tile_size: int) -> None:
    in_dir, out_dir = Path(in_dir), Path(out_dir)
    paths = sorted(p for p in in_dir.glob("*") if p.suffix.lower() in IMG_EXTS)
    if not paths:
        print(f"WARNING: no images found in {in_dir}")
        return
    for p in paths:
        process_image(p, out_dir / p.name, float(clip_limit), tile_size)
    print(f"{in_dir} -> {out_dir}: {len(paths)} images processed")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dir", default="iroc_new_references")
    parser.add_argument("--out_dir", default="iroc_new_references_processed")
    parser.add_argument("--clip_limit", type=float, default=2.0, help="CLAHE clip limit")
    parser.add_argument("--tile_size", type=int, default=8, help="CLAHE tile grid size (square)")
    args = parser.parse_args()

    process_dir(args.dir, args.out_dir, clip_limit=args.clip_limit, tile_size=args.tile_size)

if __name__ == "__main__":
    main()