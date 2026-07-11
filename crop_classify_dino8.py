"""
Stage 2 of the two-stage detect-then-classify pipeline, ported to
dino8_core (DINOv1 dino_vits8, patch8, 64x64 operational constraint).

Logic is unchanged from the DINOv2/128px version:
  1. Crop the box (with a little padding).
  2. Embed the WHOLE crop as one descriptor: mean-pool + L2-normalize all
     of its patch tokens.
  3. Compare against every reference feature (tiered by scale, brute-forced
     over rotation, optionally patch-bank instead of pooled at larger
     tiers - see --patchbank_min_tier) plus one averaged background
     descriptor.
  4. Highest similarity wins; margin over runner-up is reported for
     low-confidence flagging.

Only the backbone module and the 128->64 operational-resolution defaults
differ from the DINOv2 version. Default --ref_tiers is scaled down
correspondingly (128,64,32,16 -> 64,32,16,8) since patch8 at 64px already
gives an 8x8 grid - roughly what patch14 gave at 128px - so the same
*relative* tier spacing still makes sense.

Usage:
  python crop_classify_dino8.py \
      --rois_json ./stage1_rois_dino8/rois.json \
      --image_dir ./recaptured \
      --ref_dir ./reference_features \
      --background_bank ./background_bank_dino8.npz \
      --out_dir ./classified_dino8
"""

import argparse
import json
import re
from pathlib import Path

import numpy as np
from PIL import Image

from dino8_core import (
    DEVICE,
    load_model,
    load_reference_descriptors,
    embed_patches,
    load_image,
    draw_boxes,
    round_to_patch_multiple,
    PATCH_SIZE,
    parse_feature_name,
    IMG_EXTS,
)

FEATURE_INDEX_PATTERN = re.compile(r"(\d+)$")


def label_to_display(label: str) -> str:
    """'__background__' -> 'bg'; 'feature_3' -> '3' (just the trailing
    index, matching the reference-image naming convention); anything else
    without a trailing number is left as-is."""
    if label == "__background__":
        return "bg"
    m = FEATURE_INDEX_PATTERN.search(label)
    return m.group(1) if m else label


def load_background_average(background_bank_path):
    """Collapse the stage-1 background bank (several cluster centroids)
    down to a single averaged descriptor, appropriate for scoring a
    small, largely single-texture crop against 'generic background'."""
    bank = np.load(background_bank_path)
    centroids = bank["centroids"]
    avg = centroids.mean(axis=0)
    avg = avg / (np.linalg.norm(avg) + 1e-8)
    return avg


def build_tiered_reference_descriptors(ref_dir, model, max_side, tiers):
    """Build reference descriptors at several downscale tiers, so a small
    ROI crop can be compared against a reference version built at a
    roughly matching effective detail level instead of always the
    full-resolution (64px) reference. tiers should all be <= 64 (the
    camera's native/hard-constraint resolution) - you can only simulate a
    LOWER-detail reference by downscaling further, not a higher one.
    e.g. tiers=[64, 32, 16, 8]. Order doesn't matter."""
    tiered = {}
    for tier in tiers:
        print(f"  building reference descriptors at tier={tier}px...")
        tiered[tier] = load_reference_descriptors(ref_dir, model, max_side, tier)
    return tiered


def tier_grid_side(tier, max_side=448, patch_size=PATCH_SIZE):
    """Approximate patch-grid side length for a square image downscaled to
    `tier` before embedding. Assumes tier <= max_side (true for any tier
    list that stays at/under the 64px hard constraint), in which case
    resized_dims doesn't rescale further and this reduces to a direct
    round-to-patch-multiple of the tier size itself."""
    side_px = round_to_patch_multiple(tier, patch_size)
    return side_px // patch_size


def select_tier(crop_grid_shape, tiered_descriptors: dict):
    """Pick whichever tier's reference patch-grid side is closest to the
    crop's own patch-grid side."""
    Hp, Wp = crop_grid_shape
    crop_side = (Hp + Wp) / 2.0
    return min(
        tiered_descriptors.keys(),
        key=lambda t: abs(tier_grid_side(t) - crop_side),
    )


def build_reference_descriptors_rotated(ref_dir, model, max_side, downscale_size, angle):
    """Same grouping/pooling logic as load_reference_descriptors, but each
    reference image is rotated by `angle` degrees before embedding.
    Rotation is done WITHOUT expanding the canvas so the patch-grid size
    stays identical across angles."""
    ref_root = Path(ref_dir)
    paths = sorted(p for p in ref_root.glob("*") if p.suffix.lower() in IMG_EXTS)
    if not paths:
        raise FileNotFoundError(f"No images found in {ref_dir}")
    grouped = {}
    for p in paths:
        grouped.setdefault(parse_feature_name(p), []).append(p)

    descriptors = {}
    for fname, flist in grouped.items():
        all_patches = []
        for p in flist:
            img = load_image(p, downscale_size)
            if angle:
                img = img.rotate(angle, resample=Image.BICUBIC, expand=False)
            patches, _, _ = embed_patches(model, img, max_side)
            if len(patches) == 0:
                continue
            all_patches.append(patches)
        if not all_patches:
            continue
        pooled = np.concatenate(all_patches, axis=0).mean(axis=0)
        pooled = pooled / (np.linalg.norm(pooled) + 1e-8)
        descriptors[fname] = pooled
    return descriptors


def build_reference_patchbank_rotated(ref_dir, model, max_side, downscale_size, angle):
    """Same grouping/rotation logic as build_reference_descriptors_rotated,
    but keeps every individual reference patch token instead of collapsing
    them into one pooled descriptor. Intended for larger scale tiers,
    where a feature has enough real patches to carry actual sub-structure
    that mean-pooling would blur away."""
    ref_root = Path(ref_dir)
    paths = sorted(p for p in ref_root.glob("*") if p.suffix.lower() in IMG_EXTS)
    if not paths:
        raise FileNotFoundError(f"No images found in {ref_dir}")
    grouped = {}
    for p in paths:
        grouped.setdefault(parse_feature_name(p), []).append(p)

    banks = {}
    for fname, flist in grouped.items():
        all_patches = []
        for p in flist:
            img = load_image(p, downscale_size)
            if angle:
                img = img.rotate(angle, resample=Image.BICUBIC, expand=False)
            patches, _, _ = embed_patches(model, img, max_side)
            if len(patches) == 0:
                continue
            all_patches.append(patches)
        if not all_patches:
            continue
        banks[fname] = np.concatenate(all_patches, axis=0)
    return banks


def build_tiered_rotated_reference_descriptors(ref_dir, model, max_side, tiers, rotations, patchbank_min_tier=None):
    """Nested bank: tier -> angle -> {feature_name: value}. value is a
    single pooled descriptor (1D vector) for tiers below
    patchbank_min_tier, or a raw patch bank (2D array, one row per patch)
    for tiers at/above it. patchbank_min_tier=None (default) disables
    this entirely - every tier uses the pooled descriptor."""
    tiered = {}
    for tier in tiers:
        angle_descs = {}
        use_patchbank = patchbank_min_tier is not None and tier >= patchbank_min_tier
        mode = "patch bank" if use_patchbank else "averaged descriptor"
        for angle in rotations:
            print(f"  building reference {mode} at tier={tier}px, rotation={angle} deg...")
            if use_patchbank:
                angle_descs[angle] = build_reference_patchbank_rotated(ref_dir, model, max_side, tier, angle)
            else:
                angle_descs[angle] = build_reference_descriptors_rotated(ref_dir, model, max_side, tier, angle)
        tiered[tier] = angle_descs
    return tiered


def score_against_reference(descriptor, ref_value, topk=5):
    """Cosine similarity for a pooled reference descriptor (1D vector).
    For a patch bank (2D array, one reference patch per row) instead take
    the mean of the top-k best-matching individual reference patches."""
    if ref_value.ndim == 1:
        return float(descriptor @ ref_value)
    sims = ref_value @ descriptor  # (N_patches,)
    k = min(topk, sims.shape[0])
    top = np.partition(sims, -k)[-k:]
    return float(top.mean())


def classify_crop_multirotation(descriptor, angle_reference_descriptors: dict, background_descriptor, topk=5):
    """Brute-force over rotations: for each reference feature, take the
    BEST (max) similarity across every candidate orientation."""
    scores = {"__background__": float(descriptor @ background_descriptor)}
    best_angle = {}

    feature_names = set()
    for angle_descs in angle_reference_descriptors.values():
        feature_names.update(angle_descs.keys())

    for fname in feature_names:
        best_score, best_ang = -1.0, None
        for angle, angle_descs in angle_reference_descriptors.items():
            if fname not in angle_descs:
                continue
            s = score_against_reference(descriptor, angle_descs[fname], topk=topk)
            if s > best_score:
                best_score, best_ang = s, angle
        scores[fname] = best_score
        best_angle[fname] = best_ang

    ranked = sorted(scores.items(), key=lambda kv: -kv[1])
    best_label, best_score = ranked[0]
    second_label, second_score = ranked[1] if len(ranked) > 1 else (None, None)
    margin = best_score - second_score if second_score is not None else None

    return {
        "label": best_label,
        "score": best_score,
        "runner_up": second_label,
        "runner_up_score": second_score,
        "margin": margin,
        "all_scores": scores,
        "best_angle": best_angle.get(best_label),
    }


def crop_with_padding(img: Image.Image, box, pad_frac: float = 0.15):
    """Crop box out of img, expanded by pad_frac of the box's own size on
    each side. Padding is clamped to stay inside the image bounds."""
    x0, y0, x1, y1 = box
    w, h = x1 - x0, y1 - y0
    pad_x, pad_y = w * pad_frac, h * pad_frac
    img_w, img_h = img.size
    cx0 = max(0, x0 - pad_x)
    cy0 = max(0, y0 - pad_y)
    cx1 = min(img_w, x1 + pad_x)
    cy1 = min(img_h, y1 + pad_y)
    return img.crop((int(cx0), int(cy0), int(cx1), int(cy1)))


def embed_crop_descriptor(model, crop_img: Image.Image, max_side: int = 448):
    """Whole-crop descriptor: mean of all L2-normalized patch tokens,
    re-normalized. Also returns the crop's patch-grid shape (Hp, Wp),
    used to pick the closest-matching reference tier."""
    patches, grid_shape, _ = embed_patches(model, crop_img, max_side)
    if len(patches) == 0:
        return None, grid_shape
    pooled = patches.mean(axis=0)
    pooled = pooled / (np.linalg.norm(pooled) + 1e-8)
    return pooled, grid_shape


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rois_json", required=True, help="ROI boxes JSON produced by stage1_saliency_roi_dino8.py --rois_out")
    parser.add_argument("--image_dir", required=True, help="Directory of images to crop from, matched by filename to rois_json keys")
    parser.add_argument("--ref_dir", required=True, help="Reference feature directory, same convention as dino8_core.py")
    parser.add_argument("--background_bank", required=True, help=".npz background bank from stage1_saliency_roi_dino8.py build-background")
    parser.add_argument("--out_dir", default="./classified_dino8")
    parser.add_argument("--model", default="dino_vits8", choices=["dino_vits8", "dino_vitb8", "dino_vits16", "dino_vitb16"])
    parser.add_argument("--max_side", type=int, default=448)
    parser.add_argument("--query_downscale_size", type=int, default=128, help="New hard operational constraint")
    parser.add_argument("--ref_tiers", default="64,32,16,8", help="Comma-separated square downscale sizes to build reference descriptors at (must each be <= 64, the camera's hard-constraint resolution).")
    parser.add_argument("--rotations", default="0,90,180,270", help="Comma-separated candidate rotation angles (degrees) to brute-force reference descriptors at.")
    parser.add_argument("--patchbank_min_tier", type=int, default=None, help="Tiers at/above this size use a raw per-patch reference bank instead of one pooled/averaged descriptor. Default (unset) disables this.")
    parser.add_argument("--patchbank_topk", type=int, default=5, help="When a tier uses a patch bank, average the top-k best-matching individual reference patches as the score.")
    parser.add_argument("--pad_frac", type=float, default=0.05, help="Padding added around each stage-1 box before cropping, as a fraction of box size")
    parser.add_argument("--margin_flag", type=float, default=0.05, help="If the winning score's margin over the runner-up is below this, flag the classification as low-confidence")
    args = parser.parse_args()

    print(f"Device: {DEVICE}")
    model = load_model(args.model)

    print(f"Building tiered, rotation-aware reference descriptors from {args.ref_dir}...")
    ref_tiers = [int(t) for t in args.ref_tiers.split(",")]
    rotations = [int(a) for a in args.rotations.split(",")]
    if any(t > 64 for t in ref_tiers):
        print("WARNING: --ref_tiers includes a value above 64, the camera's hard-constraint resolution - "
              "that tier can only replicate the native reference, not exceed it.")
    tiered_reference_descriptors = build_tiered_rotated_reference_descriptors(
        args.ref_dir, model, args.max_side, ref_tiers, rotations, patchbank_min_tier=args.patchbank_min_tier
    )
    for tier, angle_descs in tiered_reference_descriptors.items():
        n_features = len(next(iter(angle_descs.values())))
        print(f"  tier={tier}px: {n_features} features x {len(rotations)} rotation(s)")

    background_descriptor = load_background_average(args.background_bank)

    with open(args.rois_json) as f:
        rois_data = json.load(f)

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    results = {}

    for image_name, rois in rois_data.items():
        image_path = Path(args.image_dir) / image_name
        if not image_path.exists():
            print(f"WARNING: {image_path} not found, skipping {len(rois)} ROI(s) for it")
            continue
        # downscaled 64x64 query image
        img = load_image(image_path, downscale_size=args.query_downscale_size)

        print(f"{image_name}: classifying {len(rois)} ROI(s)")
        image_results = []
        to_draw_rois = []
        for i, roi in enumerate(rois):
            crop = crop_with_padding(img, roi["box"], pad_frac=args.pad_frac)
            descriptor, crop_grid_shape = embed_crop_descriptor(model, crop, args.max_side)
            if descriptor is None:
                print(f"  ROI {i}: empty crop, skipping")
                continue
            tier = select_tier(crop_grid_shape, tiered_reference_descriptors)
            result = classify_crop_multirotation(descriptor, tiered_reference_descriptors[tier], background_descriptor, topk=args.patchbank_topk)
            result["tier"] = tier
            flag = " [LOW CONFIDENCE]" if (result["margin"] or 0) < args.margin_flag else ""
            print(
                f"  ROI {i}: {result['label']}  score={result['score']:.3f}  "
                f"margin_over_runner_up={result['margin']:.3f}  tier={tier}px  "
                f"angle={result['best_angle']}deg{flag}"
            )
            to_draw_rois.append((roi['box'] + [roi['novelty']] + [result['label'].split('_')[0]]))
            image_results.append({"box": roi["box"], **result})
        results[image_name] = image_results
        draw_boxes(img, to_draw_rois, out_dir / f"{image_name}")

    with open(out_dir / "classifications.json", "w") as f:
        json.dump(results, f, indent=2)
    print(f"\nClassified crops and classifications.json written to {out_dir}/")


if __name__ == "__main__":
    main()