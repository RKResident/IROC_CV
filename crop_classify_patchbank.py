"""
Stage 2 of the two-stage detect-then-classify pipeline.

Stage 1 (stage1_saliency_roi.py) finds coarse ROI boxes on the 128x128
operational frame without knowing what they are. This stage takes those
boxes, crops them out of the (ideally recaptured, higher-resolution) image,
and classifies each crop:

  1. Crop the box (with a little padding, since stage-1 boxes come from a
     coarse 9x9 patch grid and can clip the real object edges).
  2. Embed the WHOLE crop as one descriptor: mean-pool + L2-normalize all
     of its DINOv2 patch tokens. This is the same pooling
     dino_patch_localization.py uses to build each reference feature's
     descriptor, so the two are directly comparable via cosine similarity.
  3. Compare the crop descriptor against:
       - every reference feature descriptor (from dino_patch_localization's
         load_reference_descriptors)
       - ONE averaged background descriptor (mean of the stage-1 background
         bank's centroids, re-normalized). Unlike stage 1 - which needs
         several background modes because a wide 128x128 frame mixes many
         textures at once - a small, mostly-homogeneous crop doesn't need
         that granularity. One average is a reasonable summary of "generic
         terrain" at this scale. (If a crop still mixes ROI + a lot of
         surrounding background because of padding, this is a place where
         some resolution is being deliberately traded away - see notes in
         the CLI --help and the accompanying reply.)
  4. Whichever of {background, feature_1, ..., feature_N} has the highest
     similarity wins. The margin between the winner and runner-up is
     reported too, since a razor-thin margin is a good signal to flag for
     manual review rather than trust blindly.

Usage:
  python stage2_crop_classify.py \
      --rois_json ./stage1_rois/rois.json \
      --image_dir ./recaptured \
      --ref_dir ./reference_features \
      --background_bank ./background_bank.npz \
      --out_dir ./classified

Expects --image_dir to contain, for each key in rois_json, an image of the
SAME name - i.e. the recaptured/close-up frame corresponding to that raw
query frame. Wiring up which recapture corresponds to which stage-1 ROI
(e.g. via filename convention, or a sequence index if a frame has multiple
ROIs) is left to your flight-controller integration.
"""

import argparse
import json
import re
from pathlib import Path

import numpy as np
from PIL import Image

from iroc import (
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
    """Collapse the stage-1 background bank (several cluster centroids,
    needed to cover multiple textures in a whole wide frame) down to a
    single averaged descriptor, appropriate for scoring a small, largely
    single-texture crop against 'generic background'."""
    bank = np.load(background_bank_path)
    centroids = bank["centroids"]
    avg = centroids.mean(axis=0)
    avg = avg / (np.linalg.norm(avg) + 1e-8)
    return avg


def build_tiered_reference_descriptors(ref_dir, model, max_side, tiers):
    """Build reference descriptors at several downscale tiers, so a small
    ROI crop can be compared against a reference version built at a
    roughly matching effective detail level instead of always the
    full-resolution (128px) reference. tiers should all be <= 128 (the
    camera's native/hard-constraint resolution) - you can only simulate a
    LOWER-detail reference by downscaling further, not a higher one.
    e.g. tiers=[128, 64, 32, 16]. Order doesn't matter."""
    tiered = {}
    for tier in tiers:
        print(f"  building reference descriptors at tier={tier}px...")
        tiered[tier] = load_reference_descriptors(ref_dir, model, max_side, tier)
    return tiered


def tier_grid_side(tier, max_side=798, patch_size=PATCH_SIZE):
    """Approximate patch-grid side length for a square image downscaled to
    `tier` before embedding. Assumes tier <= max_side (true for any tier
    list that stays at/under the 128px hard constraint), in which case
    resized_dims doesn't rescale further and this reduces to a direct
    round-to-patch-multiple of the tier size itself."""
    side_px = round_to_patch_multiple(tier, patch_size)
    return side_px // patch_size


def select_tier(crop_grid_shape, tiered_descriptors: dict):
    """Pick whichever tier's reference patch-grid side is closest to the
    crop's own patch-grid side. This is what actually implements
    'downscale the reference to the ROI's approximate scale' - rather than
    resizing a reference on the fly per crop, we pick the closest
    precomputed tier."""
    Hp, Wp = crop_grid_shape
    crop_side = (Hp + Wp) / 2.0
    return min(
        tiered_descriptors.keys(),
        key=lambda t: abs(tier_grid_side(t) - crop_side),
    )


def build_reference_descriptors_rotated(ref_dir, model, max_side, downscale_size, angle):
    """Same grouping/pooling logic as load_reference_descriptors, but each
    reference image is rotated by `angle` degrees before embedding.
    Rotation is done WITHOUT expanding the canvas (same square dims in,
    same square dims out) so the patch-grid size stays identical across
    angles - that keeps this orthogonal to tier selection, which relies on
    grid size. The corners left empty by rotation get filled black; at
    small angles this is a minor, unavoidable artifact of brute-force
    rotating a square crop rather than resampling from a wider source."""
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
    them into one pooled descriptor. Patch tokens come back already
    L2-normalized from embed_patches, so no extra normalization is needed
    here - just concatenate. Intended for larger scale tiers, where a
    feature has enough real patches to carry actual sub-structure (a
    shadowed side, a distinct edge) that mean-pooling would blur away -
    exactly the kind of detail that separates it from a similar-but-
    different feature or an unlucky background patch."""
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
    for tiers at/above it. i.e. small scales keep the existing averaged
    descriptor (few patches, not much sub-structure to lose, and
    averaging denoises), larger scales keep per-patch detail instead so
    real sub-structure isn't blurred into one blurry composite vector.
    patchbank_min_tier=None (default) disables this entirely - every tier
    uses the pooled descriptor, matching the original behavior."""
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
    """Cosine similarity for a pooled reference descriptor (1D vector) -
    unchanged from before. For a patch bank (2D array, one reference patch
    per row) instead take the mean of the top-k best-matching individual
    reference patches: this keeps the strongest genuine sub-structure
    match (e.g. the query crop really does look like this feature's
    shadowed edge) rather than either a single noisy nearest-neighbor pick
    or a blurry pooled average diluting it."""
    if ref_value.ndim == 1:
        return float(descriptor @ ref_value)
    sims = ref_value @ descriptor  # (N_patches,)
    k = min(topk, sims.shape[0])
    top = np.partition(sims, -k)[-k:]
    return float(top.mean())


def classify_crop_multirotation(descriptor, angle_reference_descriptors: dict, background_descriptor, topk=5):
    """Brute-force over rotations: for each reference feature, take the
    BEST (max) similarity across every candidate orientation, then rank
    features (and background) by that best score. Background is
    compared at a single fixed orientation only - generic terrain texture
    is far less orientation-sensitive than a specific feature's shape, so
    brute-forcing rotations for it isn't worth the extra compute."""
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
    each side. Stage-1 boxes come from a coarse 9x9 grid and are often
    tighter than the real object; a little padding helps make sure the
    crop actually contains the whole thing rather than a clipped edge.
    Padding is clamped to stay inside the image bounds."""
    x0, y0, x1, y1 = box
    w, h = x1 - x0, y1 - y0
    pad_x, pad_y = w * pad_frac, h * pad_frac
    img_w, img_h = img.size
    cx0 = max(0, x0 - pad_x)
    cy0 = max(0, y0 - pad_y)
    cx1 = min(img_w, x1 + pad_x)
    cy1 = min(img_h, y1 + pad_y)
    return img.crop((int(cx0), int(cy0), int(cx1), int(cy1)))


def embed_crop_descriptor(model, crop_img: Image.Image, max_side: int = 798):
    """Whole-crop descriptor: mean of all L2-normalized patch tokens,
    re-normalized. Matches the pooling load_reference_descriptors uses, so
    crop descriptors and reference descriptors live in the same space and
    cosine similarity between them is meaningful. Also returns the crop's
    patch-grid shape (Hp, Wp), used to pick the closest-matching reference
    tier."""
    patches, grid_shape, _ = embed_patches(model, crop_img, max_side)
    if len(patches) == 0:
        return None, grid_shape
    pooled = patches.mean(axis=0)
    pooled = pooled / (np.linalg.norm(pooled) + 1e-8)
    return pooled, grid_shape


def classify_crop(descriptor, reference_descriptors: dict, background_descriptor):
    """Cosine similarity against every reference feature plus the single
    background descriptor; returns the ranked list and the top pick."""
    scores = {"__background__": float(descriptor @ background_descriptor)}
    for fname, ref_desc in reference_descriptors.items():
        scores[fname] = float(descriptor @ ref_desc)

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
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rois_json", required=True, help="ROI boxes JSON produced by stage1_saliency_roi.py --rois_out")
    parser.add_argument("--image_dir", required=True, help="Directory of images to crop from (ideally recaptured/higher-res, matched by filename to rois_json keys)")
    parser.add_argument("--ref_dir", required=True, help="Reference feature directory, same convention as dino_patch_localization.py")
    parser.add_argument("--background_bank", required=True, help=".npz background bank from stage1_saliency_roi.py build-background")
    parser.add_argument("--out_dir", default="./classified")
    parser.add_argument("--model", default="dinov2_vits14")
    parser.add_argument("--max_side", type=int, default=798)
    parser.add_argument("--query_downscale_size", type=int, default=128)
    parser.add_argument("--ref_tiers", default="64,32,16", help="Comma-separated square downscale sizes to build reference descriptors at (must each be <= 128, the camera's hard-constraint resolution). The crop is matched against whichever tier's effective detail level is closest to its own.")
    parser.add_argument("--rotations", default="0,90,180,270", help="Comma-separated candidate rotation angles (degrees) to brute-force reference descriptors at, since reference and query/recapture headings may not match. Use a finer step (e.g. every 30-45 deg) if features are directionally asymmetric and coarse steps aren't enough.")
    parser.add_argument("--patchbank_min_tier", type=int, default=16, help="Tiers at/above this size use a raw per-patch reference bank instead of one pooled/averaged descriptor, preserving sub-structure that averaging blurs away at larger scales. Default (unset) disables this - every tier uses the pooled descriptor, matching prior behavior. e.g. 64 to patch-bank the two largest default tiers only.")
    parser.add_argument("--patchbank_topk", type=int, default=5, help="When a tier uses a patch bank, average the top-k best-matching individual reference patches as the score, rather than a single nearest neighbor or a pooled average.")
    parser.add_argument("--pad_frac", type=float, default=0.05, help="Padding added around each stage-1 box before cropping, as a fraction of box size")
    parser.add_argument("--margin_flag", type=float, default=0.05, help="If the winning score's margin over the runner-up is below this, flag the classification as low-confidence")
    args = parser.parse_args()

    print(f"Device: {DEVICE}")
    model = load_model(args.model)

    print(f"Building tiered, rotation-aware reference descriptors from {args.ref_dir}...")
    ref_tiers = [int(t) for t in args.ref_tiers.split(",")]
    rotations = [int(a) for a in args.rotations.split(",")]
    if any(t > 128 for t in ref_tiers):
        print("WARNING: --ref_tiers includes a value above 128, the camera's hard-constraint resolution - "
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
        # downscaled 128x128 query image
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
            # crop.save(out_dir / f"{Path(image_name).stem}_roi{i}_{result['label']}.jpg")
        # draw_boxes(img, roi["box"] + [roi["novelty"] + ['ROI']])
            to_draw_rois.append((roi['box'] + [roi['novelty']] + [result['label'].split('_')[0]]))
            image_results.append({"box": roi["box"], **result})
        results[image_name] = image_results
        draw_boxes(img, to_draw_rois, out_dir / f"{image_name}")

    with open(out_dir / "classifications.json", "w") as f:
        json.dump(results, f, indent=2)
    print(f"\nClassified crops and classifications.json written to {out_dir}/")


if __name__ == "__main__":
    main()