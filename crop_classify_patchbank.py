"""
Stage 2 of the two-stage detect-then-classify pipeline.

Stage 1 (stage1_saliency_roi.py) finds coarse ROI boxes on the 128x128
operational frame without knowing what they are. This stage takes those
boxes, crops them out of the image, and classifies each crop:

  1. Crop the box (with a little padding, since stage-1 boxes come from a
     coarse 9x9 patch grid and can clip the real object edges).
  2. Embed the crop's INDIVIDUAL DINOv2 patch tokens (no pooling/averaging
     on either side of the comparison).
  3. For EACH query patch independently, find its single closest-matching
     candidate patch across every reference feature's patch bank (built at
     several scale tiers and merged across several candidate rotation
     angles) plus one averaged background vector - and record a vote for
     whichever label that closest match belongs to.
  4. After every query patch has voted, the label with the most votes
     wins. A crop only needs several of its own sub-regions to genuinely
     resemble SOME real patch of a reference feature to win - it isn't
     penalized for other sub-regions (background pulled in by padding, a
     differently-lit corner) the way a single pooled-descriptor comparison
     would be diluted by them.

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
    single-texture crop against 'generic background'. Background stays
    pooled even though reference features don't - it's still one broad
    "generic terrain" catch-all category rather than a specific object
    with sub-structure worth preserving patch-by-patch."""
    bank = np.load(background_bank_path)
    centroids = bank["centroids"]
    avg = centroids.mean(axis=0)
    avg = avg / (np.linalg.norm(avg) + 1e-8)
    return avg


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


def build_reference_patchbank_rotated(ref_dir, model, max_side, downscale_size, angle):
    """Keeps every individual reference patch token instead of collapsing
    them into one pooled descriptor. Patch tokens come back already
    L2-normalized from embed_patches, so no extra normalization is needed
    here - just concatenate. Reference image is rotated by `angle` degrees
    before embedding, WITHOUT expanding the canvas (same square dims in,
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


def build_reference_patchbank_all_rotations(ref_dir, model, max_side, downscale_size, angles):
    """Merge per-feature patch banks across every candidate rotation angle
    into ONE bank per feature. Unlike the old per-angle-then-pick-best-
    angle-for-the-whole-crop scheme, merging lets patch-level voting have
    each individual query patch implicitly pick whichever angle fits that
    specific patch best - a finer-grained, per-patch version of brute-
    force rotation matching rather than one global angle decision for the
    whole crop."""
    merged: dict = {}
    for angle in angles:
        angle_bank = build_reference_patchbank_rotated(ref_dir, model, max_side, downscale_size, angle)
        for fname, patches in angle_bank.items():
            merged.setdefault(fname, []).append(patches)
    return {fname: np.concatenate(arrs, axis=0) for fname, arrs in merged.items()}


def build_tiered_reference_patchbanks(ref_dir, model, max_side, tiers, rotations):
    """tier -> {feature_name: patch_bank}, each patch bank merged across
    every candidate rotation angle. Both sides of every comparison stay
    fully unpooled under this scheme - no averaged/pooled descriptor path
    anymore, since patch-level voting (see classify_crop_voting) needs the
    real individual patches on both sides to vote with."""
    tiered = {}
    for tier in tiers:
        print(f"  building merged (all-rotation) reference patch bank at tier={tier}px...")
        tiered[tier] = build_reference_patchbank_all_rotations(ref_dir, model, max_side, tier, rotations)
    return tiered


def tier_grid_side(tier, max_side=798, patch_size=PATCH_SIZE):
    """Approximate patch-grid side length for a square image downscaled to
    `tier` before embedding. Assumes tier <= max_side (true for any tier
    list that stays at/under the 128px hard constraint), in which case
    resized_dims doesn't rescale further and this reduces to a direct
    round-to-patch-multiple of the tier size itself."""
    side_px = round_to_patch_multiple(tier, patch_size)
    return side_px // patch_size


def select_tier(crop_grid_shape, tiered_patchbanks: dict):
    """Pick whichever tier's reference patch-grid side is closest to the
    crop's own patch-grid side."""
    Hp, Wp = crop_grid_shape
    crop_side = (Hp + Wp) / 2.0
    return min(
        tiered_patchbanks.keys(),
        key=lambda t: abs(tier_grid_side(t) - crop_side),
    )


def classify_crop_voting(query_patches: np.ndarray, reference_patchbanks: dict, background_descriptor):
    """Patch-level nearest-neighbor voting. Both sides stay unpooled: for
    EACH individual query patch, find its single closest-matching
    candidate patch across every reference feature's bank (plus the
    single background vector as one more candidate), and record which
    label that best match belongs to as one vote. After every query patch
    has voted, the label with the most votes wins.

    This is a genuinely different failure mode than similarity-of-
    aggregates: a crop only needs to have several of its own sub-regions
    each individually resemble SOME real patch of a reference feature -
    it isn't penalized for having other sub-regions (background pixels
    pulled in by padding, a differently-lit corner) that don't match,
    the way a single pooled/averaged comparison would be diluted by them.
    """
    votes = {fname: 0 for fname in reference_patchbanks}
    votes["__background__"] = 0
    vote_similarities = {label: [] for label in votes}

    for qp in query_patches:
        best_label, best_sim = "__background__", float(qp @ background_descriptor)
        for fname, patches in reference_patchbanks.items():
            sim = float((patches @ qp).max())
            if sim > best_sim:
                best_label, best_sim = fname, sim
        votes[best_label] += 1
        vote_similarities[best_label].append(best_sim)

    total_patches = len(query_patches)
    ranked = sorted(votes.items(), key=lambda kv: -kv[1])
    best_label, best_votes = ranked[0]
    second_label, second_votes = ranked[1] if len(ranked) > 1 else (None, None)
    vote_margin_frac = (
        (best_votes - second_votes) / total_patches if second_votes is not None and total_patches else None
    )

    return {
        "label": best_label,
        "votes": best_votes,
        "total_patches": total_patches,
        "vote_fraction": best_votes / total_patches if total_patches else 0.0,
        "runner_up": second_label,
        "runner_up_votes": second_votes,
        "vote_margin_frac": vote_margin_frac,
        "mean_vote_similarity": (
            float(np.mean(vote_similarities[best_label])) if vote_similarities[best_label] else None
        ),
        "all_votes": votes,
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


def embed_crop_patches(model, crop_img: Image.Image, max_side: int = 798):
    """The crop's own individual L2-normalized patch tokens (NOT pooled),
    plus grid shape for tier selection. Keeping the query side unpooled is
    what makes patch-level voting possible - classify_crop_voting needs
    each real query patch to vote on its own, rather than reducing the
    whole crop to one descriptor first."""
    patches, grid_shape, _ = embed_patches(model, crop_img, max_side)
    return patches, grid_shape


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
    parser.add_argument("--rotations", default="0,90,180,270", help="Comma-separated candidate rotation angles (degrees) to build merged reference patch banks from. Use a finer step (e.g. every 30-45 deg) if features are directionally asymmetric and coarse steps aren't enough.")
    parser.add_argument("--pad_frac", type=float, default=0.05, help="Padding added around each stage-1 box before cropping, as a fraction of box size")
    parser.add_argument("--margin_flag", type=float, default=0.05, help="Winning label needs this much more percent oft he vote than second")
    args = parser.parse_args()

    print(f"Device: {DEVICE}")
    model = load_model(args.model)

    print(f"Building tiered, rotation-merged reference patch banks from {args.ref_dir}...")
    ref_tiers = [int(t) for t in args.ref_tiers.split(",")]
    rotations = [int(a) for a in args.rotations.split(",")]
    if any(t > 128 for t in ref_tiers):
        print("WARNING: --ref_tiers includes a value above 128, the camera's hard-constraint resolution - "
              "that tier can only replicate the native reference, not exceed it.")
    tiered_reference_patchbanks = build_tiered_reference_patchbanks(
        args.ref_dir, model, args.max_side, ref_tiers, rotations
    )
    for tier, banks in tiered_reference_patchbanks.items():
        n_features = len(banks)
        total_patches = sum(p.shape[0] for p in banks.values())
        print(f"  tier={tier}px: {n_features} features, {total_patches} total reference patches ({len(rotations)} rotation(s) merged in)")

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
            query_patches, crop_grid_shape = embed_crop_patches(model, crop, args.max_side)
            if query_patches is None or len(query_patches) == 0:
                print(f"  ROI {i}: empty crop, skipping")
                continue
            tier = select_tier(crop_grid_shape, tiered_reference_patchbanks)
            result = classify_crop_voting(query_patches, tiered_reference_patchbanks[tier], background_descriptor)
            result["tier"] = tier
            flag = " [LOW CONFIDENCE]" if (result["vote_margin_frac"] or 0) < args.margin_flag else ""
            print(
                f"  ROI {i}: {result['label']}  votes={result['votes']}/{result['total_patches']}  "
                f"runner_up={result['runner_up']}({result['runner_up_votes']})  tier={tier}px{flag}"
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