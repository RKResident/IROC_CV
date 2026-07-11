"""
Stage 1 of a two-stage detect-then-recapture pipeline for Martian terrain
drone surveys.

Rationale
---------
dino_patch_localization.py does everything in one shot on a 128x128 frame:
embed -> match against N known reference features -> box. At 128x128 the
DINOv2 patch grid is only ~9x9, so that single pass is being asked to solve
localization AND identification at a resolution that's really only good
for the former. Closely-spaced features merge into one blob (noted in the
original script's docstring) precisely because identification needs finer
granularity than 128x128 can give.

This script splits the problem:

  Stage 1 (this script, runs on the 128x128 operational frame - hard
           constraint preserved): don't try to identify *which* feature
           is present. Just score "does this patch look different from
           ordinary background terrain?" via distance to a small bank of
           background patch-embedding clusters. Output: coarse ROI boxes
           + a recapture target (lateral offset, suggested altitude) for
           each.

  Stage 2 (not in this file - it's dino_patch_localization.py run with
           --downscale_size 0 on the *recaptured* close-up image): now
           that you're centered on a single object at native resolution,
           run the existing per-feature cosine-similarity matcher to
           actually identify it.

Usage
-----
  # 1) Build a background bank from images of plain/empty terrain
  #    (no features of interest in them - just representative ground texture).
  python stage1_saliency_roi.py build-background \
      --background_dir ./background_terrain \
      --out ./background_bank.npz

  # 2) Run stage-1 detection over raw drone frames
  python stage1_saliency_roi.py detect \
      --query_dir ./drone_raw \
      --background_bank ./background_bank.npz \
      --out_dir ./stage1_rois \
      --altitude_m 3.0 --hfov_deg 60 --vfov_deg 45 \
      --recapture_altitude_m 0.5

Each detected ROI is printed with a suggested recapture target
(dx_m, dy_m ground offset from current nadir point, and a suggested
descent altitude) so the drone/gimbal controller can be commanded to go
get the close-up frame that stage 2 will classify.
"""

import argparse
import itertools
import json
import math
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from iroc import (
    DEVICE,
    IMG_EXTS,
    load_model,
    load_image,
    embed_patches,
    heatmap_to_boxes,
    nms_across_features,
    draw_boxes,
)

RESIZE_METHODS = {
    "lanczos": Image.LANCZOS,
    "bicubic": Image.BICUBIC,
    "bilinear": Image.BILINEAR,
    "box": Image.BOX,
    "nearest": Image.NEAREST,
}


def resize_to_operational(crop_img: Image.Image, size: int, method: str) -> Image.Image:
    return crop_img.convert("RGB").resize((size, size), RESIZE_METHODS[method])


def generate_square_crops(img: Image.Image, crop_size: int, overlap: float):
    """Slide a crop_size x crop_size window (in NATIVE HD pixel coords)
    across the full image with the given overlap fraction, covering the
    whole frame. Crops are taken at native resolution - each is only
    downsampled to the 128x128 operational size AFTER cropping, so
    detection is always working from real optical detail rather than from
    an already-shrunk whole-frame image. Returns (offset_x, offset_y,
    crop_img) tuples; offsets are native-pixel top-left corners, needed to
    map each crop's local detections back to full-frame coordinates."""
    img_w, img_h = img.size
    crop_size = min(crop_size, img_w, img_h)
    stride = max(1, int(crop_size * (1 - overlap)))
    xs = list(range(0, max(1, img_w - crop_size) + 1, stride))
    ys = list(range(0, max(1, img_h - crop_size) + 1, stride))
    if xs[-1] != img_w - crop_size:
        xs.append(img_w - crop_size)
    if ys[-1] != img_h - crop_size:
        ys.append(img_h - crop_size)
    crops = []
    for oy, ox in itertools.product(ys, xs):
        crop_img = img.crop((ox, oy, ox + crop_size, oy + crop_size))
        crops.append((ox, oy, crop_img))
    return crops


def collect_background_patches(background_dir, model, max_side, downscale_size):
    """Embed every image in background_dir (plain terrain, no features of
    interest) at the SAME operational resolution used for real frames, and
    pool all their patch tokens. These represent 'normal' terrain texture."""
    paths = sorted(
        p for p in Path(background_dir).glob("*") if p.suffix.lower() in IMG_EXTS
    )
    if not paths:
        raise FileNotFoundError(
            f"No background images found in {background_dir}. These should be "
            f"plain terrain shots with no features of interest, used to learn "
            f"what 'ordinary ground' looks like."
        )
    all_patches = []
    for p in paths:
        img = load_image(p, downscale_size)
        patches, _, _ = embed_patches(model, img, max_side)
        all_patches.append(patches)
    return np.concatenate(all_patches, axis=0)


def build_background_bank(patches, n_clusters=8, seed=0):
    """K-means over background patch embeddings -> a small set of centroids
    capturing normal texture modes (sand, gravel, shadow, etc). Distance to
    the NEAREST centroid is later used as the novelty/saliency score - a
    patch close to some background mode is boring, one far from all of them
    is worth a closer look."""
    n_clusters = min(n_clusters, len(patches))
    rng = np.random.default_rng(seed)
    # simple numpy k-means (avoids adding an sklearn dependency)
    init_idx = rng.choice(len(patches), size=n_clusters, replace=False)
    centroids = patches[init_idx].copy()
    for _ in range(50):
        sims = patches @ centroids.T
        assign = sims.argmax(axis=1)
        new_centroids = centroids.copy()
        for k in range(n_clusters):
            members = patches[assign == k]
            if len(members) > 0:
                c = members.mean(axis=0)
                new_centroids[k] = c / (np.linalg.norm(c) + 1e-8)
        if np.allclose(new_centroids, centroids, atol=1e-5):
            centroids = new_centroids
            break
        centroids = new_centroids
    return centroids


def saliency_heatmap(patch_tokens, grid_shape, background_centroids):
    """Per-patch novelty score = 1 - max cosine similarity to any
    background centroid. High score = doesn't look like typical terrain."""
    Hp, Wp = grid_shape
    sims = patch_tokens @ background_centroids.T  # (N, K)
    novelty = 1.0 - sims.max(axis=1)
    return novelty.reshape(Hp, Wp)


def pixel_box_to_recapture_target(
    box, orig_size, altitude_m, hfov_deg, vfov_deg, recapture_altitude_m=None
):
    """Convert a pixel ROI box (from the 128x128 frame) into a ground-frame
    recapture target: lateral offset (dx_m, dy_m) from the current nadir
    point, plus a suggested descent altitude that would roughly frame the
    ROI at native resolution for stage-2 identification.

    Assumes a nadir-pointing camera and flat local ground (fine for
    drone-scale offsets). dx is right-positive, dy is forward/down-positive
    in image coordinates; sign convention should be adjusted to match your
    flight controller's frame.
    """
    x0, y0, x1, y1, score, _ = box
    orig_w, orig_h = orig_size
    cx, cy = (x0 + x1) / 2.0, (y0 + y1) / 2.0

    # ground footprint of the current frame at this altitude
    ground_w = 2 * altitude_m * math.tan(math.radians(hfov_deg) / 2.0)
    ground_h = 2 * altitude_m * math.tan(math.radians(vfov_deg) / 2.0)

    # offset of box center from image center, normalized to [-0.5, 0.5]
    nx = (cx / orig_w) - 0.5
    ny = (cy / orig_h) - 0.5

    dx_m = nx * ground_w
    dy_m = ny * ground_h

    # ROI's own footprint in meters, to pick a sensible recapture altitude
    roi_w_m = ((x1 - x0) / orig_w) * ground_w
    roi_h_m = ((y1 - y0) / orig_h) * ground_h
    roi_span_m = max(roi_w_m, roi_h_m, 1e-3)

    if recapture_altitude_m is None:
        # choose an altitude where the ROI fills roughly half the frame
        target_frac = 0.5
        recapture_altitude_m = roi_span_m / (
            2 * target_frac * math.tan(math.radians(min(hfov_deg, vfov_deg)) / 2.0)
        )

    return {
        "dx_m": dx_m,
        "dy_m": dy_m,
        "roi_span_m": roi_span_m,
        "recapture_altitude_m": recapture_altitude_m,
        "score": score,
    }


def detect_rois(
    model,
    img,
    background_centroids,
    threshold=None,
    percentile=90,
    min_area_patches=1,
    iou_thresh=0.3,
    max_side=798,
):
    patch_tokens, grid_shape, orig_size = embed_patches(model, img, max_side)
    heatmap = saliency_heatmap(patch_tokens, grid_shape, background_centroids)
    cutoff = np.percentile(heatmap, percentile) if percentile is not None else threshold
    boxes = heatmap_to_boxes(heatmap, orig_size, grid_shape, cutoff, min_area_patches)
    # tag with a placeholder "name" so we can reuse nms_across_features/draw_boxes,
    # which expect a (x0,y0,x1,y1,score,name) tuple
    tagged = [(x0, y0, x1, y1, s, "ROI") for (x0, y0, x1, y1, s) in boxes]
    return nms_across_features(tagged, iou_thresh), orig_size


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_bg = sub.add_parser("build-background", help="Build background bank from plain terrain images")
    p_bg.add_argument("--background_dir", required=True)
    p_bg.add_argument("--out", required=True, help="Output .npz path for the background bank")
    p_bg.add_argument("--model", default="dinov2_vits14")
    p_bg.add_argument("--max_side", type=int, default=798)
    p_bg.add_argument("--downscale_size", type=int, default=128)
    p_bg.add_argument("--n_clusters", type=int, default=8)

    p_det = sub.add_parser("detect", help="Run stage-1 ROI detection on raw drone frames")
    p_det.add_argument("--query_dir", required=True)
    p_det.add_argument("--background_bank", required=True, help=".npz produced by build-background")
    p_det.add_argument("--out_dir", default="./stage1_rois")
    p_det.add_argument("--model", default="dinov2_vits14")
    p_det.add_argument("--max_side", type=int, default=798)
    p_det.add_argument("--downscale_size", type=int, default=128, help="Hard operational constraint")
    p_det.add_argument("--percentile", type=float, default=90, help="Novelty percentile cutoff (used unless --threshold set)")
    p_det.add_argument("--threshold", type=float, default=None)
    p_det.add_argument("--min_area_patches", type=int, default=1)
    p_det.add_argument("--iou_thresh", type=float, default=0.3)
    p_det.add_argument("--altitude_m", type=float, default=3.0, help="Current survey altitude")
    p_det.add_argument("--hfov_deg", type=float, default=60.0)
    p_det.add_argument("--vfov_deg", type=float, default=45.0)
    p_det.add_argument("--recapture_altitude_m", type=float, default=None, help="Fixed recapture altitude; omit to auto-size per ROI")
    p_det.add_argument("--rois_out", default=None, help="Optional path to save detected ROI boxes as JSON, for stage 2 (crop + classify) to consume")
    p_det.add_argument("--multi_crop", action="store_true", help="Generate several overlapping square NATIVE-resolution crops per frame (instead of one whole-frame downscale), each independently resized to the 128x128 operational size before detection. Boxes from all crops are merged back into native-image coordinates.")
    p_det.add_argument("--crop_size", type=int, default=720, help="Native pixel size of each square crop (only used with --multi_crop)")
    p_det.add_argument("--crop_overlap", type=float, default=0.33, help="Fractional overlap between adjacent crops, sized so no real feature can fall entirely in a gap (only used with --multi_crop)")
    p_det.add_argument("--resize_method", default="lanczos", choices=list(RESIZE_METHODS.keys()), help="Resampling filter used to downsample each crop/frame to the 128x128 operational size")

    args = parser.parse_args()
    print(f"Device: {DEVICE}")

    if args.cmd == "build-background":
        model = load_model(args.model)
        print(f"Collecting background patches from {args.background_dir}...")
        patches = collect_background_patches(
            args.background_dir, model, args.max_side, args.downscale_size
        )
        print(f"  {len(patches)} background patches collected")
        centroids = build_background_bank(patches, n_clusters=args.n_clusters)
        np.savez(args.out, centroids=centroids)
        print(f"Background bank ({centroids.shape[0]} centroids) saved to {args.out}")
        return

    # detect
    model = load_model(args.model)
    bank = np.load(args.background_bank)
    background_centroids = bank["centroids"]
    print(f"Loaded background bank: {background_centroids.shape[0]} centroids")

    out_dir = Path(args.out_dir)
    query_paths = sorted(
        p for p in Path(args.query_dir).glob("*") if p.suffix.lower() in IMG_EXTS
    )
    if not query_paths:
        raise FileNotFoundError(f"No images found in {args.query_dir}")

    rois_data = {}
    for qp in query_paths:
        if args.multi_crop:
            native_img = Image.open(qp).convert("RGB")
            crops = generate_square_crops(native_img, args.crop_size, args.crop_overlap)
            all_boxes = []
            for ox, oy, crop_img in crops:
                resized = resize_to_operational(crop_img, args.downscale_size, args.resize_method)
                crop_rois, crop_orig_size = detect_rois(
                    model,
                    resized,
                    background_centroids,
                    threshold=args.threshold,
                    percentile=args.percentile,
                    min_area_patches=args.min_area_patches,
                    iou_thresh=args.iou_thresh,
                    max_side=args.max_side,
                )
                # scale: native crop pixels per resized-operational pixel
                scale = crop_img.size[0] / crop_orig_size[0]
                for (x0, y0, x1, y1, score, _name) in crop_rois:
                    all_boxes.append(
                        (ox + x0 * scale, oy + y0 * scale, ox + x1 * scale, oy + y1 * scale, score, "ROI")
                    )
            rois = nms_across_features(all_boxes, args.iou_thresh)
            orig_size = native_img.size
            img = native_img
        else:
            img = load_image(qp, args.downscale_size)
            rois, orig_size = detect_rois(
                model,
                img,
                background_centroids,
                threshold=args.threshold,
                percentile=args.percentile,
                min_area_patches=args.min_area_patches,
                iou_thresh=args.iou_thresh,
                max_side=args.max_side,
            )
        print(f"{qp.name}: {len(rois)} candidate ROI(s)")
        image_rois = []
        for box in rois:
            target = pixel_box_to_recapture_target(
                box,
                orig_size,
                altitude_m=args.altitude_m,
                hfov_deg=args.hfov_deg,
                vfov_deg=args.vfov_deg,
                recapture_altitude_m=args.recapture_altitude_m,
            )
            print(
                f"  box=({box[0]:.0f},{box[1]:.0f},{box[2]:.0f},{box[3]:.0f}) "
                f"novelty={box[4]:.3f}  -> recapture: dx={target['dx_m']:.2f}m "
                f"dy={target['dy_m']:.2f}m  descend_to={target['recapture_altitude_m']:.2f}m"
            )
            image_rois.append(
                {
                    "box": [box[0], box[1], box[2], box[3]],
                    "novelty": box[4],
                    "recapture_target": target,
                }
            )
        rois_data[qp.name] = image_rois
        draw_boxes(img, rois, out_dir / qp.name)

    print(f"Annotated ROI previews written to {out_dir}/")
    if args.rois_out:
        with open(args.rois_out, "w") as f:
            json.dump(rois_data, f, indent=2)
        print(f"ROI boxes saved to {args.rois_out}")
    print(
        "\nNext step: command the recapture for each ROI target above, then run "
        "dino_patch_localization.py with --downscale_size 0 on the recaptured "
        "images to identify which reference feature each ROI actually is."
    )


if __name__ == "__main__":
    main()