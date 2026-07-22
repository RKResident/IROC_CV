"""
Stage 1 of a two-stage detect-then-classify pipeline for Martian terrain
drone surveys.

IMPORTANT - contest constraint: every image is capped at 128x128 at EVERY
stage of processing, always. There is no "native resolution" stage
anywhere in this pipeline (an earlier version of this docstring described
stage 2 as running at native resolution via --downscale_size 0 on a
recaptured close-up - that's no longer valid and must not be used for a
real run; see iroc.py's --downscale_size flag, which exists for local
ablation/experimentation only). "Recapture" below means re-centering and
descending toward an ROI, which improves effective ground-sample distance
(how much real-world terrain each of the 128x128 pixels covers) - it does
NOT mean capturing at a higher pixel resolution.

Rationale
---------
iroc.py's localize_features_in_query() does everything in one shot on a
128x128 frame: embed -> match against N known reference features -> box.
At 128x128 the DINOv2 patch grid is only ~9x9, so that single pass is
being asked to solve localization AND identification off a grid that's
really only fine enough for the former. Closely-spaced features merge
into one blob because distinguishing between similar-looking features
needs more localized comparisons than a single whole-frame pass against
N references gives you - not more pixels, just a less cluttered
comparison.

This script splits the problem - both stages still hard-capped at
128x128, no resolution increase involved anywhere:

  Stage 1 (this script): don't try to identify *which* feature is
           present. Just score "does this patch look different from
           ordinary background terrain?" via distance to a small bank of
           background patch-embedding clusters. Output: coarse ROI boxes
           + a recapture target (lateral offset, suggested descent) for
           each, so the drone can re-center and descend over it.

  Stage 2 (crop_classify.py, not in this file): crop each ROI out of the
           recaptured (still 128x128) frame, and compare that isolated
           crop against every reference feature descriptor. Isolating the
           crop first - a one-crop-vs-N-references match instead of a
           whole-cluttered-frame-vs-N-references match - is what actually
           helps here, not additional pixels.

Usage
-----
  # 1) Build a background bank from images of plain/empty terrain
  #    (no features of interest in them - just representative ground texture).
  python roi_detector.py build-background \
      --background_dir ./background_terrain \
      --out ./background_bank.npz

  # 2) Run stage-1 detection over raw drone frames
  python roi_detector.py detect \
      --query_dir ./drone_raw \
      --background_bank ./background_bank.npz \
      --out_dir ./stage1_rois \
      --hfov_deg 60 --vfov_deg 45 \
      --recapture_altitude_m 0.5

Each detected ROI is printed with a suggested recapture target
(dx_m, dy_m ground offset from current nadir point, and a suggested
descent altitude) so the drone/gimbal controller can be commanded to go
get the close-up frame - still 128x128 - that stage 2 (crop_classify.py)
will classify.
"""

import argparse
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
    box, orig_size, drone_z, hfov_deg, vfov_deg,
    drone_x, drone_y,
        recapture_altitude_m=None
):
    """Convert a pixel ROI box (from the 128x128 frame) into a ground-frame
    recapture target: lateral offset (dx_m, dy_m) from the current nadir
    point, plus a suggested descent altitude that would roughly frame the
    ROI more tightly within the (still 128x128) recaptured frame - i.e.
    improve effective ground-sample distance, not pixel count - for
    stage-2 identification.

    Assumes a nadir-pointing camera and flat local ground (fine for
    drone-scale offsets). dx is right-positive, dy is forward/down-positive
    in image coordinates; sign convention should be adjusted to match your
    flight controller's frame.
    """
    x0, y0, x1, y1, score, _ = box
    orig_w, orig_h = orig_size
    cx, cy = (x0 + x1) / 2.0, (y0 + y1) / 2.0

    # ground footprint of the current frame at this altitude
    ground_w = 2 * drone_z * math.tan(math.radians(hfov_deg) / 2.0)
    ground_h = 2 * drone_z * math.tan(math.radians(vfov_deg) / 2.0)

    # offset of box center from image center, normalized to [-0.5, 0.5]
    nx = (cx / orig_w) - 0.5
    ny = (cy / orig_h) - 0.5

    dx_m = nx * ground_w
    dy_m = ny * ground_h

    # ROI's own footprint in meters, to pick a sensible recapture altitude
    roi_w_m = ((x1 - x0) / orig_w) * ground_w
    roi_h_m = ((y1 - y0) / orig_h) * ground_h
    roi_span_m = max(roi_w_m, roi_h_m, 1e-3)

    """Removed recapture altitude, not removing input param cuz headahce"""
    # if recapture_altitude_m is None:
    #     # choose an altitude where the ROI fills roughly half the frame
    #     target_frac = 0.5
    #     recapture_altitude_m = roi_span_m / (
    #         2 * target_frac * math.tan(math.radians(min(hfov_deg, vfov_deg)) / 2.0)
    #     )

    return {
        "dx_m": dx_m,
        "dy_m": dy_m,
        "global_x": drone_x + dx_m,
        "global_y": drone_y + dy_m,
        "roi_span_m": roi_span_m,
        # "recapture_altitude_m": recapture_altitude_m,
        "score": score,
    }


def detect_rois(
    model,
    img,
    background_centroids,
    threshold=None,
    percentile=90,
    min_area_patches=1,
    iou_thresh=0.5,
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
    p_det.add_argument("--percentile", type=float, default=80, help="Novelty percentile cutoff (used unless --threshold set)")
    p_det.add_argument("--threshold", type=float, default=None)
    p_det.add_argument("--min_area_patches", type=int, default=2)
    p_det.add_argument("--iou_thresh", type=float, default=0.3)
    p_det.add_argument("--hfov_deg", type=float, default=60.0)
    p_det.add_argument("--vfov_deg", type=float, default=45.0)
    p_det.add_argument("--recapture_altitude_m", type=float, default=None, help="Fixed recapture altitude; omit to auto-size per ROI")
    p_det.add_argument("--rois_out", default=None, help="Optional path to save detected ROI boxes as JSON, for stage 2 (crop + classify) to consume")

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
    next_roi_id = 0  # serial, unique across the whole run/output json - carried
                      # through to classifications.json by crop_classify.py so
                      # labels can be matched back to the exact ROI later
    for qp in query_paths:
        img = load_image(qp, args.downscale_size)

        # Split by double underscores to separate position, orientation, and timestamp
        pos_part = qp.name.split("__")[0]

        # Parse each key-value pair
        coords = dict(item.split(":") for item in pos_part.split("_"))

        drone_x = float(coords["x"])
        drone_y = float(coords["y"])
        drone_z = float(coords["z"])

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
                drone_z=drone_z,
                drone_x=drone_x,
                drone_y=drone_y,
                hfov_deg=args.hfov_deg,
                vfov_deg=args.vfov_deg,
            )
            print(
                f"  box=({box[0]:.0f},{box[1]:.0f},{box[2]:.0f},{box[3]:.0f}) "
                f"novelty={box[4]:.3f}  -> recapture: dx={target['dx_m']:.2f}m "
                f"dy={target['dy_m']:.2f}m "
                f"global_x={target['global_x']:.3f}, global_y={target['global_y']:.3f}"
            )
            image_rois.append(
                {
                    "roi_id": next_roi_id,
                    "box": [box[0], box[1], box[2], box[3]],
                    "novelty": box[4],
                    "recapture_target": target,
                }
            )
            next_roi_id += 1
        rois_data[qp.name] = image_rois
        draw_boxes(img, rois, out_dir / qp.name)

    print(f"Annotated ROI previews written to {out_dir}/")
    if args.rois_out:
        with open(args.rois_out, "w") as f:
            json.dump(rois_data, f, indent=2)
        print(f"ROI boxes saved to {args.rois_out}")
    print(
        "\nNext step: command the recapture for each ROI target above (re-center "
        "and descend - still capped at 128x128 per the contest constraint), then "
        "run crop_classify.py on the recaptured images to identify which "
        "reference feature each ROI actually is."
    )


if __name__ == "__main__":
    main()