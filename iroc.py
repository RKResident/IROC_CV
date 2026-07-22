"""
DINOv2 patch-wise feature localization for Martian terrain images.

Unlike whole-image CLS-token matching, this script segments *where* known
features appear inside a single query frame that may contain several of
them (relevant when the drone flies at ~3m and each capture spans
multiple reference features).

Pipeline:
  1. Reference set layout: flat directory, one image per feature, named
     "<feature_name>_<instance_index>.jpg" e.g. "feature_3_1.jpg". Query
     images follow the same convention with different instance indices,
     e.g. "feature_3_2.jpg", "feature_3_3.jpg" (this also gives us free
     ground-truth labels for eval - see --eval below).
  2. Embed each reference image with DINOv2, keep the *patch tokens*
     (not just CLS), pool all of a feature's patches into one L2-normalized
     descriptor vector.
  3. Downscale each image (reference and query alike) to the operational
     resolution (default 128x128 square - contest hard constraint, applies
     at every stage of processing, every run) BEFORE embedding. Note: at
     128x128 the patch grid works out to only ~9x9 (81) patches, so
     bounding boxes are correspondingly coarse/blocky and closely-spaced
     features can merge into one detection - this is the
     resolution/localization-precision trade-off the operational
     constraint imposes. --downscale_size 0 (native resolution) exists
     only for local ablation/debugging comparisons - it must NOT be used
     for anything that counts as a real/contest run.
  4. For each feature descriptor, compute cosine similarity against every
     query patch -> a similarity heatmap over the query image.
  5. Threshold the heatmap (fixed value or per-image percentile), run
     connected components, convert each component to a pixel bounding box.
  6. Greedy NMS across all features' boxes (in case two features' regions
     overlap), then draw + save results.

Usage:
  python iroc.py \
      --query_dir ./drone_raw \
      --ref_dir ./reference_features \
      --out_dir ./localized \
      --threshold 0.55

  # or, adaptive per-feature cutoff instead of a fixed cosine threshold:
  python iroc.py \
      --query_dir ./drone_raw --ref_dir ./reference_features \
      --percentile 97

Install:
  pip install torch torchvision pillow numpy opencv-python
"""

import argparse
import re
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as F
import torchvision.transforms as T
from PIL import Image

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
IMG_EXTS = {".jpg", ".jpeg", ".png", ".tif", ".tiff", ".bmp"}
PATCH_SIZE = 14  # DINOv2 ViT patch size (all dinov2_vit*14 variants)
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


def load_model(model_name: str = "dinov2_vits14"):
    """Load a DINOv2 backbone. 'vits14' is the smallest (21M params) -
    the right starting point for an eventual Jetson Orin Nano deployment."""
    model = torch.hub.load("facebookresearch/dinov2", model_name)
    # model = torch.hub.load("facebookresearch/dino:main", model_name)
    model.eval().to(DEVICE)
    return model


def round_to_patch_multiple(x: float, patch: int = PATCH_SIZE) -> int:
    return max(patch, int(round(x / patch)) * patch)


def resized_dims(img: Image.Image, max_side: int = 798):
    """Resize preserving aspect ratio (no square-forcing distortion),
    rounding both dims to a multiple of PATCH_SIZE, capped so the longer
    side <= max_side for compute budget. Returns (new_h, new_w)."""
    w, h = img.size
    scale = min(1.0, max_side / max(w, h))
    new_w = round_to_patch_multiple(w * scale)
    new_h = round_to_patch_multiple(h * scale)
    return new_h, new_w


def get_transform(h: int, w: int):
    return T.Compose(
        [
            T.Resize((h, w), interpolation=T.InterpolationMode.BICUBIC),
            T.ToTensor(),
            T.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
        ]
    )


@torch.no_grad()
def embed_patches(model, img: Image.Image, max_side: int = 798):
    """Return (patch_tokens, (Hp, Wp), (orig_w, orig_h)).
    patch_tokens: (Hp*Wp, D) L2-normalized, row-major over the patch grid."""
    h, w = resized_dims(img, max_side)
    transform = get_transform(h, w)
    x = transform(img.convert("RGB")).unsqueeze(0).to(DEVICE)
    out = model.forward_features(x)
    patch_tokens = out["x_norm_patchtokens"][0]  # (N, D)
    patch_tokens = F.normalize(patch_tokens, dim=-1)
    Hp, Wp = h // PATCH_SIZE, w // PATCH_SIZE
    return patch_tokens.cpu().numpy(), (Hp, Wp), img.size

def mask_patch_tokens(
    patch_tokens,
    mask,
    grid_shape,
    coverage_thresh=0.5
):
    Hp, Wp = grid_shape

    mask_small = cv2.resize(
        mask,
        (Wp, Hp),
        interpolation=cv2.INTER_AREA
    )

    keep = (mask_small / 255.0) >= coverage_thresh
    keep = keep.reshape(-1)

    return patch_tokens[keep]


def downscale_to_operational(img: Image.Image, size: int) -> Image.Image:
    """Match the onboard operational resolution: frames are captured/stored
    at this resolution before any processing, so reference and query images
    are both downscaled to it here to keep descriptors and query patches on
    the same effective footing. Square resize (matches original whole-image
    matching script's convention)."""
    return img.convert("RGB").resize((size, size), Image.LANCZOS)


def load_image(path: Path, downscale_size: int = 128) -> Image.Image:
    img = Image.open(path)
    if downscale_size and downscale_size > 0:
        img = downscale_to_operational(img, downscale_size)
    return img


FEATURE_NAME_PATTERN = re.compile(r"^(.+)_(\d+)$")


def parse_feature_name(path: Path) -> str:
    """"<feature_name>_<instance_index>.jpg" -> "<feature_name>".
    Works for both reference files ("feature_3_1.jpg" -> "feature_3") and
    query files ("feature_3_2.jpg" -> "feature_3"), since the feature name
    itself may contain underscores and only the trailing index is stripped."""
    m = FEATURE_NAME_PATTERN.match(path.stem)
    if not m:
        raise ValueError(
            f"Filename '{path.name}' doesn't match the expected "
            f"'<feature_name>_<instance_index>' convention"
        )
    return m.group(1)


def load_reference_descriptors(
    ref_dir,
    model,
    max_side=798,
    downscale_size=128,
    mask_dir=None
):
    """Flat directory, filenames "<feature_name>_<instance_index>.jpg"
    (e.g. "feature_3_1.jpg"). Descriptor = mean of all L2-normalized patch
    tokens from every reference image belonging to that feature name,
    re-normalized - with one reference image per feature this just reduces
    to that image's own pooled patch tokens. If you later add a second
    reference image per feature from a very different viewpoint, averaging
    can blur the descriptor; keeping separate per-image descriptors and
    taking the max similarity at match time would be a better fit then."""
    ref_root = Path(ref_dir)
    paths = sorted(p for p in ref_root.glob("*") if p.suffix.lower() in IMG_EXTS)
    if not paths:
        raise FileNotFoundError(
            f"No images found in {ref_dir}. Expected files named "
            f"'<feature_name>_<instance_index>.jpg' directly in this directory."
        )
    grouped: dict = {}
    for p in paths:
        grouped.setdefault(parse_feature_name(p), []).append(p)

    descriptors = {}
    for fname, flist in grouped.items():
        all_patches = []
        for p in flist:
            img = load_image(p, downscale_size)

            patches, grid_shape, _ = embed_patches(
                model,
                img,
                max_side
            )

            if mask_dir is not None:

                mask_path = (
                        Path(mask_dir)
                        / f"{p.stem}_mask.png"
                )

                if not mask_path.exists():
                    raise FileNotFoundError(
                        f"Missing mask: {mask_path}"
                    )

                mask = cv2.imread(
                    str(mask_path),
                    cv2.IMREAD_GRAYSCALE
                )

                patches = mask_patch_tokens(
                    patches,
                    mask,
                    grid_shape,
                    coverage_thresh=0.5
                )

                print(
                    f"{p.name}: "
                    f"{len(patches)} masked patches kept"
                )

            if len(patches) == 0:
                continue

            all_patches.append(patches)
        pooled = np.concatenate(all_patches, axis=0).mean(axis=0)
        pooled = pooled / (np.linalg.norm(pooled) + 1e-8)
        descriptors[fname] = pooled
    return descriptors


def similarity_heatmap(patch_tokens: np.ndarray, grid_shape, descriptor: np.ndarray):
    Hp, Wp = grid_shape
    sims = patch_tokens @ descriptor  # (N,)
    return sims.reshape(Hp, Wp)


def heatmap_to_boxes(heatmap, orig_size, grid_shape, threshold, min_area_patches=2):
    """Threshold heatmap, connected components -> pixel bounding boxes."""
    Hp, Wp = grid_shape
    orig_w, orig_h = orig_size
    mask = (heatmap >= threshold).astype(np.uint8)
    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    boxes = []
    for lbl in range(1, num_labels):  # label 0 is background
        area = stats[lbl, cv2.CC_STAT_AREA]
        if area < min_area_patches:
            continue
        x = stats[lbl, cv2.CC_STAT_LEFT]
        y = stats[lbl, cv2.CC_STAT_TOP]
        w = stats[lbl, cv2.CC_STAT_WIDTH]
        h = stats[lbl, cv2.CC_STAT_HEIGHT]
        score = float(heatmap[labels == lbl].max())
        sx, sy = orig_w / Wp, orig_h / Hp
        px0, py0 = x * sx, y * sy
        px1, py1 = (x + w) * sx, (y + h) * sy
        boxes.append((px0, py0, px1, py1, score))
    return boxes


def iou(a, b):
    ax0, ay0, ax1, ay1 = a[:4]
    bx0, by0, bx1, by1 = b[:4]
    ix0, iy0 = max(ax0, bx0), max(ay0, by0)
    ix1, iy1 = min(ax1, bx1), min(ay1, by1)
    iw, ih = max(0.0, ix1 - ix0), max(0.0, iy1 - iy0)
    inter = iw * ih
    area_a = (ax1 - ax0) * (ay1 - ay0)
    area_b = (bx1 - bx0) * (by1 - by0)
    union = area_a + area_b - inter
    return inter / union if union > 0 else 0.0


def nms_across_features(all_boxes, iou_thresh=0.3):
    """all_boxes: list of (x0,y0,x1,y1,score,feature_name). Greedy NMS -
    highest similarity wins when boxes from different features overlap."""
    boxes_sorted = sorted(all_boxes, key=lambda b: -b[4])
    kept = []
    for b in boxes_sorted:
        if all(iou(b, k) < iou_thresh for k in kept):
            kept.append(b)
    return kept


def localize_features_in_query(
    model, img, descriptors, threshold, percentile, min_area_patches, iou_thresh, max_side
):
    patch_tokens, grid_shape, orig_size = embed_patches(model, img, max_side)
    all_boxes = []
    for fname, descriptor in descriptors.items():
        heatmap = similarity_heatmap(patch_tokens, grid_shape, descriptor)
        cutoff = np.percentile(heatmap, percentile) if percentile is not None else threshold
        boxes = heatmap_to_boxes(heatmap, orig_size, grid_shape, cutoff, min_area_patches)
        for (x0, y0, x1, y1, score) in boxes:
            all_boxes.append((x0, y0, x1, y1, score, fname))
    return nms_across_features(all_boxes, iou_thresh)


def draw_boxes(img: Image.Image, boxes, out_path: Path):
    cvimg = cv2.cvtColor(np.array(img.convert("RGB")), cv2.COLOR_RGB2BGR)
    rng = np.random.default_rng(0)
    colors = {}
    for (x0, y0, x1, y1, score, fname) in boxes:
        if fname not in colors:
            colors[fname] = tuple(int(c) for c in rng.integers(60, 255, size=3))
        color = colors[fname]
        p0, p1 = (int(x0), int(y0)), (int(x1), int(y1))
        cv2.rectangle(cvimg, p0, p1, color, 2)
        label = f"{fname} {score:.2f}"
        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
        cv2.rectangle(cvimg, (p0[0], max(0, p0[1] - th - 6)), (p0[0] + tw + 4, p0[1]), color, -1)
        cv2.putText(
            cvimg, label, (p0[0] + 2, max(10, p0[1] - 4)),
            cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 1, cv2.LINE_AA,
        )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out_path), cvimg)


def main():
    parser = argparse.ArgumentParser(description="Localize reference features inside query images via DINOv2 patch similarity")
    parser.add_argument("--query_dir", required=True, help="Directory of raw drone images")
    parser.add_argument("--ref_dir", required=True, help="Flat directory of '<feature_name>_<instance_index>.jpg' reference images")
    parser.add_argument("--out_dir", default="./localized", help="Where to save annotated images")
    parser.add_argument("--eval", action="store_true", help="Parse the ground-truth feature name from each query filename (same naming convention as reference images) and report whether it was detected")
    parser.add_argument("--model", default="dinov2_vits14", choices=["dinov2_vits14", "dinov2_vitb14", "dinov2_vitl14", "dinov2_vitg14"])
    parser.add_argument("--threshold", type=float, default=0.55, help="Fixed cosine similarity cutoff (ignored if --percentile is set)")
    parser.add_argument("--percentile", type=float, default=None, help="If set, use this per-image/per-feature percentile of the heatmap as the cutoff instead of --threshold (e.g. 97)")
    parser.add_argument("--min_area_patches", type=int, default=2, help="Discard connected components smaller than this many patches")
    parser.add_argument("--iou_thresh", type=float, default=0.3, help="IoU threshold for cross-feature NMS")
    parser.add_argument("--max_side", type=int, default=798, help="Cap on the longer resized side (must stay a multiple of 14 after rounding); only relevant when --downscale_size 0")
    parser.add_argument("--downscale_size", type=int, default=128, help="Square operational resolution applied to reference AND query images before embedding (128x128 is a hard contest constraint applying at every stage - do not change for a real run). Set to 0 to disable and localize at native resolution instead, for local ablation/debugging comparisons only.")
    parser.add_argument(
        "--mask_dir",
        default=None,
        help="Directory containing reference masks named <image_stem>_mask.png"
    )
    args = parser.parse_args()

    print(f"Device: {DEVICE}")
    print(f"Loading {args.model}...")
    model = load_model(args.model)

    print("Building reference descriptors...")
    descriptors = load_reference_descriptors(args.ref_dir, model, args.max_side, args.downscale_size, args.mask_dir)
    print(f"  {len(descriptors)} features: {list(descriptors.keys())}")

    out_dir = Path(args.out_dir)
    query_paths = sorted(p for p in Path(args.query_dir).glob("*") if p.suffix.lower() in IMG_EXTS)
    if not query_paths:
        raise FileNotFoundError(f"No images found in {args.query_dir}")

    total, correct = 0, 0
    for qp in query_paths:
        img = load_image(qp, args.downscale_size)
        boxes = localize_features_in_query(
            model, img, descriptors,
            threshold=args.threshold,
            percentile=args.percentile,
            min_area_patches=args.min_area_patches,
            iou_thresh=args.iou_thresh,
            max_side=args.max_side,
        )
        print(f"{qp.name}: {len(boxes)} detections")
        for (x0, y0, x1, y1, score, fname) in boxes:
            print(f"  {fname}  score={score:.3f}  box=({x0:.0f},{y0:.0f},{x1:.0f},{y1:.0f})")
        if args.eval:
            gt = parse_feature_name(qp)
            detected_names = {b[5] for b in boxes}
            hit = gt in detected_names
            total += 1
            correct += int(hit)
            print(f"  ground truth={gt}  {'HIT' if hit else 'MISS'}")
        draw_boxes(img, boxes, out_dir / qp.name)

    if args.eval and total:
        print(f"\nEval: {correct}/{total} query images had their ground-truth feature detected ({100 * correct / total:.1f}%)")
    print(f"Annotated images written to {out_dir}/")


if __name__ == "__main__":
    main()