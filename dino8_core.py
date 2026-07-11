"""
Core DINOv1-patch8 embedding/matching utilities - a parallel to
dino_patch_localization.py, built for the (new) 64x64 operational
constraint.

Why a separate module instead of editing the DINOv2 one:
  - Different torch hub repo ('facebookresearch/dino:main' vs
    'facebookresearch/dinov2') and different model names
    (dino_vits8/dino_vitb8/... vs dinov2_vits14/...).
  - Different patch size (8px vs 14px) - PATCH_SIZE is a module-level
    constant everywhere downstream (grid-size math, tier math, etc), so
    mixing the two backbones in one module invites a stale-constant bug.
  - Different feature-extraction call: DINOv2's hub wrapper exposes
    forward_features(x)["x_norm_patchtokens"] directly. DINOv1's hub
    models don't - patch tokens come from get_intermediate_layers(x, n=1),
    which returns [CLS, patch_1, ..., patch_N] and needs the CLS token
    sliced off before use.

At 64x64, patch8 gives an 8x8=64 patch grid (vs patch14's 5x5=25) - much
closer to the density the original 128x128/patch14 pipeline had (9x9=81),
which matters a lot for the tiering/patch-bank machinery built on top of
this, since those need enough real patches per tier to be meaningful.

Trade-off to keep in mind: DINOv1 is an older, generally weaker
self-supervised backbone than DINOv2 (less training data/scale, older
training recipe). Finer patches on a weaker model vs coarser patches on a
stronger one isn't a free win - worth validating empirically against your
own reference set rather than assuming smaller-patch always wins.
"""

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
PATCH_SIZE = 8  # dino_vits8 / dino_vitb8 patch size
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


def load_model(model_name: str = "dino_vits8"):
    """Load an original-DINO (v1) backbone from the facebookresearch/dino
    hub repo. Valid names: dino_vits8, dino_vitb8, dino_vits16,
    dino_vitb16 - only the /8 variants give the finer patch grid this
    module is built around; /16 is provided for completeness but behaves
    like DINOv2's patch14 problem, just with a different backbone."""
    model = torch.hub.load("facebookresearch/dino:main", model_name)
    model.eval().to(DEVICE)
    return model


def round_to_patch_multiple(x: float, patch: int = PATCH_SIZE) -> int:
    return max(patch, int(round(x / patch)) * patch)


def resized_dims(img: Image.Image, max_side: int = 448):
    """Resize preserving aspect ratio, rounding both dims to a multiple of
    PATCH_SIZE, capped so the longer side <= max_side. Default max_side is
    lower than the DINOv2 module's (798) since patch8 already gives ~4x
    the token count per unit image size - a large max_side here gets
    expensive fast for little added benefit at this operational scale."""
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
def embed_patches(model, img: Image.Image, max_side: int = 448):
    """Return (patch_tokens, (Hp, Wp), (orig_w, orig_h)).
    patch_tokens: (Hp*Wp, D) L2-normalized, row-major over the patch grid.

    Unlike DINOv2's forward_features()["x_norm_patchtokens"], DINOv1's hub
    models expose patch tokens via get_intermediate_layers(x, n=1), which
    returns a list of length n; each entry is (1, 1+N, D) - CLS token
    followed by N patch tokens. We take the last block's output and drop
    the CLS token."""
    h, w = resized_dims(img, max_side)
    transform = get_transform(h, w)
    x = transform(img.convert("RGB")).unsqueeze(0).to(DEVICE)
    feats = model.get_intermediate_layers(x, n=1)[0]  # (1, 1+N, D)
    patch_tokens = feats[0, 1:, :]  # drop CLS token -> (N, D)
    patch_tokens = F.normalize(patch_tokens, dim=-1)
    Hp, Wp = h // PATCH_SIZE, w // PATCH_SIZE
    return patch_tokens.cpu().numpy(), (Hp, Wp), img.size


def mask_patch_tokens(patch_tokens, mask, grid_shape, coverage_thresh=0.5):
    Hp, Wp = grid_shape
    mask_small = cv2.resize(mask, (Wp, Hp), interpolation=cv2.INTER_AREA)
    keep = (mask_small / 255.0) >= coverage_thresh
    keep = keep.reshape(-1)
    return patch_tokens[keep]


def downscale_to_operational(img: Image.Image, size: int) -> Image.Image:
    """Match the onboard operational resolution (now 64x64). Square
    resize, LANCZOS - same convention as the DINOv2 module."""
    return img.convert("RGB").resize((size, size), Image.LANCZOS)


def load_image(path: Path, downscale_size: int = 64) -> Image.Image:
    img = Image.open(path)
    if downscale_size and downscale_size > 0:
        img = downscale_to_operational(img, downscale_size)
    return img


FEATURE_NAME_PATTERN = re.compile(r"^(.+)_(\d+)$")


def parse_feature_name(path: Path) -> str:
    """"<feature_name>_<instance_index>.jpg" -> "<feature_name>"."""
    m = FEATURE_NAME_PATTERN.match(path.stem)
    if not m:
        raise ValueError(
            f"Filename '{path.name}' doesn't match the expected "
            f"'<feature_name>_<instance_index>' convention"
        )
    return m.group(1)


def load_reference_descriptors(ref_dir, model, max_side=448, downscale_size=64, mask_dir=None):
    """Flat directory, filenames "<feature_name>_<instance_index>.jpg".
    Descriptor = mean of all L2-normalized patch tokens from every
    reference image belonging to that feature name, re-normalized."""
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
            patches, grid_shape, _ = embed_patches(model, img, max_side)

            if mask_dir is not None:
                mask_path = Path(mask_dir) / f"{p.stem}_mask.png"
                if not mask_path.exists():
                    raise FileNotFoundError(f"Missing mask: {mask_path}")
                mask = cv2.imread(str(mask_path), cv2.IMREAD_GRAYSCALE)
                patches = mask_patch_tokens(patches, mask, grid_shape, coverage_thresh=0.5)
                print(f"{p.name}: {len(patches)} masked patches kept")

            if len(patches) == 0:
                continue
            all_patches.append(patches)
        if not all_patches:
            continue
        pooled = np.concatenate(all_patches, axis=0).mean(axis=0)
        pooled = pooled / (np.linalg.norm(pooled) + 1e-8)
        descriptors[fname] = pooled
    return descriptors


def similarity_heatmap(patch_tokens: np.ndarray, grid_shape, descriptor: np.ndarray):
    Hp, Wp = grid_shape
    sims = patch_tokens @ descriptor
    return sims.reshape(Hp, Wp)


def heatmap_to_boxes(heatmap, orig_size, grid_shape, threshold, min_area_patches=2):
    Hp, Wp = grid_shape
    orig_w, orig_h = orig_size
    mask = (heatmap >= threshold).astype(np.uint8)
    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    boxes = []
    for lbl in range(1, num_labels):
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
    boxes_sorted = sorted(all_boxes, key=lambda b: -b[4])
    kept = []
    for b in boxes_sorted:
        if all(iou(b, k) < iou_thresh for k in kept):
            kept.append(b)
    return kept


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