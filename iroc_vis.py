import argparse
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as F
import torchvision.transforms as T
from PIL import Image

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}

PATCH_SIZE = 14

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


def load_model(model_name="dinov2_vits14"):
    model = torch.hub.load("facebookresearch/dinov2", model_name)
    model.eval().to(DEVICE)
    return model


def downscale_to_128(img):
    return img.convert("RGB").resize((128, 128), Image.LANCZOS)


def get_transform():
    return T.Compose([
        T.Resize((224, 224)),
        T.ToTensor(),
        T.Normalize(IMAGENET_MEAN, IMAGENET_STD)
    ])


@torch.no_grad()
def extract_patch_tokens(model, img):
    transform = get_transform()

    x = transform(img).unsqueeze(0).to(DEVICE)

    out = model.forward_features(x)

    patches = out["x_norm_patchtokens"][0]

    patches = F.normalize(patches, dim=-1)

    patches = patches.cpu().numpy()

    n = patches.shape[0]

    grid = int(np.sqrt(n))

    return patches, grid, grid


def load_reference_patches(model, ref_dir):
    refs = {}

    for path in sorted(Path(ref_dir).glob("*")):

        if path.suffix.lower() not in IMG_EXTS:
            continue

        img = Image.open(path)
        img = downscale_to_128(img)

        patches, _, _ = extract_patch_tokens(model, img)

        refs[path.stem] = patches

        print(
            f"Loaded {path.name} "
            f"({patches.shape[0]} patches)"
        )

    return refs


def compute_heatmap(query_patches, ref_patches):

    sims = query_patches @ ref_patches.T

    heatmap = sims.max(axis=1)

    return heatmap


def normalize_heatmap(h):

    h = h.copy()

    h -= h.min()

    h /= (h.max() + 1e-8)

    return h


def save_heatmap_visualizations(
    heatmap,
    original_img,
    save_prefix
):

    original = np.array(original_img)

    h, w = original.shape[:2]

    heatmap_img = cv2.resize(
        heatmap,
        (w, h),
        interpolation=cv2.INTER_CUBIC
    )

    raw = (255 * heatmap_img).astype(np.uint8)

    cv2.imwrite(
        str(save_prefix) + "_raw.png",
        raw
    )

    color = cv2.applyColorMap(
        raw,
        cv2.COLORMAP_JET
    )

    cv2.imwrite(
        str(save_prefix) + "_color.png",
        color
    )

    overlay = cv2.addWeighted(
        cv2.cvtColor(original, cv2.COLOR_RGB2BGR),
        0.5,
        color,
        0.5,
        0
    )

    cv2.imwrite(
        str(save_prefix) + "_overlay.png",
        overlay
    )


@torch.no_grad()
def process_query(
    model,
    query_path,
    reference_patches,
    output_dir
):

    img = Image.open(query_path)

    img = downscale_to_128(img)

    query_patches, Hp, Wp = extract_patch_tokens(
        model,
        img
    )

    query_out_dir = (
        Path(output_dir)
        / query_path.stem
    )

    query_out_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    print(f"\nQuery: {query_path.name}")

    for ref_name, ref_patches in reference_patches.items():

        heatmap = compute_heatmap(
            query_patches,
            ref_patches
        )

        print(
            f"  {ref_name}"
            f"  max={heatmap.max():.4f}"
            f"  mean={heatmap.mean():.4f}"
        )

        heatmap = heatmap.reshape(Hp, Wp)

        heatmap = normalize_heatmap(
            heatmap
        )

        save_heatmap_visualizations(
            heatmap,
            img,
            query_out_dir / ref_name
        )


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--query_dir",
        required=True
    )

    parser.add_argument(
        "--ref_dir",
        required=True
    )

    parser.add_argument(
        "--out_dir",
        default="heatmaps_ref"
    )

    parser.add_argument(
        "--model",
        default="dinov2_vits14",
        choices=[
            "dinov2_vits14",
            "dinov2_vitb14",
            "dinov2_vitl14",
            "dinov2_vitg14"
        ]
    )

    args = parser.parse_args()

    print("Loading model...")
    model = load_model(args.model)

    print("\nLoading references...")
    reference_patches = load_reference_patches(
        model,
        args.ref_dir
    )

    query_paths = sorted(
        p for p in Path(args.query_dir).glob("*")
        if p.suffix.lower() in IMG_EXTS
    )

    for qp in query_paths:

        process_query(
            model,
            qp,
            reference_patches,
            args.out_dir
        )

    print(
        f"\nDone. Heatmaps saved to "
        f"{args.out_dir}/"
    )


if __name__ == "__main__":
    main()