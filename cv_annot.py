import cv2
import numpy as np
from pathlib import Path
import argparse

IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}

drawing_fg = False
drawing_bg = False
brush_size = 15
MAX_DISPLAY_SIZE = 1000


def mouse_callback(event, x, y, flags, param):
    global drawing_fg, drawing_bg, brush_size

    mask = param["mask"]
    scale = param["scale"]

    x = int(x / scale)
    y = int(y / scale)

    x = np.clip(x, 0, mask.shape[1] - 1)
    y = np.clip(y, 0, mask.shape[0] - 1)

    radius = max(1, int(brush_size / scale))

    if event == cv2.EVENT_LBUTTONDOWN:
        drawing_fg = True
        cv2.circle(mask, (x, y), radius, 255, -1)

    elif event == cv2.EVENT_RBUTTONDOWN:
        drawing_bg = True
        cv2.circle(mask, (x, y), radius, 0, -1)

    elif event == cv2.EVENT_LBUTTONUP:
        drawing_fg = False

    elif event == cv2.EVENT_RBUTTONUP:
        drawing_bg = False

    elif event == cv2.EVENT_MOUSEMOVE:

        if drawing_fg:
            cv2.circle(mask, (x, y), radius, 255, -1)

        elif drawing_bg:
            cv2.circle(mask, (x, y), radius, 0, -1)


def make_overlay(image, mask):

    overlay = image.copy()

    green = np.zeros_like(image)
    green[:, :, 1] = 255

    fg = mask > 0

    overlay[fg] = (
        0.6 * overlay[fg] +
        0.4 * green[fg]
    ).astype(np.uint8)

    return overlay


def get_display_scale(h, w):

    scale = min(
        MAX_DISPLAY_SIZE / w,
        MAX_DISPLAY_SIZE / h,
        1.0
    )

    return scale


def annotate_image(img_path, mask_dir):

    global brush_size

    image = cv2.imread(str(img_path))

    if image is None:
        print(f"Could not load {img_path}")
        return True

    h, w = image.shape[:2]

    scale = get_display_scale(h, w)

    mask_path = mask_dir / f"{img_path.stem}_mask.png"

    if mask_path.exists():

        mask = cv2.imread(
            str(mask_path),
            cv2.IMREAD_GRAYSCALE
        )

        if mask is None:
            mask = np.zeros((h, w), dtype=np.uint8)

    else:
        mask = np.zeros((h, w), dtype=np.uint8)

    state = {
        "mask": mask,
        "scale": scale
    }

    cv2.namedWindow(
        "Annotator",
        cv2.WINDOW_NORMAL
    )

    cv2.setMouseCallback(
        "Annotator",
        mouse_callback,
        state
    )

    while True:

        overlay = make_overlay(
            image,
            state["mask"]
        )

        info = (
            f"Brush={brush_size} | "
            f"LMB=paint | RMB=erase | "
            f"[ ] size | C=clear | "
            f"S=save | N=next | Q=quit"
        )

        cv2.putText(
            overlay,
            info,
            (20, 40),
            cv2.FONT_HERSHEY_SIMPLEX,
            1.0,
            (255, 255, 255),
            2
        )

        display = cv2.resize(
            overlay,
            None,
            fx=scale,
            fy=scale,
            interpolation=cv2.INTER_AREA
        )

        cv2.imshow(
            "Annotator",
            display
        )

        key = cv2.waitKey(10) & 0xFF

        if key == ord('['):
            brush_size = max(1, brush_size - 2)

        elif key == ord(']'):
            brush_size += 2

        elif key == ord('c'):
            state["mask"][:] = 0

        elif key == ord('s'):

            cv2.imwrite(
                str(mask_path),
                state["mask"]
            )

            print(f"Saved {mask_path}")

        elif key == ord('n'):

            cv2.imwrite(
                str(mask_path),
                state["mask"]
            )

            print(f"Saved {mask_path}")

            return True

        elif key == ord('q'):

            cv2.imwrite(
                str(mask_path),
                state["mask"]
            )

            print(f"Saved {mask_path}")

            return False


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--image_dir",
        required=True
    )

    parser.add_argument(
        "--mask_dir",
        default="masks"
    )

    args = parser.parse_args()

    image_dir = Path(args.image_dir)
    mask_dir = Path(args.mask_dir)

    mask_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    images = sorted([
        p for p in image_dir.iterdir()
        if p.suffix.lower() in IMG_EXTS
    ])

    if not images:
        print("No images found.")
        return

    for img_path in images:

        print(f"\nAnnotating {img_path.name}")

        cont = annotate_image(
            img_path,
            mask_dir
        )

        if not cont:
            break

    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()