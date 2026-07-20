#!/usr/bin/env python3

from pathlib import Path
import re
import argparse

# ------------------------------------------------------------------
# Map feature index -> feature name
# Edit this dictionary to match your dataset.
# ------------------------------------------------------------------
FEATURE_MAP = {
    1: "red oxide deposit",
    2: " reflective ice patch",
    3: "",
    4: "ring",
    5: "grey",
    6: "tri",
    7: "line",
    8: "ring2",
    9: "redpile"
    # Add more as needed...
}

# Matches: feature_<feature_index>_<image_index>.jpeg
PATTERN = re.compile(r"^feature_(\d+)_(\d+)\.(jpeg|jpg|png)$", re.IGNORECASE)


def rename_images(directory: Path):
    if not directory.is_dir():
        raise ValueError(f"{directory} is not a valid directory.")

    renamed = 0
    skipped = 0

    for file in directory.iterdir():
        if not file.is_file():
            continue

        match = PATTERN.match(file.name)
        if not match:
            skipped += 1
            continue

        feature_idx = int(match.group(1))
        image_idx = match.group(2)
        extension = match.group(3)

        if feature_idx not in FEATURE_MAP:
            print(f"Skipping {file.name}: no mapping for feature {feature_idx}")
            skipped += 1
            continue

        new_name = f"{FEATURE_MAP[feature_idx]}_{image_idx}.{extension}"
        new_path = file.with_name(new_name)

        if new_path.exists():
            print(f"Skipping {file.name}: {new_name} already exists.")
            skipped += 1
            continue

        print(f"{file.name} -> {new_name}")
        file.rename(new_path)
        renamed += 1

    print(f"\nDone.")
    print(f"Renamed: {renamed}")
    print(f"Skipped: {skipped}")


def main():
    parser = argparse.ArgumentParser(
        description="Rename feature_<idx>_<img>.jpeg files using a feature mapping."
    )
    parser.add_argument(
        "directory",
        type=Path,
        help="Directory containing the images.",
    )

    args = parser.parse_args()
    rename_images(args.directory)


if __name__ == "__main__":
    main()