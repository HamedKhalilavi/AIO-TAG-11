"""Create real-photo manifests from development and holdout garment folders."""

import argparse
import csv
import io
from hashlib import sha256
from pathlib import Path

from PIL import Image, UnidentifiedImageError


LABELS = ("properly_displayed", "inside_out", "back_side", "poorly_positioned")
IMAGE_TYPES = {".jpg", ".jpeg", ".png", ".webp"}


def prepare_manifests(root):
    seen_groups = set()
    seen_files = set()
    manifests = {}
    for split in ("development", "holdout"):
        directory = root / split
        if not directory.is_dir():
            raise ValueError(f"Missing photo folder: {directory}")
        rows = []
        for garment in sorted(path for path in directory.iterdir() if path.is_dir()):
            group = garment.name.casefold()
            if group in seen_groups:
                raise ValueError(f"Use each garment in only one split: {garment.name}")
            seen_groups.add(group)
            for condition in sorted(path for path in garment.iterdir() if path.is_dir()):
                if condition.name not in LABELS:
                    raise ValueError(f"Unknown condition folder: {condition}")
                for image in sorted(condition.iterdir()):
                    if not image.is_file() or image.suffix.lower() not in IMAGE_TYPES:
                        continue
                    content = image.read_bytes()
                    fingerprint = sha256(content).hexdigest()
                    if fingerprint in seen_files:
                        raise ValueError(f"Duplicate image: {image}")
                    seen_files.add(fingerprint)
                    try:
                        with Image.open(io.BytesIO(content)) as photo:
                            photo.verify()
                    except (UnidentifiedImageError, OSError) as error:
                        raise ValueError(f"Unreadable image: {image}") from error
                    rows.append((image.relative_to(root).as_posix(), condition.name, group, "real_photo"))
        missing = set(LABELS) - {row[1] for row in rows}
        if missing:
            raise ValueError(f"{split} is missing photos for {', '.join(sorted(missing))}.")
        output = io.StringIO(newline="")
        writer = csv.writer(output, lineterminator="\n")
        writer.writerow(("filepath", "label", "group", "source_type"))
        writer.writerows(rows)
        manifests[split] = output.getvalue()

    for split, content in manifests.items():
        destination = root / f"{split}.csv"
        if destination.exists() and destination.read_text(encoding="utf-8") != content:
            raise ValueError(f"Existing manifest differs from this capture: {destination}")
    for split, content in manifests.items():
        destination = root / f"{split}.csv"
        if not destination.exists():
            destination.write_text(content, encoding="utf-8")
        print(destination)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("photos", type=Path, help="Directory with development and holdout folders")
    args = parser.parse_args()
    try:
        prepare_manifests(args.photos.resolve())
    except (OSError, ValueError) as error:
        parser.exit(1, f"{error}\n")


if __name__ == "__main__":
    main()
