from __future__ import annotations

import argparse
import os
import shutil
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
CACHE_DIR = PROJECT_ROOT / ".cache"
os.environ.setdefault("XDG_CACHE_HOME", str(CACHE_DIR))
os.environ.setdefault("MPLCONFIGDIR", str(CACHE_DIR / "matplotlib"))

import matplotlib.pyplot as plt
import pandas as pd
from PIL import Image

from sem_utils import list_supported_images, parse_sem_filename


def build_new_id_map(image_paths: list[Path]) -> dict[str, int]:
    top_specimens = []
    left_specimens = []

    for path in image_paths:
        meta = parse_sem_filename(path.name)
        pair = (meta["side"], int(meta["specimen_number"]))
        if meta["side"] == "TOP":
            top_specimens.append(pair)
        else:
            left_specimens.append(pair)

    top_sorted = sorted(set(top_specimens), key=lambda item: item[1])
    left_sorted = sorted(set(left_specimens), key=lambda item: item[1])

    top_map = {f"{side}_{number}": index + 1 for index, (side, number) in enumerate(top_sorted)}
    left_map = {f"{side}_{number}": index + 26 for index, (side, number) in enumerate(left_sorted)}
    return {**top_map, **left_map}


def prompt_for_labels(image_paths: list[Path], output_csv: Path, sort_dir: Path | None) -> pd.DataFrame:
    records = []
    new_id_map = build_new_id_map(image_paths)

    for image_path in image_paths:
        meta = parse_sem_filename(image_path.name)
        specimen_id = str(meta["specimen_id"])
        new_id = new_id_map[specimen_id]

        image = Image.open(image_path).convert("L")
        plt.figure(figsize=(8, 6))
        plt.imshow(image, cmap="gray")
        plt.title(f"{image_path.name} | Specimen: {specimen_id} | New ID: {new_id}")
        plt.axis("off")
        plt.show(block=False)

        label = input(f"Enter label for {image_path.name} [I/S/skip/q]: ").strip().upper()
        while label not in {"I", "S", "SKIP", "Q"}:
            print("Invalid input. Use I, S, skip, or q.")
            label = input(f"Enter label for {image_path.name} [I/S/skip/q]: ").strip().upper()

        plt.close()

        if label == "Q":
            break
        if label == "SKIP":
            continue

        records.append(
            {
                "filename": image_path.name,
                "specimen_id": specimen_id,
                "new_id": new_id,
                "manual_position_label": label,
            }
        )

        if sort_dir is not None:
            target_dir = sort_dir / label
            target_dir.mkdir(parents=True, exist_ok=True)
            shutil.copy2(image_path, target_dir / image_path.name)

    df = pd.DataFrame(records)
    output_csv.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(output_csv, index=False)
    return df


def main() -> None:
    parser = argparse.ArgumentParser(description="Manual I/S labeling helper for SEM defect images.")
    parser.add_argument("--image-dir", required=True, help="Directory containing images to review.")
    parser.add_argument("--output-csv", required=True, help="Path to save the labeling table.")
    parser.add_argument("--sort-dir", help="Optional folder where labeled images are copied into I/ and S/.")
    args = parser.parse_args()

    image_paths = list_supported_images(Path(args.image_dir))
    df = prompt_for_labels(
        image_paths=image_paths,
        output_csv=Path(args.output_csv),
        sort_dir=Path(args.sort_dir) if args.sort_dir else None,
    )
    print(df)
    print(f"Saved labels to {args.output_csv}")


if __name__ == "__main__":
    main()
