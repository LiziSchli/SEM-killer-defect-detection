from __future__ import annotations

import argparse
import re
import shutil
from pathlib import Path


ETD_PATTERN = re.compile(r"(?P<specimen>\d+)_ETD_(?P<magnification>\d+)(?:x|X|×)", re.IGNORECASE)
PNG_PATTERN = re.compile(
    r"(?P<side>TOP|LEFT)_(?P<specimen>\d+)MAG(?P<magnification>\d+)-",
    re.IGNORECASE,
)


def standardize_filename(filename: str, position: str | None = None) -> str | None:
    path = Path(filename)
    ext = path.suffix.lower()

    match = ETD_PATTERN.search(path.stem)
    if match:
        if position is None:
            raise ValueError("ETD-style filenames require --position TOP or LEFT.")
        specimen = int(match.group("specimen"))
        magnification = int(match.group("magnification"))
        return f"{position.upper()}_{specimen}_{magnification}x{ext}"

    match = PNG_PATTERN.search(path.name)
    if match:
        side = match.group("side").upper()
        specimen = int(match.group("specimen"))
        magnification = int(match.group("magnification"))
        return f"{side}_{specimen}_{magnification}x{ext}"

    return None


def process_directory(
    source_dir: Path,
    destination_dir: Path,
    position: str | None,
    copy_files: bool,
    dry_run: bool,
) -> tuple[int, int]:
    destination_dir.mkdir(parents=True, exist_ok=True)
    processed = 0
    skipped = 0

    for path in sorted(source_dir.iterdir()):
        if not path.is_file():
            continue

        new_name = standardize_filename(path.name, position=position)
        if new_name is None:
            skipped += 1
            continue

        target = destination_dir / new_name
        processed += 1

        if dry_run:
            print(f"[DRY RUN] {path.name} -> {target.name}")
            continue

        if copy_files:
            shutil.copy2(path, target)
        else:
            shutil.move(path, target)
        print(f"{path.name} -> {target.name}")

    return processed, skipped


def main() -> None:
    parser = argparse.ArgumentParser(description="Standardize raw SEM export filenames.")
    parser.add_argument("--source-dir", required=True, help="Directory containing incoming SEM files.")
    parser.add_argument("--destination-dir", required=True, help="Directory for cleaned output files.")
    parser.add_argument(
        "--position",
        choices=["TOP", "LEFT", "top", "left"],
        help="Required for ETD-style filenames that do not already encode view direction.",
    )
    parser.add_argument("--copy", action="store_true", help="Copy files instead of moving them.")
    parser.add_argument("--dry-run", action="store_true", help="Preview rename actions without writing files.")
    args = parser.parse_args()

    processed, skipped = process_directory(
        source_dir=Path(args.source_dir),
        destination_dir=Path(args.destination_dir),
        position=args.position,
        copy_files=args.copy,
        dry_run=args.dry_run,
    )
    print(f"Processed: {processed}")
    print(f"Skipped: {skipped}")


if __name__ == "__main__":
    main()

