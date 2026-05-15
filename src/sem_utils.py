from __future__ import annotations

from pathlib import Path
import re

import cv2
import numpy as np
import tifffile


SEM_FILENAME_RE = re.compile(
    r"(?P<side>TOP|LEFT|top|left)_(?P<specimen>\d+)_(?P<magnification>\d+)(?:x|X|×)",
)

DEFAULT_SCALE_UM_PER_PX = {
    70: 500.0 / 258.0,
    200: 500.0 / 366.0,
}


def parse_sem_filename(filename: str) -> dict[str, object]:
    match = SEM_FILENAME_RE.search(Path(filename).name)
    if not match:
        raise ValueError(f"Could not parse SEM filename: {filename}")

    side = match.group("side").upper()
    specimen = int(match.group("specimen"))
    magnification = int(match.group("magnification"))

    return {
        "side": side,
        "specimen_number": specimen,
        "specimen_id": f"{side}_{specimen}",
        "magnification": magnification,
    }


def guess_scale_um_per_px(filename: str) -> float | None:
    try:
        meta = parse_sem_filename(filename)
    except ValueError:
        return None
    return DEFAULT_SCALE_UM_PER_PX.get(int(meta["magnification"]))


def normalize_to_uint8(image: np.ndarray) -> np.ndarray:
    if image.ndim == 3:
        image = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

    if image.dtype == np.uint8:
        return image

    image = image.astype(np.float32)
    min_val = float(np.min(image))
    max_val = float(np.max(image))
    if max_val <= min_val:
        return np.zeros_like(image, dtype=np.uint8)

    scaled = (image - min_val) / (max_val - min_val)
    return np.clip(scaled * 255.0, 0.0, 255.0).astype(np.uint8)


def load_sem_image(image_path: str | Path) -> np.ndarray:
    image_path = Path(image_path)
    suffix = image_path.suffix.lower()

    if suffix in {".tif", ".tiff"}:
        image = tifffile.imread(image_path)
    else:
        image = cv2.imread(str(image_path), cv2.IMREAD_ANYDEPTH | cv2.IMREAD_ANYCOLOR)
        if image is None:
            raise FileNotFoundError(f"Could not read image: {image_path}")

    if image.ndim == 3 and image.shape[-1] == 3:
        image = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

    return normalize_to_uint8(image)


def ensure_color(image: np.ndarray) -> np.ndarray:
    if image.ndim == 2:
        return cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
    return image.copy()


def list_supported_images(folder: str | Path) -> list[Path]:
    folder = Path(folder)
    return sorted(
        path
        for path in folder.iterdir()
        if path.is_file() and path.suffix.lower() in {".png", ".tif", ".tiff", ".jpg", ".jpeg"}
    )

