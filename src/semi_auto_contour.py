from __future__ import annotations

import argparse
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

from sem_utils import ensure_color, guess_scale_um_per_px, list_supported_images, load_sem_image


WINDOW_NAME = "SEM Defect Contour Review"


def draw_polygon(image: np.ndarray) -> tuple[np.ndarray, list[tuple[int, int]]]:
    mask = np.zeros(image.shape[:2], dtype=np.uint8)
    preview = image.copy()
    points: list[tuple[int, int]] = []

    def on_mouse(event, x, y, _flags, _param) -> None:
        nonlocal preview
        if event == cv2.EVENT_LBUTTONDOWN:
            points.append((x, y))
            preview = image.copy()
            for idx in range(1, len(points)):
                cv2.line(preview, points[idx - 1], points[idx], (255, 0, 0), 2)
            for point in points:
                cv2.circle(preview, point, 3, (255, 0, 0), -1)

    cv2.namedWindow(WINDOW_NAME)
    cv2.setMouseCallback(WINDOW_NAME, on_mouse)

    while True:
        cv2.imshow(WINDOW_NAME, preview)
        key = cv2.waitKey(1) & 0xFF

        if key == 27:
            return mask, []
        if key == ord("z") and points:
            points.pop()
            preview = image.copy()
            for idx in range(1, len(points)):
                cv2.line(preview, points[idx - 1], points[idx], (255, 0, 0), 2)
            for point in points:
                cv2.circle(preview, point, 3, (255, 0, 0), -1)
        if key == 13 and len(points) > 2:
            polygon = np.array(points, dtype=np.int32)
            cv2.fillPoly(mask, [polygon], 255)
            return mask, points


def detect_candidate_contour(gray_image: np.ndarray, roi_mask: np.ndarray) -> np.ndarray | None:
    masked = cv2.bitwise_and(gray_image, gray_image, mask=roi_mask)
    blurred = cv2.GaussianBlur(masked, (5, 5), 0)
    edges = cv2.Canny(blurred, 50, 150)
    closed = cv2.morphologyEx(edges, cv2.MORPH_CLOSE, np.ones((5, 5), dtype=np.uint8))
    contours, _ = cv2.findContours(closed, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    if not contours:
        return None
    return max(contours, key=cv2.contourArea)


def contour_record(image_name: str, contour: np.ndarray) -> dict[str, float | int | str | None]:
    area_px = float(cv2.contourArea(contour))
    perimeter_px = float(cv2.arcLength(contour, True))
    x, y, w, h = cv2.boundingRect(contour)
    moments = cv2.moments(contour)
    centroid_x = float(moments["m10"] / moments["m00"]) if moments["m00"] else None
    centroid_y = float(moments["m01"] / moments["m00"]) if moments["m00"] else None
    scale = guess_scale_um_per_px(image_name)

    record: dict[str, float | int | str | None] = {
        "filename": image_name,
        "contour_area_px": area_px,
        "contour_perimeter_px": perimeter_px,
        "bbox_x": int(x),
        "bbox_y": int(y),
        "bbox_w": int(w),
        "bbox_h": int(h),
        "centroid_x": centroid_x,
        "centroid_y": centroid_y,
        "um_per_px": scale,
    }
    if scale is not None:
        record["contour_area_um2"] = area_px * (scale ** 2)
        record["contour_perimeter_um"] = perimeter_px * scale
    else:
        record["contour_area_um2"] = None
        record["contour_perimeter_um"] = None
    return record


def process_image(image_path: Path, output_dir: Path) -> dict[str, float | int | str | None] | None:
    gray_image = load_sem_image(image_path)
    enhanced = cv2.createCLAHE(clipLimit=4.0, tileGridSize=(8, 8)).apply(gray_image)
    display = ensure_color(enhanced)

    while True:
        print(f"\nReviewing {image_path.name}")
        print("Left click: add points | z: undo point | Enter: finish rough polygon | Esc: skip")
        mask, points = draw_polygon(display)

        if len(points) < 3:
            print("Skipped.")
            cv2.destroyAllWindows()
            return None

        hand_contour = cv2.approxPolyDP(np.array(points, dtype=np.int32), epsilon=2, closed=True)
        auto_contour = detect_candidate_contour(enhanced, mask)

        review = display.copy()
        cv2.polylines(review, [hand_contour], isClosed=True, color=(255, 0, 0), thickness=2, lineType=cv2.LINE_AA)
        if auto_contour is not None:
            cv2.polylines(review, [auto_contour], isClosed=True, color=(0, 255, 255), thickness=2, lineType=cv2.LINE_AA)
        else:
            print("No auto contour found inside the selected region.")

        cv2.imshow(WINDOW_NAME, review)
        print("Enter: accept auto contour | n: keep hand contour | r: redraw | Esc: skip")
        key = cv2.waitKey(0) & 0xFF

        if key == ord("r"):
            continue
        if key == 27:
            cv2.destroyAllWindows()
            return None

        final_contour = auto_contour if key == 13 and auto_contour is not None else hand_contour
        final_overlay = display.copy()
        cv2.polylines(final_overlay, [hand_contour], isClosed=True, color=(255, 0, 0), thickness=2, lineType=cv2.LINE_AA)
        cv2.polylines(final_overlay, [final_contour], isClosed=True, color=(0, 255, 255), thickness=2, lineType=cv2.LINE_AA)

        output_path = output_dir / f"{image_path.stem}_annotated.png"
        cv2.imwrite(str(output_path), final_overlay)
        cv2.destroyAllWindows()
        print(f"Saved overlay: {output_path}")
        return contour_record(image_path.name, final_contour)


def main() -> None:
    parser = argparse.ArgumentParser(description="Semi-automated contour refinement for SEM defect images.")
    parser.add_argument("--input-dir", required=True, help="Folder containing SEM images.")
    parser.add_argument("--output-dir", required=True, help="Folder for annotated outputs and CSV metadata.")
    args = parser.parse_args()

    input_dir = Path(args.input_dir)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    records = []
    for image_path in list_supported_images(input_dir):
        record = process_image(image_path, output_dir)
        if record is not None:
            records.append(record)

    if records:
        df = pd.DataFrame(records)
        csv_path = output_dir / "contour_metrics.csv"
        df.to_csv(csv_path, index=False)
        print(f"Saved contour metrics: {csv_path}")


if __name__ == "__main__":
    main()

