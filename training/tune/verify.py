#!/usr/bin/env python3
"""Generate boxed and zoomed verification previews for all non-empty YOLO labels."""

import sys
from pathlib import Path
from typing import Any

# pylint: disable=import-error
import cv2

# pylint: enable=import-error

IMAGES_DIR = Path("images")
LABELS_DIR = Path("labels")
VERIFY_DIR = Path("verify")
IMAGE_EXTENSIONS = (".jpg", ".jpeg", ".png")
RED_BGR = (0, 0, 255)


def find_matching_image(base: str) -> Path | None:
    """Find image in IMAGES_DIR matching the label stem across common extensions."""
    for ext in IMAGE_EXTENSIONS:
        candidate = IMAGES_DIR / f"{base}{ext}"
        if candidate.is_file():
            return candidate
    return None


def _yolo_to_xyxy(
    xc: float, yc: float, bw: float, bh: float, wh: tuple[int, int]
) -> tuple[int, int, int, int]:
    """Convert normalized YOLO box center/size into clamped pixel (x1, y1, x2, y2)."""
    w, h = wh
    return (
        max(0, int(round((xc - bw / 2.0) * w))),
        max(0, int(round((yc - bh / 2.0) * h))),
        min(w - 1, int(round((xc + bw / 2.0) * w))),
        min(h - 1, int(round((yc + bh / 2.0) * h))),
    )


# pylint: disable=no-member
def _save_zoom_crop(
    annotated: Any,
    box: tuple[int, int, int, int],
    stem: str,
    box_idx: int,
) -> None:
    """Save a padded zoom crop around a drawn bounding box."""
    x1, y1, x2, y2 = box
    h, w = annotated.shape[:2]
    pad_x = max(120, int((x2 - x1) * 1.5))
    pad_y = max(120, int((y2 - y1) * 0.8))
    suffix = f"_zoom_{box_idx}" if box_idx > 1 else "_zoom"
    crop = annotated[
        max(0, y1 - pad_y) : min(h, y2 + pad_y),
        max(0, x1 - pad_x) : min(w, x2 + pad_x),
    ]
    cv2.imwrite(str(VERIFY_DIR / f"{stem}{suffix}.jpg"), crop)


def _draw_box_and_zoom(
    annotated: Any,
    raw_line: str,
    stem: str,
    box_idx: int,
    style: tuple[int, float],
) -> bool:
    """Draw one YOLO box onto annotated image and save a zoomed preview; return True if drawn."""
    parts = raw_line.split()
    if len(parts) < 5:
        return False

    thickness, font_scale = style
    cls_id = int(float(parts[0]))
    xc, yc, bw, bh = map(float, parts[1:5])
    box = _yolo_to_xyxy(xc, yc, bw, bh, (annotated.shape[1], annotated.shape[0]))

    cv2.rectangle(annotated, (box[0], box[1]), (box[2], box[3]), RED_BGR, thickness)
    cv2.putText(
        annotated,
        f"prey ({cls_id})",
        (box[0], max(box[1] - 10, 25)),
        cv2.FONT_HERSHEY_SIMPLEX,
        font_scale,
        RED_BGR,
        thickness,
        cv2.LINE_AA,
    )
    _save_zoom_crop(annotated, box, stem, box_idx)
    return True


def _process_label_file(lbl_path: Path) -> None:
    """Render boxed and zoomed preview images for a single non-empty label file."""
    lines = [
        line.strip()
        for line in lbl_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    if not lines:
        return

    img_path = find_matching_image(lbl_path.stem)
    if img_path is None:
        print(f"Skipping {lbl_path.name}: no matching image in {IMAGES_DIR}")
        return

    img = cv2.imread(str(img_path), cv2.IMREAD_COLOR)
    if img is None:
        print(f"Skipping {img_path.name}: failed to decode image")
        return

    annotated = img.copy()
    style = (
        max(2, int(round(img.shape[1] / 640))),
        max(0.6, img.shape[1] / 1600.0),
    )
    boxes_drawn = 0

    for raw_line in lines:
        if _draw_box_and_zoom(
            annotated, raw_line, lbl_path.stem, boxes_drawn + 1, style
        ):
            boxes_drawn += 1

    if boxes_drawn > 0:
        out_path = VERIFY_DIR / f"{lbl_path.stem}_boxed.jpg"
        cv2.imwrite(str(out_path), annotated)
        print(
            f"Verified {img_path.name} "
            f"({img.shape[1]}x{img.shape[0]}, {boxes_drawn} box(es)) -> {out_path}"
        )


def main() -> None:
    """Iterate over all label files and generate verification previews."""
    VERIFY_DIR.mkdir(parents=True, exist_ok=True)
    for lbl_path in sorted(LABELS_DIR.glob("*.txt")):
        _process_label_file(lbl_path)


# pylint: enable=no-member


if __name__ == "__main__":
    sys.exit(main())
