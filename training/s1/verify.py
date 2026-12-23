#!/usr/bin/env python3
"""Render boxed verification previews for Stage 1 cat/dog (15/16) labels."""

# pylint: disable=import-error,wrong-import-position,no-member
import sys
from pathlib import Path
from typing import Any

import cv2

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
import config  # noqa: E402

# pylint: enable=import-error,wrong-import-position

IMAGES_DIR = Path("../tune/images")
LABELS_DIR = Path("labels")
VERIFY_DIR = Path("verify")
IMAGE_EXTENSIONS = (".jpg", ".jpeg", ".png")
CYAN_BGR = (238, 211, 34)
AMBER_BGR = (36, 191, 251)


def _find_matching_image(stem: str) -> Path | None:
    """Find image in IMAGES_DIR matching the label stem across common extensions."""
    for ext in IMAGE_EXTENSIONS:
        candidate = IMAGES_DIR / f"{stem}{ext}"
        if candidate.is_file():
            return candidate
    return None


def _yolo_to_pixel_rect(
    vals: list[float], wh: tuple[int, int]
) -> tuple[int, int, int, int]:
    """Convert [xc, yc, bw, bh] normalized coordinates into clamped pixel xyxy."""
    w, h = wh
    return (
        max(0, int(round((vals[0] - vals[2] / 2.0) * w))),
        max(0, int(round((vals[1] - vals[3] / 2.0) * h))),
        min(w - 1, int(round((vals[0] + vals[2] / 2.0) * w))),
        min(h - 1, int(round((vals[1] + vals[3] / 2.0) * h))),
    )


def _draw_box(annotated: Any, raw_line: str, style: tuple[int, float]) -> bool:
    """Draw one Stage 1 YOLO box onto annotated image; return True if drawn."""
    parts = raw_line.split()
    if len(parts) < 5:
        return False

    cls_id = int(float(parts[0]))
    rect = _yolo_to_pixel_rect(
        [float(v) for v in parts[1:5]], (annotated.shape[1], annotated.shape[0])
    )
    color = AMBER_BGR if cls_id == 16 else CYAN_BGR
    label = f"{config.stage1_classes.get(cls_id, 'animal')} ({cls_id})"
    cv2.rectangle(annotated, (rect[0], rect[1]), (rect[2], rect[3]), color, style[0])
    cv2.putText(
        annotated,
        label,
        (rect[0], max(rect[1] - 10, 25)),
        cv2.FONT_HERSHEY_SIMPLEX,
        style[1],
        color,
        style[0],
        cv2.LINE_AA,
    )
    return True


def main() -> int:
    """Iterate over Stage 1 label files and render boxed verification images."""
    VERIFY_DIR.mkdir(parents=True, exist_ok=True)
    rendered = 0
    for lbl_path in sorted(LABELS_DIR.glob("*.txt")):
        lines = [
            ln.strip()
            for ln in lbl_path.read_text(encoding="utf-8").splitlines()
            if ln.strip()
        ]
        if not lines:
            continue
        img_path = _find_matching_image(lbl_path.stem)
        if img_path is None:
            continue
        img = cv2.imread(str(img_path), cv2.IMREAD_COLOR)
        if img is None:
            continue
        annotated = img.copy()
        style = (
            max(2, int(round(img.shape[1] / 640))),
            max(0.6, img.shape[1] / 1600.0),
        )
        drawn = sum(1 for ln in lines if _draw_box(annotated, ln, style))
        if drawn > 0:
            out_path = VERIFY_DIR / f"{lbl_path.stem}_boxed.jpg"
            cv2.imwrite(str(out_path), annotated)
            rendered += 1
            print(f"Verified {img_path.name} ({drawn} box(es)) -> {out_path}")

    print(f"Rendered {rendered} verification image(s) in {VERIFY_DIR.resolve()}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
