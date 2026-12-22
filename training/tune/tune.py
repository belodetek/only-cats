#!/usr/bin/env python3
"""Fine-tune base weights on full-frame + Stage 1 cat-crop images and export to OpenVINO IR."""

import argparse
import shutil
import sys
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

# pylint: disable=import-error,wrong-import-position
import cv2
import yaml
from ultralytics import YOLO

REPO_ROOT = next(
    (
        p
        for p in Path(__file__).resolve().parents
        if (p / "src" / "config.py").is_file()
    ),
    None,
)
if REPO_ROOT and str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))

import config

# pylint: enable=import-error,wrong-import-position

DEFAULT_BASE_WEIGHTS = Path("../runs/detect/prey_runs/yolo26s_prey/weights/best.pt")
DEFAULT_CAT_GATE_WEIGHTS = Path("../s1/yolo26s_int8_openvino_model")
DEFAULT_DATASET_DIR = Path(".").resolve()
DEFAULT_PROJECT = "runs/fine_tune"
DEFAULT_RUN_NAME = "patio_update"
DEFAULT_IMGSZ = (
    1280  # Matches 4K Reolink snapshots; keep aligned with model.predict(imgsz=...)
)

# Must match CascadeConfig defaults in src/vision.py
CAT_GATE_CONF = config.cat_conf_threshold
CROP_PAD_RATIO = 0.20
MIN_CROP_PX = 160
CROP_PREFIX = "catcrop_"

YoloRow = tuple[int, float, float, float, float]
CropBox = tuple[int, int, int, int]


@dataclass(frozen=True)
class _CropContext:
    """Image context and target directories needed when writing a crop sample."""

    img: Any
    full_wh: tuple[int, int]
    base_labels: list[YoloRow]
    images_dir: Path
    labels_dir: Path


def parse_args() -> argparse.Namespace:
    """Parse CLI arguments for model weights, dataset, and run/project names."""
    parser = argparse.ArgumentParser(
        description="Fine-tune weights on full-frame + Stage 1 cat crops and export OpenVINO."
    )
    parser.add_argument(
        "--model",
        "-m",
        type=Path,
        default=DEFAULT_BASE_WEIGHTS,
        help="Base checkpoint (.pt) to fine-tune (default: %(default)s)",
    )
    parser.add_argument(
        "--run",
        "-r",
        default=DEFAULT_RUN_NAME,
        help="Fine-tuning run name under project (default: %(default)s)",
    )
    parser.add_argument(
        "--project",
        "-p",
        default=DEFAULT_PROJECT,
        help="Project directory for fine-tuning outputs (default: %(default)s)",
    )
    parser.add_argument(
        "--data",
        "-d",
        type=Path,
        default=DEFAULT_DATASET_DIR,
        help=(
            "Fine-tune dataset directory containing images/, labels/, and data.yaml "
            "(default: %(default)s)"
        ),
    )
    parser.add_argument(
        "--cat-weights",
        type=Path,
        default=DEFAULT_CAT_GATE_WEIGHTS,
        help="Stage 1 animal/cat detector weights for crop synthesis (default: %(default)s)",
    )
    parser.add_argument(
        "--imgsz",
        type=int,
        default=DEFAULT_IMGSZ,
        help="Training and OpenVINO export image size (default: %(default)s)",
    )
    parser.add_argument(
        "--epochs",
        type=int,
        default=60,
        help="Number of fine-tuning epochs (default: %(default)s)",
    )
    parser.add_argument(
        "--batch",
        type=int,
        default=4,
        help="Batch size for fine-tuning (default: %(default)s)",
    )
    parser.add_argument(
        "--device",
        default="mps",
        help="Training device, e.g., mps, cpu, or 0 (default: %(default)s)",
    )
    return parser.parse_args()


def _parse_yolo_labels(label_path: Path) -> list[YoloRow]:
    """Parse normalized YOLO label rows (cls, x, y, w, h) from a .txt file."""
    if not label_path.is_file():
        return []
    rows: list[YoloRow] = []
    for line in label_path.read_text(encoding="utf-8").splitlines():
        parts = line.strip().split()
        if len(parts) != 5:
            continue
        rows.append(
            (
                int(parts[0]),
                float(parts[1]),
                float(parts[2]),
                float(parts[3]),
                float(parts[4]),
            )
        )
    return rows


def _expand_axis_to_min(
    start: int, end: int, min_span: int, bound: int
) -> tuple[int, int]:
    """Expand a 1D interval [start, end) to at least min_span within [0, bound]."""
    span = min(bound, min_span)
    if end - start >= span:
        return start, end
    new_start = max(0, min(bound - span, ((start + end) // 2) - (span // 2)))
    return new_start, new_start + span


def _compute_crop_box(xyxy: Any, full_wh: tuple[int, int]) -> CropBox | None:
    """Compute padded Stage 1 crop box matching vision._pad_crop_box."""
    full_w, full_h = full_wh
    cx1, cx2 = _expand_axis_to_min(
        max(0, int(xyxy[0] - (xyxy[2] - xyxy[0]) * CROP_PAD_RATIO)),
        min(full_w, int(xyxy[2] + (xyxy[2] - xyxy[0]) * CROP_PAD_RATIO)),
        MIN_CROP_PX,
        full_w,
    )
    cy1, cy2 = _expand_axis_to_min(
        max(0, int(xyxy[1] - (xyxy[3] - xyxy[1]) * CROP_PAD_RATIO)),
        min(full_h, int(xyxy[3] + (xyxy[3] - xyxy[1]) * CROP_PAD_RATIO)),
        MIN_CROP_PX,
        full_h,
    )
    return (cx1, cy1, cx2, cy2) if cx2 > cx1 and cy2 > cy1 else None


def _crop_axis_span(
    center_px: float, size_px: float, c_start: int, c_end: int
) -> tuple[float, float]:
    """Clip a 1D pixel interval to [c_start, c_end] and shift relative to c_start."""
    half = size_px / 2.0
    return (
        max(float(c_start), center_px - half) - c_start,
        min(float(c_end), center_px + half) - c_start,
    )


def _remap_single_label(
    row: YoloRow, full_wh: tuple[int, int], crop_box: CropBox
) -> str | None:
    """Remap one full-frame normalized box into crop-local normalized YOLO format."""
    gx, gy = row[1] * full_wh[0], row[2] * full_wh[1]
    if not (crop_box[0] <= gx <= crop_box[2] and crop_box[1] <= gy <= crop_box[3]):
        return None

    x1, x2 = _crop_axis_span(gx, row[3] * full_wh[0], crop_box[0], crop_box[2])
    y1, y2 = _crop_axis_span(gy, row[4] * full_wh[1], crop_box[1], crop_box[3])
    cw, ch = float(crop_box[2] - crop_box[0]), float(crop_box[3] - crop_box[1])
    if (x2 - x1) / cw < 0.02 or (y2 - y1) / ch < 0.02:
        return None

    return (
        f"{row[0]} "
        f"{((x1 + x2) / 2.0) / cw:.6f} "
        f"{((y1 + y2) / 2.0) / ch:.6f} "
        f"{(x2 - x1) / cw:.6f} {(y2 - y1) / ch:.6f}"
    )


def _remap_labels_to_crop(
    labels: list[YoloRow], full_wh: tuple[int, int], crop_box: CropBox
) -> list[str]:
    """Remap full-frame normalized boxes into crop-local normalized YOLO lines."""
    cx1, cy1, cx2, cy2 = crop_box
    if cx2 <= cx1 or cy2 <= cy1:
        return []
    remapped = [
        mapped
        for row in labels
        if (mapped := _remap_single_label(row, full_wh, crop_box)) is not None
    ]
    return remapped


def _clear_generated_crops(images_dir: Path, labels_dir: Path) -> None:
    """Remove previously generated crop images and labels for idempotent runs."""
    for old_file in list(images_dir.glob(f"{CROP_PREFIX}*")) + list(
        labels_dir.glob(f"{CROP_PREFIX}*")
    ):
        old_file.unlink(missing_ok=True)


# pylint: disable=no-member
def _write_crop_sample(ctx: _CropContext, crop_box: CropBox, out_stem: str) -> bool:
    """Save cropped JPEG and remapped YOLO label file; return True if positive."""
    cx1, cy1, cx2, cy2 = crop_box
    cv2.imwrite(
        str(ctx.images_dir / f"{out_stem}.jpg"),
        ctx.img[cy1:cy2, cx1:cx2],
        [int(cv2.IMWRITE_JPEG_QUALITY), 95],
    )
    remapped = _remap_labels_to_crop(ctx.base_labels, ctx.full_wh, crop_box)
    (ctx.labels_dir / f"{out_stem}.txt").write_text(
        "\n".join(remapped) + ("\n" if remapped else ""),
        encoding="utf-8",
    )
    return bool(remapped)


def _crops_for_image(
    cat_model: YOLO, img_path: Path, images_dir: Path, labels_dir: Path
) -> tuple[int, int]:
    """Generate crop samples for one image and return (positive_count, negative_count)."""
    img = cv2.imread(str(img_path))
    if img is None:
        return 0, 0

    ctx = _CropContext(
        img=img,
        full_wh=(img.shape[1], img.shape[0]),
        base_labels=_parse_yolo_labels(labels_dir / f"{img_path.stem}.txt"),
        images_dir=images_dir,
        labels_dir=labels_dir,
    )
    results = cat_model.predict(
        source=img,
        classes=list(config.stage1_classes),
        conf=CAT_GATE_CONF,
        verbose=False,
    )

    seen_boxes: set[CropBox] = set()
    pos = neg = 0
    for res in results or []:
        boxes = getattr(res, "boxes", None)
        if boxes is None or len(boxes) == 0:
            continue
        for xyxy in boxes.xyxy.cpu().numpy():
            crop_box = _compute_crop_box(xyxy, ctx.full_wh)
            if crop_box is None or crop_box in seen_boxes:
                continue
            seen_boxes.add(crop_box)
            stem = f"{CROP_PREFIX}{img_path.stem}_{len(seen_boxes) - 1}"
            if _write_crop_sample(ctx, crop_box, stem):
                pos += 1
            else:
                neg += 1
    return pos, neg


def generate_cat_crops(dataset_dir: Path, cat_weights: Path) -> None:
    """Synthesize padded Stage 1 cat crops + remapped labels alongside full-frame images."""
    images_dir = dataset_dir / "images"
    labels_dir = dataset_dir / "labels"
    _clear_generated_crops(images_dir, labels_dir)

    if not cat_weights.exists():
        print(
            f"Stage 1 cat weights not found at {cat_weights}; skipping crop generation."
        )
        return

    base_images = sorted(
        p
        for p in images_dir.iterdir()
        if p.suffix.lower() in {".jpg", ".jpeg", ".png"}
        and not p.name.startswith(CROP_PREFIX)
    )
    if not base_images:
        return

    cat_model = YOLO(str(cat_weights), task="detect")
    crop_pos = crop_neg = 0
    for img_path in base_images:
        d_pos, d_neg = _crops_for_image(cat_model, img_path, images_dir, labels_dir)
        crop_pos += d_pos
        crop_neg += d_neg

    print(
        f"Generated {crop_pos + crop_neg} Stage 1 cat crops "
        f"({crop_pos} positive with prey, {crop_neg} negative cat-only)"
    )


def validate_dataset(dataset_dir: Path, yaml_path: Path) -> None:
    """Ensure dataset.yaml points cleanly to fine-tune/{images,labels} and verify counts."""
    images_dir = dataset_dir / "images"
    labels_dir = dataset_dir / "labels"

    if not images_dir.is_dir() or not labels_dir.is_dir():
        raise FileNotFoundError(
            f"Expected 'images' and 'labels' directories inside {dataset_dir}"
        )

    images = [
        p for p in images_dir.iterdir() if p.suffix.lower() in {".jpg", ".jpeg", ".png"}
    ]
    if not images:
        raise ValueError(f"No images found in {images_dir}")

    positives = 0
    negatives = 0
    for img_path in images:
        lbl_path = labels_dir / f"{img_path.stem}.txt"
        if not lbl_path.exists():
            # Create empty 0-byte label file so Ultralytics explicitly treats it
            # as a background sample
            lbl_path.write_text("", encoding="utf-8")
            negatives += 1
        elif lbl_path.read_text(encoding="utf-8").strip():
            positives += 1
        else:
            negatives += 1

    print(
        f"Dataset verified: {len(images)} total images "
        f"({positives} positive with prey labels, {negatives} negative/background)"
    )

    # Ensure dataset.yaml has absolute 'path' so Ultralytics resolves it from any working directory
    existing_names = {0: "prey"}
    if yaml_path.exists():
        loaded = yaml.safe_load(yaml_path.read_text(encoding="utf-8")) or {}
        if isinstance(loaded.get("names"), dict):
            existing_names = loaded["names"]

    yaml_payload = {
        "path": str(dataset_dir),
        "train": "images",
        "val": "images",
        "names": existing_names,
    }
    yaml_path.write_text(
        yaml.safe_dump(yaml_payload, sort_keys=False), encoding="utf-8"
    )


def backup_existing_weights(weights_path: Path) -> None:
    """Save a timestamped backup of base weights before overwriting them."""
    stamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    backup_path = weights_path.with_name(f"{weights_path.stem}_backup_{stamp}.pt")
    shutil.copy2(weights_path, backup_path)
    print(f"Backed up previous weights -> {backup_path}")


def main() -> int:
    """Generate Stage 1 crops, fine-tune base weights, and export OpenVINO IR."""
    args = parse_args()
    base_weights = args.model.resolve()
    dataset_dir = args.data.resolve()
    dataset_yaml = dataset_dir / "data.yaml"

    if not base_weights.is_file():
        print(f"ERROR: Base weights not found at {base_weights}", file=sys.stderr)
        return 2

    generate_cat_crops(dataset_dir, args.cat_weights)
    validate_dataset(dataset_dir, dataset_yaml)
    backup_existing_weights(base_weights)

    # 1. Fine-tune from base weights on combined full-frame + cat-crop images
    model = YOLO(str(base_weights))
    results = model.train(
        data=str(dataset_yaml),
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        device=args.device,
        rect=False,  # Handles varied snapshot + crop dimensions + mosaic augmentation
        lr0=0.0005,  # Gentle learning rate to preserve existing full-frame features
        lrf=0.01,
        freeze=10,  # Freeze backbone layers to prevent overfitting on small sample count
        mosaic=0.8,
        mixup=0.0,
        scale=0.5,
        fliplr=0.5,
        patience=20,
        project=args.project,
        name=args.run,
        exist_ok=True,
    )

    updated_pt = Path(results.save_dir) / "weights" / "best.pt"
    if not updated_pt.is_file():
        print(
            f"ERROR: Fine-tuned checkpoint not found at {updated_pt}", file=sys.stderr
        )
        return 2

    # 2. Update base weights with the newly fine-tuned checkpoint
    shutil.copy2(updated_pt, base_weights)
    print(f"Updated {base_weights} from {updated_pt}")

    # 3. Export updated weights to OpenVINO IR
    finetuned_model = YOLO(str(base_weights))
    exported_dir = Path(
        finetuned_model.export(
            format="openvino",
            imgsz=args.imgsz,
            half=False,
        )
    )
    print(f"Exported OpenVINO model -> {exported_dir.resolve()}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
