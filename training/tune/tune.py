"""Fine-tune best.pt on full-frame + Stage 1 cat-crop images and export to OpenVINO IR."""

import shutil
from datetime import datetime, timezone
from pathlib import Path

# pylint: disable=import-error
import cv2
import yaml
from ultralytics import YOLO

# pylint: enable=import-error

BASE_WEIGHTS = Path("../runs/detect/prey_runs/yolo11_prey/weights/best.pt")
CAT_GATE_WEIGHTS = Path(
    "../runs/detect/prey_runs/yolo11_prey/weights/yolo26s_int8_openvino_model"
)
OPENVINO_OUT_DIR = Path(
    "../runs/detect/prey_runs/yolo11_prey/weights/best_openvino_model"
)
DATASET_DIR = Path(".").resolve()
DATASET_YAML = DATASET_DIR / "data.yaml"
IMGSZ = 1280  # Matches 4K Reolink snapshots; keep aligned with model.predict(imgsz=...)

# Must match CascadeConfig defaults in src/vision.py
COCO_ANIMAL_CLASSES = [15, 16]
CAT_GATE_CONF = 0.20
CROP_PAD_RATIO = 0.20
CROP_PREFIX = "catcrop_"


def _parse_yolo_labels(
    label_path: Path,
) -> list[tuple[int, float, float, float, float]]:
    """Parse normalized YOLO label rows (cls, x, y, w, h) from a .txt file."""
    if not label_path.is_file():
        return []
    rows: list[tuple[int, float, float, float, float]] = []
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


def _remap_labels_to_crop(
    labels: list[tuple[int, float, float, float, float]],
    full_wh: tuple[int, int],
    crop_box: tuple[int, int, int, int],
) -> list[str]:
    """Remap full-frame normalized boxes into crop-local normalized YOLO lines."""
    fw, fh = full_wh
    cx1, cy1, cx2, cy2 = crop_box
    cw, ch = float(cx2 - cx1), float(cy2 - cy1)
    if cw <= 0.0 or ch <= 0.0:
        return []

    remapped: list[str] = []
    for cls_id, nx, ny, nw, nh in labels:
        gx = nx * fw
        gy = ny * fh
        # Only keep targets whose center lies inside the padded cat crop
        if not (cx1 <= gx <= cx2 and cy1 <= gy <= cy2):
            continue
        bx1 = max(float(cx1), (nx - nw / 2.0) * fw) - cx1
        by1 = max(float(cy1), (ny - nh / 2.0) * fh) - cy1
        bx2 = min(float(cx2), (nx + nw / 2.0) * fw) - cx1
        by2 = min(float(cy2), (ny + nh / 2.0) * fh) - cy1
        rw = (bx2 - bx1) / cw
        rh = (by2 - by1) / ch
        if rw < 0.02 or rh < 0.02:
            continue
        rx = ((bx1 + bx2) / 2.0) / cw
        ry = ((by1 + by2) / 2.0) / ch
        remapped.append(f"{cls_id} {rx:.6f} {ry:.6f} {rw:.6f} {rh:.6f}")
    return remapped


def generate_cat_crops(dataset_dir: Path, cat_weights: Path) -> None:
    """Synthesize padded Stage 1 cat crops + remapped labels alongside full-frame images."""
    images_dir = dataset_dir / "images"
    labels_dir = dataset_dir / "labels"

    # Remove stale generated crops from prior runs so re-tuning stays idempotent
    for old_file in list(images_dir.glob(f"{CROP_PREFIX}*")) + list(
        labels_dir.glob(f"{CROP_PREFIX}*")
    ):
        old_file.unlink(missing_ok=True)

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
    crop_pos = 0
    crop_neg = 0

    for img_path in base_images:
        img = cv2.imread(str(img_path))
        if img is None:
            continue
        full_h, full_w = img.shape[:2]
        base_labels = _parse_yolo_labels(labels_dir / f"{img_path.stem}.txt")

        results = cat_model.predict(
            source=img,
            classes=COCO_ANIMAL_CLASSES,
            conf=CAT_GATE_CONF,
            verbose=False,
        )
        crop_idx = 0
        for res in results or []:
            boxes = getattr(res, "boxes", None)
            if boxes is None or len(boxes) == 0:
                continue
            for x1, y1, x2, y2 in boxes.xyxy.cpu().numpy():
                pad_x = (x2 - x1) * CROP_PAD_RATIO
                pad_y = (y2 - y1) * CROP_PAD_RATIO
                cx1 = max(0, int(x1 - pad_x))
                cy1 = max(0, int(y1 - pad_y))
                cx2 = min(full_w, int(x2 + pad_x))
                cy2 = min(full_h, int(y2 + pad_y))
                if cx2 <= cx1 or cy2 <= cy1:
                    continue

                crop_stem = f"{CROP_PREFIX}{img_path.stem}_{crop_idx}"
                crop_idx += 1
                cv2.imwrite(
                    str(images_dir / f"{crop_stem}.jpg"),
                    img[cy1:cy2, cx1:cx2],
                    [int(cv2.IMWRITE_JPEG_QUALITY), 95],
                )
                remapped = _remap_labels_to_crop(
                    base_labels, (full_w, full_h), (cx1, cy1, cx2, cy2)
                )
                (labels_dir / f"{crop_stem}.txt").write_text(
                    "\n".join(remapped) + ("\n" if remapped else ""),
                    encoding="utf-8",
                )
                if remapped:
                    crop_pos += 1
                else:
                    crop_neg += 1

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
    """Save a timestamped backup of best.pt before overwriting it."""
    stamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    backup_path = weights_path.with_name(f"{weights_path.stem}_backup_{stamp}.pt")
    shutil.copy2(weights_path, backup_path)
    print(f"Backed up previous weights -> {backup_path}")


def main() -> None:
    """Generate Stage 1 crops, fine-tune best.pt, and export OpenVINO IR."""
    if not BASE_WEIGHTS.exists():
        raise FileNotFoundError(f"Base weights not found at {BASE_WEIGHTS}")

    generate_cat_crops(DATASET_DIR, CAT_GATE_WEIGHTS)
    validate_dataset(DATASET_DIR, DATASET_YAML)
    backup_existing_weights(BASE_WEIGHTS)

    # 1. Fine-tune from existing best.pt on combined full-frame + cat-crop images
    model = YOLO(str(BASE_WEIGHTS))
    results = model.train(
        data=str(DATASET_YAML),
        epochs=60,
        imgsz=IMGSZ,
        batch=4,
        rect=False,  # Handles varied snapshot + crop dimensions + mosaic augmentation
        lr0=0.0005,  # Gentle learning rate to preserve existing full-frame features
        lrf=0.01,
        freeze=10,  # Freeze backbone layers to prevent overfitting on small sample count
        mosaic=0.8,
        mixup=0.0,
        scale=0.5,
        fliplr=0.5,
        patience=20,
        project="runs/fine_tune",
        name="patio_update",
        exist_ok=True,
    )

    updated_pt = Path(results.save_dir) / "weights" / "best.pt"
    if not updated_pt.exists():
        raise FileNotFoundError(f"Fine-tuned checkpoint not found at {updated_pt}")

    # 2. Update weights/best.pt with the newly fine-tuned checkpoint
    shutil.copy2(updated_pt, BASE_WEIGHTS)
    print(f"Updated {BASE_WEIGHTS} from {updated_pt}")

    # 3. Export updated best.pt to OpenVINO IR
    finetuned_model = YOLO(str(BASE_WEIGHTS))
    exported_dir = Path(
        finetuned_model.export(
            format="openvino",
            imgsz=IMGSZ,
            half=False,
        )
    )
    print(f"Exported OpenVINO model -> {exported_dir.resolve()}")


if __name__ == "__main__":
    main()
