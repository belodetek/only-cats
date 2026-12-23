#!/usr/bin/env python3
"""Fine-tune Stage 1 YOLO26s cat/dog detector on porch captures and export OpenVINO."""

# pylint: disable=import-error,wrong-import-position
import argparse
import os
import shutil
import sys
from pathlib import Path

import torch
import yaml
from ultralytics import YOLO

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
import config  # noqa: E402

# pylint: enable=import-error,wrong-import-position

DEFAULT_BASE_MODEL = "yolo26s.pt"
DEFAULT_IMAGES_DIR = Path("../tune/images")
DEFAULT_LABELS_DIR = Path("labels")
DEFAULT_DATASET_DIR = Path("dataset")
DEFAULT_OUTPUT_DIR = Path("weights/yolo26s_openvino_model")
DEFAULT_PROJECT = "runs/s1_tune"
DEFAULT_RUN_NAME = "porch_cat_gate"
CROP_PREFIX = "catcrop_"
ALLOWED_EXTS = {".jpg", ".jpeg", ".png"}


def _default_device() -> str:
    """Select MPS on Apple Silicon, CUDA if available, otherwise CPU."""
    if torch.backends.mps.is_available():
        return "mps"
    if torch.cuda.is_available():
        return "0"
    return "cpu"


def parse_args() -> argparse.Namespace:
    """Parse CLI arguments for Stage 1 fine-tuning and OpenVINO export."""
    parser = argparse.ArgumentParser(
        description="Fine-tune Stage 1 YOLO26s on porch captures and export OpenVINO."
    )
    parser.add_argument(
        "--model",
        "-m",
        default=DEFAULT_BASE_MODEL,
        help="Base COCO YOLO checkpoint preserving 80-class head (default: %(default)s)",
    )
    parser.add_argument(
        "--images",
        type=Path,
        default=DEFAULT_IMAGES_DIR,
        help="Full-frame source images directory (default: %(default)s)",
    )
    parser.add_argument(
        "--labels",
        type=Path,
        default=DEFAULT_LABELS_DIR,
        help="Stage 1 YOLO labels directory (default: %(default)s)",
    )
    parser.add_argument(
        "--output",
        "-o",
        type=Path,
        default=DEFAULT_OUTPUT_DIR,
        help="Destination *_openvino_model directory (default: %(default)s)",
    )
    parser.add_argument(
        "--project",
        "-p",
        default=DEFAULT_PROJECT,
        help="Training output project directory (default: %(default)s)",
    )
    parser.add_argument(
        "--run",
        "-r",
        default=DEFAULT_RUN_NAME,
        help="Training run name under project (default: %(default)s)",
    )
    parser.add_argument(
        "--imgsz",
        type=int,
        default=640,
        help="Stage 1 training and OpenVINO export image size (default: %(default)s)",
    )
    parser.add_argument(
        "--epochs",
        type=int,
        default=40,
        help="Number of fine-tuning epochs (default: %(default)s)",
    )
    parser.add_argument(
        "--batch",
        type=int,
        default=8,
        help="Batch size for fine-tuning (default: %(default)s)",
    )
    parser.add_argument(
        "--device",
        default=_default_device(),
        help="Training device: mps, 0, or cpu (default: %(default)s)",
    )
    parser.add_argument(
        "--half",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Export FP16 OpenVINO weights (default: %(default)s)",
    )
    return parser.parse_args()


def _link_or_copy(src: Path, dst: Path) -> None:
    """Create a symlink to src at dst, falling back to file copy."""
    if dst.exists() or dst.is_symlink():
        dst.unlink()
    try:
        os.symlink(src.resolve(), dst)
    except OSError:
        shutil.copy2(src, dst)


def _stage_single_capture(img_path: Path, labels_dir: Path, dataset_dir: Path) -> bool:
    """Stage one image + label into dataset_dir; return True if label is non-empty."""
    _link_or_copy(img_path, dataset_dir / "images" / img_path.name)
    src_lbl = labels_dir / f"{img_path.stem}.txt"
    lbl_text = src_lbl.read_text(encoding="utf-8").strip() if src_lbl.is_file() else ""
    (dataset_dir / "labels" / f"{img_path.stem}.txt").write_text(
        (lbl_text + "\n") if lbl_text else "", encoding="utf-8"
    )
    return bool(lbl_text)


def stage_dataset(
    images_dir: Path,
    labels_dir: Path,
    dataset_dir: Path,
    class_names: dict[int, str],
) -> tuple[Path, list[tuple[Path, bool]]]:
    """Assemble symlinked YOLO dataset preserving 80-class COCO indices (15=cat, 16=dog)."""
    if not images_dir.is_dir() or not labels_dir.is_dir():
        raise FileNotFoundError(
            f"Expected images ({images_dir}) and labels ({labels_dir}) directories"
        )

    shutil.rmtree(dataset_dir, ignore_errors=True)
    (dataset_dir / "images").mkdir(parents=True, exist_ok=True)
    (dataset_dir / "labels").mkdir(parents=True, exist_ok=True)

    base_images = sorted(
        p
        for p in images_dir.iterdir()
        if p.is_file()
        and p.suffix.lower() in ALLOWED_EXTS
        and not p.name.startswith(CROP_PREFIX)
    )
    if not base_images:
        raise ValueError(f"No full-frame images found in {images_dir}")

    manifest = [
        (img_path, _stage_single_capture(img_path, labels_dir, dataset_dir))
        for img_path in base_images
    ]
    positives = sum(1 for _, is_pos in manifest if is_pos)
    print(
        f"Staged {len(manifest)} full-frame captures in {dataset_dir} "
        f"({positives} positive with cat/dog boxes, {len(manifest) - positives} negative)"
    )

    yaml_path = dataset_dir / "data.yaml"
    yaml_payload = {
        "path": str(dataset_dir.resolve()),
        "train": "images",
        "val": "images",
        "names": {int(k): str(v) for k, v in class_names.items()},
    }
    yaml_path.write_text(
        yaml.safe_dump(yaml_payload, sort_keys=False), encoding="utf-8"
    )
    return yaml_path, manifest


def verify_exported_model(
    ov_dir: Path, manifest: list[tuple[Path, bool]]
) -> tuple[int, int]:
    """Evaluate exported OpenVINO Stage 1 model on all staged captures."""
    ov_model = YOLO(str(ov_dir), task="detect")
    stage1_ids = sorted(config.stage1_classes)
    conf = float(config.cat_conf_threshold)

    missed_positives: list[str] = []
    false_positives: list[str] = []
    pos_total = sum(1 for _, is_pos in manifest if is_pos)
    neg_total = len(manifest) - pos_total

    for img_path, expected_pos in manifest:
        res = ov_model.predict(
            source=str(img_path),
            classes=stage1_ids,
            conf=conf,
            verbose=False,
        )[0]
        detected = res.boxes is not None and len(res.boxes) > 0
        if expected_pos and not detected:
            missed_positives.append(img_path.name)
        elif not expected_pos and detected:
            false_positives.append(img_path.name)

    print(
        f"Post-export OpenVINO verification (classes={stage1_ids}, conf>={conf:.2f}): "
        f"{pos_total - len(missed_positives)}/{pos_total} positive cats/dogs detected, "
        f"{neg_total - len(false_positives)}/{neg_total} negatives clean"
    )
    if missed_positives:
        print(f"  Missed positives: {missed_positives}")
    if false_positives:
        print(f"  False positives:  {false_positives}")
    return len(missed_positives), len(false_positives)


def main() -> int:
    """Fine-tune Stage 1 YOLO26s, install OpenVINO weights, and verify recall."""
    args = parse_args()
    target_dir = args.output.resolve()
    if "openvino_model" not in target_dir.name:
        print(
            f"ERROR: --output directory name must contain 'openvino_model' (got {target_dir.name})",
            file=sys.stderr,
        )
        return 2

    base_model = YOLO(str(args.model))
    dataset_yaml, manifest = stage_dataset(
        args.images.resolve(),
        args.labels.resolve(),
        DEFAULT_DATASET_DIR.resolve(),
        base_model.names,
    )

    results = base_model.train(
        data=str(dataset_yaml),
        project=str(Path(args.project).resolve()),
        name=args.run,
        exist_ok=True,
        epochs=args.epochs,
        batch=args.batch,
        imgsz=args.imgsz,
        device=args.device,
        rect=False,
        lr0=0.0004,
        lrf=0.05,
        freeze=10,
        hsv_s=0.7,
        hsv_v=0.5,
        bgr=0.2,
        mosaic=0.5,
        mixup=0.0,
        scale=0.4,
        fliplr=0.5,
        patience=15,
    )

    best_pt = Path(results.save_dir) / "weights" / "best.pt"
    if not best_pt.is_file():
        print(f"ERROR: Fine-tuned checkpoint not found at {best_pt}", file=sys.stderr)
        return 2

    exported_dir = Path(
        YOLO(str(best_pt)).export(
            format="openvino",
            imgsz=args.imgsz,
            half=args.half,
        )
    ).resolve()

    target_dir.parent.mkdir(parents=True, exist_ok=True)
    if target_dir.exists() and target_dir != exported_dir:
        shutil.rmtree(target_dir)
    if exported_dir != target_dir:
        shutil.move(str(exported_dir), str(target_dir))
    print(f"Installed Stage 1 OpenVINO model -> {target_dir}")

    verify_exported_model(target_dir, manifest)
    return 0


if __name__ == "__main__":
    sys.exit(main())
