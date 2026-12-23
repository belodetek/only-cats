#!/usr/bin/env python3
"""Pre-populate Stage 1 cat/dog YOLO .txt labels for full-frame captures."""

# pylint: disable=import-error,wrong-import-position
import argparse
import sys
from pathlib import Path

from ultralytics import YOLO

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
import config  # noqa: E402

# pylint: enable=import-error,wrong-import-position

DEFAULT_WEIGHTS = Path("weights/yolo26s_openvino_model")
FALLBACK_WEIGHTS = "yolo26s.pt"
DEFAULT_IMAGES_DIR = Path("../tune/images")
DEFAULT_LABELS_DIR = Path("labels")
CROP_PREFIX = "catcrop_"
ALLOWED_EXTS = {".jpg", ".jpeg", ".png"}


def parse_args() -> argparse.Namespace:
    """Parse CLI options for Stage 1 label drafting."""
    parser = argparse.ArgumentParser(
        description="Draft Stage 1 cat/dog (15/16) YOLO .txt labels for new captures."
    )
    parser.add_argument(
        "--model",
        "-m",
        default=str(DEFAULT_WEIGHTS) if DEFAULT_WEIGHTS.exists() else FALLBACK_WEIGHTS,
        help="Stage 1 weights path or checkpoint (default: %(default)s)",
    )
    parser.add_argument(
        "--images",
        type=Path,
        default=DEFAULT_IMAGES_DIR,
        help="Source full-frame images directory (default: %(default)s)",
    )
    parser.add_argument(
        "--labels",
        type=Path,
        default=DEFAULT_LABELS_DIR,
        help="Target Stage 1 YOLO labels directory (default: %(default)s)",
    )
    parser.add_argument(
        "--conf",
        type=float,
        default=0.15,
        help="Drafting confidence threshold (default: %(default)s)",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Re-draft even when a non-empty .txt label file already exists",
    )
    return parser.parse_args()


def main() -> int:
    """Run Stage 1 inference to draft missing .txt label files."""
    args = parse_args()
    if not args.images.is_dir():
        print(f"ERROR: Images directory not found: {args.images}", file=sys.stderr)
        return 2

    args.labels.mkdir(parents=True, exist_ok=True)
    model = YOLO(str(args.model), task="detect")
    stage1_ids = sorted(config.stage1_classes)

    images = sorted(
        p
        for p in args.images.iterdir()
        if p.is_file()
        and p.suffix.lower() in ALLOWED_EXTS
        and not p.name.startswith(CROP_PREFIX)
    )
    print(f"Found {len(images)} full-frame image(s) in {args.images.resolve()}")

    for img_path in images:
        lbl_path = args.labels / f"{img_path.stem}.txt"
        if not args.overwrite and lbl_path.exists() and lbl_path.stat().st_size > 0:
            continue

        top = model.predict(
            source=str(img_path),
            classes=stage1_ids,
            conf=args.conf,
            verbose=False,
        )[0]
        lines: list[str] = []
        if top.boxes is not None and len(top.boxes) > 0:
            for cls_id, box in zip(
                top.boxes.cls.cpu().numpy().astype(int),
                top.boxes.xywhn.cpu().numpy(),
            ):
                lines.append(
                    f"{int(cls_id)} {box[0]:.6f} {box[1]:.6f} {box[2]:.6f} {box[3]:.6f}"
                )

        lbl_path.write_text(
            "\n".join(lines) + ("\n" if lines else ""), encoding="utf-8"
        )
        print(f"{img_path.name}: drafted {len(lines)} box(es) -> {lbl_path.name}")

    return 0


if __name__ == "__main__":
    sys.exit(main())
