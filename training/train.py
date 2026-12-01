#!/usr/bin/env python3
"""Train YOLO11 or YOLO26 weights on a dataset and export best.pt to OpenVINO."""

# pylint: disable=import-error,unused-import

import argparse
import sys
from pathlib import Path

import torch
from ultralytics import YOLO

# pylint: enable=import-error,unused-import

DEFAULT_DATA_YAML = Path("prey_dataset/data.yaml")
DEFAULT_PROJECT = "prey_runs"
DEFAULT_RUN_NAME = "yolo26s_cat_prey"
DEFAULT_MODEL = "yolo26s.pt"


def parse_args() -> argparse.Namespace:
    """Parse CLI arguments for model weights, dataset, and run/project names."""
    parser = argparse.ArgumentParser(
        description="Train a YOLO11 or YOLO26 model and export best.pt to OpenVINO."
    )
    parser.add_argument(
        "--model",
        "-m",
        default=DEFAULT_MODEL,
        help="Model weights or checkpoint (e.g., yolo11n.pt, yolo11s.pt, yolo26n.pt, yolo26s.pt)",
    )
    parser.add_argument(
        "--run",
        "-r",
        default=DEFAULT_RUN_NAME,
        help="Training run name under project (default: %(default)s)",
    )
    parser.add_argument(
        "--project",
        "-p",
        default=DEFAULT_PROJECT,
        help="Project directory name for training outputs (default: %(default)s)",
    )
    parser.add_argument(
        "--data",
        "-d",
        type=Path,
        default=DEFAULT_DATA_YAML,
        help="Path to dataset data.yaml (default: %(default)s)",
    )
    parser.add_argument(
        "--epochs",
        type=int,
        default=50,
        help="Number of training epochs (default: %(default)s)",
    )
    parser.add_argument(
        "--imgsz",
        type=int,
        default=640,
        help="Training and export image size (default: %(default)s)",
    )
    parser.add_argument(
        "--batch",
        type=int,
        default=16,
        help="Batch size; lower if MPS memory is constrained (default: %(default)s)",
    )
    parser.add_argument(
        "--device",
        default="mps",
        help="Training device, e.g., mps, cpu, or 0 (default: %(default)s)",
    )
    return parser.parse_args()


def main() -> int:
    """Train the requested YOLO model, export best.pt to OpenVINO, and return status."""
    args = parse_args()

    model = YOLO(args.model)
    results = model.train(
        data=str(args.data),
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        device=args.device,
        workers=2,
        patience=20,
        plots=True,
        project=args.project,
        name=args.run,
    )
    print(f"{results = }")

    best_pt = Path(results.save_dir) / "weights" / "best.pt"
    if not best_pt.is_file():
        print(f"ERROR: Trained checkpoint not found at {best_pt}", file=sys.stderr)
        return 2

    exported_model = YOLO(str(best_pt))
    exported_model.export(format="openvino", imgsz=args.imgsz)
    print("OK")
    return 0


if __name__ == "__main__":
    sys.exit(main())
