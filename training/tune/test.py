#!/usr/bin/env python3
"""Run YOLO cascade inference against one or more images and report prey match status."""

# pylint: disable=import-error,wrong-import-position
import argparse
import sys
from dataclasses import dataclass
from pathlib import Path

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
import numpy as np
from ultralytics import YOLO
from vision import (
    CascadeConfig,
    _locate_cat_crops,
    compute_sharpness,
    run_cascade_inference,
)


@dataclass(frozen=True)
class _EvalContext:
    """Shared CLI options, loaded models, and cascade config for image evaluation."""

    args: argparse.Namespace
    model: YOLO
    cat_model: YOLO | None
    cascade: CascadeConfig


@dataclass(frozen=True)
class _ImageReport:
    """Per-image evaluation metrics and detections for stdout reporting."""

    image_path: Path
    stage1_summary: str
    sharpness: float
    matched: bool
    detections: list[tuple[str, float, list[float]]]


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments for model paths, image paths, and thresholds."""
    parser = argparse.ArgumentParser(
        description="Run two-stage YOLO prey detection on one or more images."
    )
    parser.add_argument(
        "--model",
        "-m",
        type=Path,
        default="../runs/detect/prey_runs/yolo26s_prey/weights/best_openvino_model",
        help="Path to Stage 2 prey YOLO model weights (.pt file or OpenVINO directory)",
    )
    parser.add_argument(
        "--cat-model",
        type=Path,
        default="../s1/yolo26s_int8_openvino_model",
        help="Path to Stage 1 cat-gate YOLO weights (default: %(default)s)",
    )
    parser.add_argument(
        "--no-cascade",
        action="store_true",
        help="Disable Stage 1 cat-crop gate and run Stage 2 on the full frame",
    )
    parser.add_argument(
        "--images",
        "-i",
        type=Path,
        nargs="+",
        required=True,
        help="Path(s) to input image(s) (.jpg, .jpeg, .png)",
    )
    parser.add_argument(
        "--conf",
        "-c",
        type=float,
        default=config.conf_threshold,
        help=f"Stage 2 prey confidence threshold (default: {config.conf_threshold})",
    )
    parser.add_argument(
        "--cat-conf",
        type=float,
        default=config.cat_conf_threshold,
        help=f"Stage 1 cat-gate confidence threshold (default: {config.cat_conf_threshold})",
    )
    return parser.parse_args()


def _load_models(args: argparse.Namespace) -> tuple[YOLO, YOLO | None] | None:
    """Validate model paths and load Stage 2 and optional Stage 1 YOLO models."""
    if not args.model.exists():
        print(f"ERROR: Model not found: {args.model}", file=sys.stderr)
        return None

    model = YOLO(str(args.model), task="detect")

    cat_model: YOLO | None = None
    if not args.no_cascade:
        if args.cat_model.exists():
            cat_model = YOLO(str(args.cat_model), task="detect")
        else:
            print(
                f"WARN: Cat gate model not found at {args.cat_model}"
                f"falling back to Stage 2 only.",
                file=sys.stderr,
            )

    return model, cat_model


def _format_stage1_summary(
    img: np.ndarray,
    cat_model: YOLO | None,
    cat_model_path: Path,
    cat_conf: float,
    cascade: CascadeConfig,
) -> str:
    """Format a human-readable summary of Stage 1 cat-gate crop behavior."""
    if cat_model is None:
        return "disabled (Stage 2 full-frame)"
    crops = _locate_cat_crops(img, cascade)
    if crops:
        return f"{cat_model_path} -> {len(crops)} crop(s) {crops}"
    return f"{cat_model_path} -> 0 cats >= {cat_conf:.0%} (Stage 2 full-frame only)"


def _print_report(ctx: _EvalContext, report: _ImageReport) -> None:
    """Print inference summary and per-detection lines to stdout."""
    print(f"Image:      {report.image_path}")
    print(f"Model:      {ctx.args.model}")
    print(f"Cat Gate:   {report.stage1_summary}")
    print(f"Sharpness:  {report.sharpness:.1f} (threshold: {config.min_blur_variance})")
    print(f"Matched:    {report.matched}")
    if report.detections:
        for cls_name, conf, bbox in report.detections:
            tag = " [TARGET]" if cls_name in config.target_classes else ""
            print(f"  - {cls_name}: {conf:.2%} xywhn={bbox}{tag}")
    else:
        print(f"  - No detections >= {ctx.args.conf:.0%}")


def _evaluate_image(ctx: _EvalContext, image_path: Path) -> bool | None:
    """Evaluate a single image; return matched status, or None on error."""
    if not image_path.is_file():
        print(f"ERROR: Image not found: {image_path}", file=sys.stderr)
        return None

    raw_bytes = image_path.read_bytes()
    sharpness = compute_sharpness(raw_bytes)
    img, fused = run_cascade_inference(
        ctx.model,
        np.frombuffer(raw_bytes, dtype=np.uint8),
        conf=ctx.args.conf,
        cascade=ctx.cascade,
    )

    if img is None:
        print(f"ERROR: Failed to decode image: {image_path}", file=sys.stderr)
        return None

    detections = [
        (
            ctx.model.names.get(det.cls, str(det.cls)),
            det.confidence,
            [round(det.x, 4), round(det.y, 4), round(det.w, 4), round(det.h, 4)],
        )
        for det in fused
    ]
    matched = any(cls_name in config.target_classes for cls_name, _, _ in detections)
    _print_report(
        ctx,
        _ImageReport(
            image_path=image_path,
            stage1_summary=_format_stage1_summary(
                img, ctx.cat_model, ctx.args.cat_model, ctx.args.cat_conf, ctx.cascade
            ),
            sharpness=sharpness,
            matched=matched,
            detections=detections,
        ),
    )
    return matched


def main() -> int:
    """Load models, evaluate images via cascade, print summary, and return exit status."""
    args = parse_args()
    loaded = _load_models(args)
    if loaded is None:
        return 2

    model, cat_model = loaded
    ctx = _EvalContext(
        args=args,
        model=model,
        cat_model=cat_model,
        cascade=CascadeConfig(cat_model=cat_model, cat_conf=args.cat_conf),
    )

    any_matched = False
    for idx, image_path in enumerate(args.images):
        if idx > 0:
            print("---")
        matched = _evaluate_image(ctx, image_path)
        if matched is None:
            return 2
        if matched:
            any_matched = True

    return 0 if any_matched else 1


if __name__ == "__main__":
    sys.exit(main())
