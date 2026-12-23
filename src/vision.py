# pylint: disable=no-member
"""YOLO inference and OpenVINO model metadata helpers."""

from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

# pylint: disable=import-error
import cv2
import numpy as np
import yaml
from ultralytics import YOLO

# pylint: enable=import-error
import config


@dataclass(frozen=True)
class FusedDetection:
    """Normalized [0, 1] full-frame detection produced by single-stage or cascade inference."""

    cls: int
    confidence: float
    x: float  # center x (normalized)
    y: float  # center y (normalized)
    w: float  # width (normalized)
    h: float  # height (normalized)


@dataclass(frozen=True)
class CascadeConfig:
    """Stage 1 cat-gate model and crop parameters for two-stage cascade inference."""

    cat_model: YOLO | None = None
    cat_conf: float = 0.20
    pad_ratio: float = 0.20
    min_crop_px: int = 160
    crop_conf_boost: float = 0.08
    agreement_boost: float = 0.05
    include_stage1: bool = False


def load_model_metadata(weights_path: str | Path) -> dict[str, Any]:
    """Read Ultralytics OpenVINO metadata.yaml from weights_path directory if present."""
    base = Path(weights_path)
    meta_file = (
        base / "metadata.yaml" if base.is_dir() else base.parent / "metadata.yaml"
    )
    if not meta_file.is_file():
        return {}
    try:
        parsed = yaml.safe_load(meta_file.read_text(encoding="utf-8"))
    except (OSError, yaml.YAMLError):
        return {}
    return parsed if isinstance(parsed, dict) else {}


def format_model_date(raw_date: Any) -> str | None:
    """Return YYYY-MM-DD from an ISO-8601 metadata date string, or None if missing."""
    if not raw_date:
        return None
    text = str(raw_date).strip()
    try:
        return datetime.fromisoformat(text).strftime("%Y-%m-%d")
    except ValueError:
        return text[:10] if len(text) >= 10 else text


def compute_sharpness(image_bytes: bytes) -> float:
    """Return variance of the Laplacian (higher = sharper, lower = blurrier)."""
    buf = np.frombuffer(image_bytes, dtype=np.uint8)
    gray = cv2.imdecode(buf, cv2.IMREAD_GRAYSCALE)
    if gray is None:
        return 0.0
    # Resize to a fixed width so the threshold behaves consistently across camera resolutions
    h, w = gray.shape
    if w > 640:
        scale = 640.0 / w
        gray = cv2.resize(gray, (640, int(h * scale)), interpolation=cv2.INTER_AREA)
    return float(cv2.Laplacian(gray, cv2.CV_64F).var())


def _box_to_fused(
    xyxy: Any,
    score: float,
    cls_id: int,
    offset_xy: tuple[int, int],
    full_wh: tuple[int, int],
) -> FusedDetection | None:
    """Map one pixel xyxy box plus crop offset into a full-frame normalized FusedDetection."""
    ox, oy = offset_xy
    fw, fh = full_wh
    gx1 = max(0.0, min(float(fw), float(xyxy[0]) + ox))
    gy1 = max(0.0, min(float(fh), float(xyxy[1]) + oy))
    gx2 = max(0.0, min(float(fw), float(xyxy[2]) + ox))
    gy2 = max(0.0, min(float(fh), float(xyxy[3]) + oy))
    bw, bh = gx2 - gx1, gy2 - gy1
    if bw <= 0.0 or bh <= 0.0:
        return None
    return FusedDetection(
        cls=int(cls_id),
        confidence=float(score),
        x=((gx1 + gx2) / 2.0) / fw,
        y=((gy1 + gy2) / 2.0) / fh,
        w=bw / fw,
        h=bh / fh,
    )


def _resolve_frame_wh(
    res: Any, full_wh: tuple[int, int] | None
) -> tuple[int, int] | None:
    """Determine (width, height) from explicit full_wh or Ultralytics Results.orig_shape."""
    if full_wh is not None:
        return full_wh if full_wh[0] > 0 and full_wh[1] > 0 else None
    orig_shape = getattr(res, "orig_shape", None)
    if orig_shape and len(orig_shape) >= 2 and orig_shape[1] > 0 and orig_shape[0] > 0:
        return (int(orig_shape[1]), int(orig_shape[0]))
    return None


def _extract_detections(
    results: Any,
    offset_xy: tuple[int, int] = (0, 0),
    full_wh: tuple[int, int] | None = None,
    min_conf: float = 0.0,
) -> list[FusedDetection]:
    """Convert Ultralytics Results into full-frame normalized FusedDetection items."""
    detections: list[FusedDetection] = []
    for res in results or []:
        boxes = getattr(res, "boxes", None)
        if boxes is None or len(boxes) == 0:
            continue
        frame_wh = _resolve_frame_wh(res, full_wh)
        if frame_wh is None:
            continue
        triples = zip(
            boxes.xyxy.cpu().numpy(),
            boxes.conf.cpu().numpy(),
            boxes.cls.cpu().numpy().astype(int),
        )
        for xyxy, score, cls_id in triples:
            fscore = float(score)
            if fscore < min_conf:
                continue
            det = _box_to_fused(xyxy, fscore, int(cls_id), offset_xy, frame_wh)
            if det is not None:
                detections.append(det)
    return detections


def _boxes_iou(box_a: FusedDetection, box_b: FusedDetection) -> float:
    """Compute Intersection-over-Union between two normalized center-format detections."""
    ax1, ay1 = box_a.x - box_a.w / 2.0, box_a.y - box_a.h / 2.0
    ax2, ay2 = box_a.x + box_a.w / 2.0, box_a.y + box_a.h / 2.0
    bx1, by1 = box_b.x - box_b.w / 2.0, box_b.y - box_b.h / 2.0
    bx2, by2 = box_b.x + box_b.w / 2.0, box_b.y + box_b.h / 2.0

    inter = max(0.0, min(ax2, bx2) - max(ax1, bx1)) * max(
        0.0, min(ay2, by2) - max(ay1, by1)
    )
    union = (box_a.w * box_a.h) + (box_b.w * box_b.h) - inter
    return (inter / union) if union > 0.0 else 0.0


def _with_confidence(det: FusedDetection, confidence: float) -> FusedDetection:
    """Return a copy of det with a clamped confidence score."""
    return FusedDetection(
        cls=det.cls,
        confidence=min(1.0, max(0.0, confidence)),
        x=det.x,
        y=det.y,
        w=det.w,
        h=det.h,
    )


def _deduplicate_detections(
    detections: list[FusedDetection],
    iou_threshold: float = 0.45,
    agreement_boost: float = 0.0,
) -> list[FusedDetection]:
    """Suppress duplicate same-class boxes and optionally boost cross-pass agreement."""
    kept: list[FusedDetection] = []
    for cand in sorted(detections, key=lambda d: d.confidence, reverse=True):
        matched_idx = next(
            (
                idx
                for idx, prev in enumerate(kept)
                if prev.cls == cand.cls and _boxes_iou(prev, cand) >= iou_threshold
            ),
            None,
        )
        if matched_idx is None:
            kept.append(cand)
        elif agreement_boost > 0.0:
            prev = kept[matched_idx]
            best_conf = max(prev.confidence, cand.confidence) + agreement_boost
            kept[matched_idx] = _with_confidence(prev, best_conf)
    return kept


def _expand_axis_to_min(
    start: int, end: int, min_span: int, bound: int
) -> tuple[int, int]:
    """Expand a 1D interval [start, end) to at least min_span within [0, bound]."""
    span = min(bound, min_span)
    if end - start >= span:
        return start, end
    new_start = max(0, min(bound - span, ((start + end) // 2) - (span // 2)))
    return new_start, new_start + span


def _pad_crop_box(
    xyxy: Any,
    pad_ratio: float,
    full_wh: tuple[int, int],
    min_crop_px: int = 160,
) -> tuple[int, int, int, int] | None:
    """Expand a pixel xyxy box by pad_ratio, enforce min_crop_px, and clamp to frame."""
    full_w, full_h = full_wh
    cx1, cx2 = _expand_axis_to_min(
        max(0, int(xyxy[0] - (xyxy[2] - xyxy[0]) * pad_ratio)),
        min(full_w, int(xyxy[2] + (xyxy[2] - xyxy[0]) * pad_ratio)),
        min_crop_px,
        full_w,
    )
    cy1, cy2 = _expand_axis_to_min(
        max(0, int(xyxy[1] - (xyxy[3] - xyxy[1]) * pad_ratio)),
        min(full_h, int(xyxy[3] + (xyxy[3] - xyxy[1]) * pad_ratio)),
        min_crop_px,
        full_h,
    )
    return (cx1, cy1, cx2, cy2) if cx2 > cx1 and cy2 > cy1 else None


def _suppress_stacked_animals(
    detections: list[FusedDetection], iou_threshold: float = 0.75
) -> list[FusedDetection]:
    """Collapse stacked cross-class animal predictions (e.g. cat+dog on one animal)."""
    kept: list[FusedDetection] = []
    for cand in sorted(detections, key=lambda d: d.confidence, reverse=True):
        if all(_boxes_iou(prev, cand) < iou_threshold for prev in kept):
            kept.append(cand)
    return kept


def _run_stage1_gate(
    img: np.ndarray, cascade: CascadeConfig
) -> tuple[list[tuple[int, int, int, int]], list[FusedDetection]]:
    """Run Stage 1 detector and return (padded pixel crops, normalized animal detections)."""
    if cascade.cat_model is None:
        return [], []
    full_wh = (img.shape[1], img.shape[0])
    gate_results = cascade.cat_model.predict(
        source=img,
        classes=list(config.stage1_classes),
        conf=cascade.cat_conf,
        verbose=False,
    )
    deduped = _deduplicate_detections(
        _extract_detections(gate_results, full_wh=full_wh, min_conf=cascade.cat_conf)
    )
    crops: list[tuple[int, int, int, int]] = []
    fw, fh = full_wh
    for det in deduped:
        xyxy = (
            round((det.x - det.w / 2.0) * fw, 4),
            round((det.y - det.h / 2.0) * fh, 4),
            round((det.x + det.w / 2.0) * fw, 4),
            round((det.y + det.h / 2.0) * fh, 4),
        )
        crop = _pad_crop_box(
            xyxy, cascade.pad_ratio, full_wh, min_crop_px=cascade.min_crop_px
        )
        if crop is not None and crop not in crops:
            crops.append(crop)
    return crops, _suppress_stacked_animals(deduped)


def _locate_cat_crops(
    img: np.ndarray, cascade: CascadeConfig
) -> list[tuple[int, int, int, int]]:
    """Run Stage 1 detector and return padded pixel crops around detected cats/dogs."""
    return _run_stage1_gate(img, cascade)[0]


def run_cascade_inference(
    prey_model: YOLO,
    img_array: np.ndarray,
    conf: float,
    cascade: CascadeConfig | None = None,
) -> tuple[np.ndarray | None, list[FusedDetection]]:
    """Decode JPEG bytes and fuse full-frame + Stage 1 cat-crop prey detections."""
    img = cv2.imdecode(img_array, cv2.IMREAD_COLOR)
    if img is None:
        return None, []

    cfg = cascade or CascadeConfig()
    full_wh = (img.shape[1], img.shape[0])
    merged = _extract_detections(
        prey_model.predict(source=img, conf=conf, verbose=False),
        full_wh=full_wh,
        min_conf=conf,
    )

    crops, stage1_dets = _run_stage1_gate(img, cfg)
    crop_min_conf = min(0.95, conf + max(0.0, cfg.crop_conf_boost))
    for crop in crops:
        merged.extend(
            _extract_detections(
                prey_model.predict(
                    source=img[crop[1] : crop[3], crop[0] : crop[2]],
                    conf=crop_min_conf,
                    verbose=False,
                ),
                offset_xy=(crop[0], crop[1]),
                full_wh=full_wh,
                min_conf=crop_min_conf,
            )
        )

    prey_dets = _deduplicate_detections(
        merged, agreement_boost=max(0.0, cfg.agreement_boost)
    )
    return img, (prey_dets + stage1_dets if cfg.include_stage1 else prey_dets)


def run_inference(model: YOLO, img_array: np.ndarray, conf: float):
    """Decode JPEG bytes and run YOLO object detection (legacy single-model signature)."""
    img = cv2.imdecode(img_array, cv2.IMREAD_COLOR)
    if img is None:
        return None, None
    results = model.predict(source=img, conf=conf, verbose=False)
    return img, results
