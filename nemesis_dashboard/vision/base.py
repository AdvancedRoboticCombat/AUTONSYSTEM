"""Common interface for pluggable vision detectors.

Any detection backend (YOLO today, something else tomorrow) implements the
``Detector`` interface and returns a list of ``Detection`` objects from
``detect(frame)``.  This keeps ``main.py`` agnostic to the underlying vision
method so backends can be swapped via the ``--vision`` flag.
"""

from __future__ import annotations

import math
from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import List, Optional, Sequence, Tuple

import numpy as np

# =========================
# Pixel-space mutual-exclusion thresholds
# =========================
OVERLAP_IOU_THRESHOLD = 0.20              # box (or mask) IoU at/above which two detections are the same robot
OVERLAP_CONTAINMENT_THRESHOLD = 0.35      # intersection / min(area_a, area_b) for nested sub-detections (arm/blade)
OVERLAP_CENTER_RADIUS_RATIO = 0.55        # normalized center distance relative to Nemesis bbox dimensions
OVERLAP_BBOX_EXPAND_RATIO = 0.05          # fractional padding added to each side of Nemesis bbox for center checks
MASK_FALLBACK_BBOX_IOU_THRESHOLD = 0.50   # even with disjoint masks, very high bbox IoU implies fragmented same robot
MASK_FALLBACK_BBOX_CONTAINMENT_THRESHOLD = 0.70  # nested box inside a concavity of Nemesis's mask
_MASK_RASTER_MAX_DIM = 96                 # max canvas dimension for fast polygon-mask overlap rasterization


@dataclass
class Detection:
    """A single detected object in pixel space.

    Attributes:
        center: (cx, cy) representative point of the object. For segmentation
            this is the mask-contour mean; for boxes it is the bbox center.
            This is the RAW center; arena/perspective corrections (e.g.
            ``utils.geometry.adjust_center``) are applied by the caller, not
            the detector.
        bbox: (x1, y1, x2, y2) bounding box in pixel space.
        confidence: detection confidence in [0, 1].
        mask: optional downsampled segmentation polygon as a list of
            [x, y] pixel points, or ``None`` for box-only detectors.
        class_id: optional model class index.
    """

    center: Tuple[float, float]
    bbox: Tuple[float, float, float, float]
    confidence: float
    mask: Optional[List[List[float]]] = None
    class_id: Optional[int] = None


def bbox_area(bbox: Tuple[float, float, float, float]) -> float:
    """Area of an (x1, y1, x2, y2) bounding box."""
    x1, y1, x2, y2 = bbox
    return max(0.0, float(x2) - float(x1)) * max(0.0, float(y2) - float(y1))


def bbox_intersection(
    box_a: Tuple[float, float, float, float],
    box_b: Tuple[float, float, float, float],
) -> float:
    """Intersection area of two (x1, y1, x2, y2) bounding boxes."""
    ix1 = max(float(box_a[0]), float(box_b[0]))
    iy1 = max(float(box_a[1]), float(box_b[1]))
    ix2 = min(float(box_a[2]), float(box_b[2]))
    iy2 = min(float(box_a[3]), float(box_b[3]))
    if ix2 <= ix1 or iy2 <= iy1:
        return 0.0
    return (ix2 - ix1) * (iy2 - iy1)


def bbox_iou(
    box_a: Tuple[float, float, float, float],
    box_b: Tuple[float, float, float, float],
) -> float:
    """Intersection-over-Union of two (x1, y1, x2, y2) bounding boxes."""
    inter = bbox_intersection(box_a, box_b)
    if inter <= 0.0:
        return 0.0
    union = bbox_area(box_a) + bbox_area(box_b) - inter
    return inter / union if union > 0.0 else 0.0


def bbox_containment(
    box_a: Tuple[float, float, float, float],
    box_b: Tuple[float, float, float, float],
) -> float:
    """Containment ratio: intersection / min(area_a, area_b).

    Catches small nested boxes (e.g. Nemesis's arm/blade detected as an enemy
    inside Nemesis's bbox) as well as large duplicate boxes wrapping Nemesis.
    """
    inter = bbox_intersection(box_a, box_b)
    if inter <= 0.0:
        return 0.0
    min_area = min(bbox_area(box_a), bbox_area(box_b))
    return inter / min_area if min_area > 0.0 else 0.0


def point_in_bbox(
    point: Tuple[float, float],
    bbox: Tuple[float, float, float, float],
    expand_ratio: float = 0.0,
) -> bool:
    """True when (px, py) lies inside bbox expanded by expand_ratio on each side."""
    px, py = float(point[0]), float(point[1])
    x1, y1, x2, y2 = float(bbox[0]), float(bbox[1]), float(bbox[2]), float(bbox[3])
    pad_x = max(0.0, x2 - x1) * expand_ratio
    pad_y = max(0.0, y2 - y1) * expand_ratio
    return (x1 - pad_x) <= px <= (x2 + pad_x) and (y1 - pad_y) <= py <= (y2 + pad_y)


def _point_in_polygon(point: Tuple[float, float], polygon: Sequence[Sequence[float]]) -> bool:
    """True when point lies inside or on the boundary of a 2D polygon."""
    if len(polygon) < 3:
        return False
    try:
        import cv2

        contour = np.asarray(polygon, dtype=np.float32).reshape((-1, 1, 2))
        return cv2.pointPolygonTest(contour, (float(point[0]), float(point[1])), False) >= 0.0
    except Exception:
        # Pure-Python ray-casting fallback if cv2 is unavailable.
        px, py = float(point[0]), float(point[1])
        inside = False
        n = len(polygon)
        x1, y1 = float(polygon[-1][0]), float(polygon[-1][1])
        for i in range(n):
            x2, y2 = float(polygon[i][0]), float(polygon[i][1])
            if ((y1 > py) != (y2 > py)) and (px < (x2 - x1) * (py - y1) / (y2 - y1 + 1e-12) + x1):
                inside = not inside
            x1, y1 = x2, y2
        return inside


def mask_overlap_metrics(
    mask_a: Optional[Sequence[Sequence[float]]],
    mask_b: Optional[Sequence[Sequence[float]]],
    box_a: Tuple[float, float, float, float],
    box_b: Tuple[float, float, float, float],
) -> Optional[Tuple[float, float]]:
    """Return (mask_iou, mask_containment) for two segmentation polygons, or None.

    Uses a compact cropped rasterization (at most ``_MASK_RASTER_MAX_DIM`` px)
    so mask overlap is both sub-millisecond and immune to oblique bounding-box
    overlap when two distinct robots are fighting side-by-side.
    """
    if mask_a is None or mask_b is None or len(mask_a) < 3 or len(mask_b) < 3:
        return None
    if bbox_intersection(box_a, box_b) <= 0.0:
        return (0.0, 0.0)
    try:
        import cv2
    except Exception:
        return None

    pts_a = np.asarray(mask_a, dtype=np.float32)
    pts_b = np.asarray(mask_b, dtype=np.float32)
    if pts_a.ndim != 2 or pts_b.ndim != 2 or pts_a.shape[1] < 2 or pts_b.shape[1] < 2:
        return None

    all_pts = np.vstack((pts_a[:, :2], pts_b[:, :2]))
    min_xy = all_pts.min(axis=0)
    max_xy = all_pts.max(axis=0)
    span = max_xy - min_xy
    max_span = float(max(span[0], span[1]))
    if max_span <= 1e-6:
        return None

    scale = min(1.0, float(_MASK_RASTER_MAX_DIM - 4) / max_span)
    w = max(4, int(math.ceil(float(span[0]) * scale)) + 4)
    h = max(4, int(math.ceil(float(span[1]) * scale)) + 4)

    poly_a = np.round((pts_a[:, :2] - min_xy) * scale + 2.0).astype(np.int32)
    poly_b = np.round((pts_b[:, :2] - min_xy) * scale + 2.0).astype(np.int32)

    canvas_a = np.zeros((h, w), dtype=np.uint8)
    canvas_b = np.zeros((h, w), dtype=np.uint8)
    cv2.fillPoly(canvas_a, [poly_a], 1)
    cv2.fillPoly(canvas_b, [poly_b], 1)

    area_a = int(canvas_a.sum())
    area_b = int(canvas_b.sum())
    if area_a == 0 or area_b == 0:
        return None

    inter = int(np.logical_and(canvas_a, canvas_b).sum())
    union = area_a + area_b - inter
    mask_iou = inter / union if union > 0 else 0.0
    mask_cont = inter / min(area_a, area_b)
    return (float(mask_iou), float(mask_cont))


def detections_overlap(
    primary: Detection,
    candidate: Detection,
    *,
    iou_threshold: float = OVERLAP_IOU_THRESHOLD,
    containment_threshold: float = OVERLAP_CONTAINMENT_THRESHOLD,
    center_radius_ratio: float = OVERLAP_CENTER_RADIUS_RATIO,
    expand_ratio: float = OVERLAP_BBOX_EXPAND_RATIO,
) -> bool:
    """Return True if ``candidate`` overlaps ``primary`` enough to be the same physical robot.

    When both detections include segmentation masks (``seg`` mode), mask polygon
    overlap is preferred so two distinct robots in oblique close combat (disjoint
    masks, slightly touching axis-aligned bboxes) are preserved while duplicate
    or nested detections on the same robot are suppressed. In box-only mode,
    IoU, containment ratio, expanded-bbox center inclusion, and axis-normalized
    center distance are enforced.
    """
    b_iou = bbox_iou(primary.bbox, candidate.bbox)
    b_cont = bbox_containment(primary.bbox, candidate.bbox)

    m_metrics = mask_overlap_metrics(primary.mask, candidate.mask, primary.bbox, candidate.bbox)
    if m_metrics is not None:
        m_iou, m_cont = m_metrics
        if m_iou >= iou_threshold or m_cont >= containment_threshold:
            return True
        if _point_in_polygon(candidate.center, primary.mask) or _point_in_polygon(primary.center, candidate.mask):
            return True
        # Catch nested sub-parts sitting inside a concavity of primary's mask
        # or fragmented masks sharing almost the exact same bounding box.
        if b_iou >= MASK_FALLBACK_BBOX_IOU_THRESHOLD or b_cont >= MASK_FALLBACK_BBOX_CONTAINMENT_THRESHOLD:
            return True
        return False

    # Box-only overlap checks
    if b_iou >= iou_threshold or b_cont >= containment_threshold:
        return True
    if point_in_bbox(candidate.center, primary.bbox, expand_ratio=expand_ratio):
        return True
    if point_in_bbox(primary.center, candidate.bbox, expand_ratio=0.0):
        return True

    nx1, ny1, nx2, ny2 = primary.bbox
    nw = max(1e-6, float(nx2) - float(nx1))
    nh = max(1e-6, float(ny2) - float(ny1))
    dx = (float(candidate.center[0]) - float(primary.center[0])) / nw
    dy = (float(candidate.center[1]) - float(primary.center[1])) / nh
    if math.hypot(dx, dy) <= center_radius_ratio:
        return True
    return False


def suppress_nemesis_overlaps(
    detections: Sequence[Detection],
    nemesis_class: Optional[int],
    *,
    iou_threshold: float = OVERLAP_IOU_THRESHOLD,
    containment_threshold: float = OVERLAP_CONTAINMENT_THRESHOLD,
    center_radius_ratio: float = OVERLAP_CENTER_RADIUS_RATIO,
    expand_ratio: float = OVERLAP_BBOX_EXPAND_RATIO,
) -> List[Detection]:
    """Enforce pixel-space mutual exclusion so Nemesis is never marked as both robots.

    - Two-class mode (``nemesis_class is not None``): selects the highest-confidence
      Nemesis detection first, then rejects any overlapping non-Nemesis detection
      (and any overlapping duplicate Nemesis detection). Non-overlapping opponent
      candidates are preserved.
    - One-class mode (``nemesis_class is None``): greedily suppresses lower-confidence
      detections that overlap a higher-confidence detection so a solo robot with a
      duplicate or nested sub-box never produces two robot detections.
    """
    if not detections:
        return []

    overlap_kw = {
        "iou_threshold": iou_threshold,
        "containment_threshold": containment_threshold,
        "center_radius_ratio": center_radius_ratio,
        "expand_ratio": expand_ratio,
    }

    if nemesis_class is not None:
        nem_dets = [d for d in detections if d.class_id == nemesis_class]
        other_dets = [d for d in detections if d.class_id != nemesis_class]

        kept: List[Detection] = []
        best_nem: Optional[Detection] = None
        if nem_dets:
            best_nem = max(nem_dets, key=lambda d: d.confidence)
            kept.append(best_nem)

        # Reject any opponent candidate overlapping Nemesis, and also deduplicate
        # overlapping same-class opponent boxes (highest confidence first).
        kept_others: List[Detection] = []
        for cand in sorted(other_dets, key=lambda d: d.confidence, reverse=True):
            if best_nem is not None and detections_overlap(best_nem, cand, **overlap_kw):
                continue
            if any(detections_overlap(prev, cand, **overlap_kw) for prev in kept_others):
                continue
            kept_others.append(cand)
        kept.extend(kept_others)
        return kept

    # One-class mode: keep highest-confidence non-overlapping detections.
    kept_one_class: List[Detection] = []
    for cand in sorted(detections, key=lambda d: d.confidence, reverse=True):
        if any(detections_overlap(prev, cand, **overlap_kw) for prev in kept_one_class):
            continue
        kept_one_class.append(cand)
    return kept_one_class


class Detector(ABC):
    """Abstract base class for a single-frame object detector."""

    # Class index the model gives Nemesis, or None when the model has a single
    # "robot" class and cannot tell the two robots apart.
    nemesis_class: Optional[int] = None

    @abstractmethod
    def detect(self, frame: np.ndarray) -> List[Detection]:
        """Run inference on one BGR frame and return detections."""
        raise NotImplementedError
