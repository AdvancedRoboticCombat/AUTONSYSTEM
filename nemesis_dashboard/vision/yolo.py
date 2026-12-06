"""YOLO detection backend.

Wraps an Ultralytics YOLO model behind the ``Detector`` interface. Supports
both segmentation models (returns mask polygons + contour-mean centers) and
detection-only models (returns bbox centers, no mask), with automatic FP16
TensorRT ``.engine`` acceleration, clean fallback to PyTorch ``.pt``,
area-based spark/glare filtering, and Nemesis-priority overlap suppression.
"""

from __future__ import annotations

import hashlib
import json
import logging
import math
import os
import struct
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
from ultralytics import YOLO

from .base import Detection, Detector, suppress_nemesis_overlaps

log = logging.getLogger("nemesis.vision.yolo")

MIN_BBOX_AREA_PX = 100.0     # reject tiny sparks / pixel noise
MAX_BBOX_AREA_FRAC = 0.35    # reject giant full-frame glare blobs

_ULTRALYTICS_USE_QUANTIZE: Optional[bool] = None


def _default_use_tensorrt() -> bool:
    """Resolve default TensorRT enablement from env var or dashboard config."""
    env_val = os.environ.get("NEMESIS_TENSORRT")
    if env_val is not None:
        return env_val.strip().lower() not in ("0", "false", "no")
    try:
        from backend.config import YOLO_USE_TENSORRT

        return bool(YOLO_USE_TENSORRT)
    except Exception:
        return True


def _fp16_predict_kwargs() -> Dict[str, Any]:
    """Return non-deprecated FP16 predict kwargs for PyTorch CUDA fallback."""
    global _ULTRALYTICS_USE_QUANTIZE
    if _ULTRALYTICS_USE_QUANTIZE is None:
        try:
            from ultralytics.cfg import DEFAULT_CFG_DICT

            _ULTRALYTICS_USE_QUANTIZE = "quantize" in DEFAULT_CFG_DICT
        except Exception:
            _ULTRALYTICS_USE_QUANTIZE = False
    return {"quantize": 16} if _ULTRALYTICS_USE_QUANTIZE else {"half": True}


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _sidecar_meta_path(engine_path: Path) -> Path:
    return engine_path.with_name(engine_path.name + ".meta.json")


def _read_sidecar_meta(engine_path: Path) -> Optional[Dict[str, Any]]:
    meta_path = _sidecar_meta_path(engine_path)
    if not meta_path.is_file():
        return None
    try:
        data = json.loads(meta_path.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else None
    except Exception as exc:
        log.warning("Ignoring corrupt TensorRT sidecar metadata %s: %s", meta_path, exc)
        return None


def _read_embedded_engine_meta(engine_path: Path) -> Optional[Dict[str, Any]]:
    """Read Ultralytics' optional length-prefixed JSON header from a .engine file."""
    try:
        with engine_path.open("rb") as f:
            raw_len = f.read(4)
            if len(raw_len) < 4:
                return None
            meta_len = struct.unpack("<i", raw_len)[0]
            if not (0 < meta_len < 1_000_000):
                return None
            raw_json = f.read(meta_len)
            data = json.loads(raw_json.decode("utf-8"))
            return data if isinstance(data, dict) else None
    except Exception:
        return None


def _normalize_names(raw: Any) -> Dict[int, str]:
    if isinstance(raw, dict):
        out: Dict[int, str] = {}
        for k, v in raw.items():
            try:
                out[int(k)] = str(v)
            except (TypeError, ValueError):
                continue
        return out
    if isinstance(raw, (list, tuple)):
        return {i: str(v) for i, v in enumerate(raw)}
    return {}


def _extract_meta_imgsz(meta: Dict[str, Any]) -> Optional[Tuple[int, int]]:
    val = meta.get("imgsz")
    if isinstance(val, int):
        return (val, val)
    if isinstance(val, (list, tuple)) and len(val) == 2:
        try:
            return (int(val[0]), int(val[1]))
        except (TypeError, ValueError):
            return None
    if isinstance(val, (list, tuple)) and len(val) == 1:
        try:
            s = int(val[0])
            return (s, s)
        except (TypeError, ValueError):
            return None
    return None


def _validate_sibling_engine(
    engine_path: Path,
    pt_path: Path,
    imgsz: int,
    expected_task: str,
) -> Tuple[bool, Optional[Dict[str, Any]], str]:
    """Validate whether a sibling ``.engine`` is compatible and fresh for ``pt_path``."""
    if not engine_path.is_file():
        return False, None, "engine file not found"
    if not torch.cuda.is_available():
        return False, None, "CUDA is not available"

    sidecar = _read_sidecar_meta(engine_path)
    meta = sidecar if sidecar is not None else _read_embedded_engine_meta(engine_path)

    if meta is not None:
        meta_task = meta.get("task")
        if expected_task == "segment" and meta_task and str(meta_task) != "segment":
            return False, meta, f"task mismatch (engine={meta_task}, requested={expected_task})"

        meta_imgsz = _extract_meta_imgsz(meta)
        if meta_imgsz is not None and meta_imgsz != (int(imgsz), int(imgsz)):
            return (
                False,
                meta,
                f"imgsz mismatch (engine={meta_imgsz[0]}x{meta_imgsz[1]}, requested={imgsz}x{imgsz})",
            )

    if sidecar is not None and sidecar.get("source_pt_sha256"):
        pt_sha = _sha256_file(pt_path)
        if pt_sha != sidecar["source_pt_sha256"]:
            return (
                False,
                sidecar,
                "engine is stale (source .pt SHA-256 changed; re-run scripts/tools/export_tensorrt.py)",
            )
    else:
        try:
            if engine_path.stat().st_mtime < pt_path.stat().st_mtime:
                return (
                    False,
                    meta,
                    "engine is older than source .pt (re-run scripts/tools/export_tensorrt.py)",
                )
        except OSError:
            pass

    return True, meta, "ok"


class YoloDetector(Detector):
    """Per-frame YOLO detector with automatic TensorRT ``.engine`` acceleration.

    Args:
        model_path: path to the YOLO ``.pt`` checkpoint (or ``.engine`` file).
        mode: ``"seg"`` to use segmentation masks (contour-mean center +
            mask polygon) or ``"box"`` to use bounding boxes only.
        imgsz: inference image size passed to the model.
        seg_points: target number of points to downsample each mask polygon
            to before returning (keeps payloads small for the frontend).
        max_detections: optional cap on the number of detections returned
            (highest-confidence first). ``None`` returns all.
        conf: confidence threshold passed to YOLO predict.
        iou: NMS IoU threshold passed to YOLO predict.
        max_det: max detections per frame passed to YOLO predict.
        agnostic_nms: kept ``False`` by default so generic ``robot`` boxes do
            not suppress ``nemesis`` in Ultralytics NMS; Nemesis-priority
            cross-class suppression is applied via ``suppress_nemesis_overlaps``.
        min_area_px: minimum bounding-box area in px² (rejects tiny sparks).
        max_area_frac: maximum bounding-box area as fraction of frame area
            (rejects giant glare blobs).
        use_tensorrt: if ``True`` (default via ``config.YOLO_USE_TENSORRT`` /
            ``NEMESIS_TENSORRT`` env var), automatically loads a compatible
            sibling ``.engine`` next to a ``.pt`` checkpoint and falls back
            cleanly to ``.pt`` on any mismatch or load error.
        half: enable FP16 inference when running a PyTorch ``.pt`` model on CUDA.
    """

    # Safe class defaults so unit tests using YoloDetector.__new__(YoloDetector)
    # without calling __init__ continue to work seamlessly.
    _predict_extra_kwargs: Dict[str, Any] = {}
    conf: float = 0.50
    iou: float = 0.5
    max_det: int = 8
    agnostic_nms: bool = False
    min_area_px: float = MIN_BBOX_AREA_PX
    max_area_frac: float = MAX_BBOX_AREA_FRAC
    backend: str = "pytorch"
    is_tensorrt: bool = False
    loaded_model_path: str = ""
    model_path: str = ""
    names: Dict[int, str] = {}

    def __init__(
        self,
        model_path: str,
        mode: str = "seg",
        imgsz: int = 640,
        seg_points: int = 60,
        max_detections: int | None = None,
        conf: float = 0.50,
        iou: float = 0.5,
        max_det: int = 8,
        agnostic_nms: bool = False,
        min_area_px: float = MIN_BBOX_AREA_PX,
        max_area_frac: float = MAX_BBOX_AREA_FRAC,
        use_tensorrt: bool | None = None,
        half: bool = True,
    ):
        if mode not in ("seg", "box"):
            raise ValueError(f"Unknown YOLO mode '{mode}'; expected 'seg' or 'box'.")
        # Ultralytics downloads a model whose file it cannot find when the name
        # matches one of its own (e.g. yolo11n.pt). Only ever load our files.
        if not os.path.isfile(model_path):
            raise FileNotFoundError(f"YOLO model not found: {model_path}")

        self.model_path = str(model_path)
        self.mode = mode
        self.imgsz = int(imgsz)
        self.seg_points = seg_points
        self.max_detections = max_detections
        self.conf = float(conf)
        self.iou = float(iou)
        self.max_det = int(max_det)
        self.agnostic_nms = bool(agnostic_nms)
        self.min_area_px = float(min_area_px)
        self.max_area_frac = float(max_area_frac)

        task = "segment" if mode == "seg" else "detect"
        use_trt = _default_use_tensorrt() if use_tensorrt is None else bool(use_tensorrt)
        req_path = Path(model_path)

        loaded_engine = False
        names: Dict[int, str] = {}

        if req_path.suffix.lower() == ".engine":
            sidecar = _read_sidecar_meta(req_path) or _read_embedded_engine_meta(req_path)
            self.model, names = self._load_engine_model(req_path, task, sidecar)
            self.loaded_model_path = str(req_path)
            self.backend = "tensorrt"
            self.is_tensorrt = True
            self._predict_extra_kwargs = {}
            loaded_engine = True
        elif req_path.suffix.lower() == ".pt" and use_trt:
            sibling_engine = req_path.with_suffix(".engine")
            if sibling_engine.is_file():
                ok, meta, reason = _validate_sibling_engine(sibling_engine, req_path, self.imgsz, task)
                if ok:
                    try:
                        self.model, names = self._load_engine_model(sibling_engine, task, meta)
                        self.loaded_model_path = str(sibling_engine)
                        self.backend = "tensorrt"
                        self.is_tensorrt = True
                        self._predict_extra_kwargs = {}
                        loaded_engine = True
                    except Exception as exc:
                        log.warning(
                            "Failed to load TensorRT engine %s (%s); falling back to PyTorch model %s.",
                            sibling_engine,
                            exc,
                            req_path,
                        )
                else:
                    log.warning(
                        "Skipping TensorRT engine %s (%s); falling back to PyTorch model %s.",
                        sibling_engine,
                        reason,
                        req_path,
                    )

        if not loaded_engine:
            self.model = YOLO(str(req_path))
            self.loaded_model_path = str(req_path)
            self.backend = "pytorch"
            self.is_tensorrt = False
            use_cuda_half = bool(half and torch.cuda.is_available())
            self._predict_extra_kwargs = _fp16_predict_kwargs() if use_cuda_half else {}
            names = _normalize_names(self.model.names)
            log.info(
                "Loaded PyTorch YOLO model %s (mode=%s, imgsz=%d, fp16=%s)",
                req_path.name,
                self.mode,
                self.imgsz,
                use_cuda_half,
            )

        self.names = names
        self.nemesis_class = next(
            (i for i, name in names.items() if str(name).lower() == "nemesis"),
            None,
        )

    def _load_engine_model(
        self,
        engine_path: Path,
        task: str,
        meta: Optional[Dict[str, Any]],
    ) -> Tuple[YOLO, Dict[int, str]]:
        """Load and eagerly warm up a TensorRT ``.engine`` so errors trigger fallback here."""
        model = YOLO(str(engine_path), task=task)
        # Eager 1-frame warmup: deserializes the TensorRT engine ONCE (capturing its
        # CUDA graph and catching any driver/TRT/shape mismatch immediately in __init__
        # instead of crashing on the first live frame) and populates model.predictor so
        # reading model.names afterwards does not reload the engine a second time.
        dummy = np.zeros((self.imgsz, self.imgsz, 3), dtype=np.uint8)
        model.predict(
            dummy,
            imgsz=self.imgsz,
            conf=self.conf,
            iou=self.iou,
            agnostic_nms=self.agnostic_nms,
            max_det=self.max_det,
            verbose=False,
        )

        sidecar_names = _normalize_names(meta.get("names")) if isinstance(meta, dict) else {}
        model_names = _normalize_names(model.names)
        names = sidecar_names or model_names

        precision = (meta or {}).get("precision") or (
            "fp16" if getattr(getattr(model.predictor, "model", None), "fp16", False) else "fp32"
        )
        log.info(
            "Loaded TensorRT YOLO engine %s (mode=%s, imgsz=%d, precision=%s, names=%s)",
            engine_path.name,
            self.mode,
            self.imgsz,
            precision,
            names,
        )
        return model, names

    def _filter_by_area(self, detections: List[Detection], frame_w: int, frame_h: int) -> List[Detection]:
        """Reject tiny sparks (< min_area_px) and giant glare blobs (> max_area_frac * frame_area)."""
        max_area = self.max_area_frac * float(frame_w * frame_h)
        filtered: List[Detection] = []
        for det in detections:
            x1, y1, x2, y2 = det.bbox
            if not (math.isfinite(x1) and math.isfinite(y1) and math.isfinite(x2) and math.isfinite(y2)):
                continue
            area = max(0.0, x2 - x1) * max(0.0, y2 - y1)
            if area < self.min_area_px or area > max_area:
                continue
            filtered.append(det)
        return filtered

    def detect(self, frame: np.ndarray) -> List[Detection]:
        # Keep agnostic_nms=False by default: in two-class {robot, nemesis}
        # models, generic "robot" frequently outscores "nemesis" on Nemesis
        # itself. Running class-agnostic NMS inside Ultralytics would drop the
        # "nemesis" detection and turn Nemesis into an opponent. Instead we let
        # YOLO emit both and apply Nemesis-priority cross-class suppression below.
        frame_h, frame_w = frame.shape[:2]
        extra = getattr(self, "_predict_extra_kwargs", None) or {}
        results = self.model.predict(
            frame,
            imgsz=self.imgsz,
            conf=self.conf,
            iou=self.iou,
            agnostic_nms=self.agnostic_nms,
            max_det=self.max_det,
            verbose=False,
            **extra,
        )[0]

        if self.mode == "seg":
            detections = self._detect_seg(results)
        else:
            detections = self._detect_box(results)

        detections = self._filter_by_area(detections, frame_w, frame_h)
        detections = suppress_nemesis_overlaps(detections, self.nemesis_class)

        if self.max_detections is not None and len(detections) > self.max_detections:
            if self.nemesis_class is not None:
                nem_dets = [d for d in detections if d.class_id == self.nemesis_class]
                other_dets = sorted(
                    (d for d in detections if d.class_id != self.nemesis_class),
                    key=lambda d: d.confidence,
                    reverse=True,
                )
                detections = (nem_dets + other_dets)[: self.max_detections]
            else:
                detections.sort(key=lambda d: d.confidence, reverse=True)
                detections = detections[: self.max_detections]
        return detections

    def _detect_seg(self, results) -> List[Detection]:
        detections: List[Detection] = []
        if results.masks is None or results.boxes is None or len(results.boxes) == 0:
            return detections

        for contour, box in zip(results.masks.xy, results.boxes):
            if len(contour) == 0:
                continue
            x1, y1, x2, y2 = box.xyxy[0].tolist()
            cx = float(contour[:, 0].mean())
            cy = float(contour[:, 1].mean())
            conf = float(box.conf[0])
            step = max(1, len(contour) // self.seg_points)
            downsampled = contour[::step]
            seg = [[float(pt[0]), float(pt[1])] for pt in downsampled]
            class_id = int(box.cls[0]) if box.cls is not None else None
            detections.append(
                Detection(
                    center=(cx, cy),
                    bbox=(x1, y1, x2, y2),
                    confidence=conf,
                    mask=seg,
                    class_id=class_id,
                )
            )
        return detections

    def _detect_box(self, results) -> List[Detection]:
        detections: List[Detection] = []
        if results.boxes is None or len(results.boxes) == 0:
            return detections

        for box in results.boxes:
            x1, y1, x2, y2 = box.xyxy[0].tolist()
            cx = (x1 + x2) / 2.0
            cy = (y1 + y2) / 2.0
            conf = float(box.conf[0])
            class_id = int(box.cls[0]) if box.cls is not None else None
            detections.append(
                Detection(
                    center=(cx, cy),
                    bbox=(x1, y1, x2, y2),
                    confidence=conf,
                    mask=None,
                    class_id=class_id,
                )
            )
        return detections
