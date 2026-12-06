#!/usr/bin/env python3
"""Export a YOLO .pt model to a TensorRT .engine with optional benchmark & parity check.

Usage:
    .venv/bin/python scripts/tools/export_tensorrt.py \\
        nemesis_dashboard/YOLO_models/all_fixes_1280.pt \\
        --imgsz 1280 --benchmark --parity-check

Notes on TensorRT 11+ (e.g. RTX 5090 / CUDA 13.2):
    TensorRT 11 is strongly-typed only (it removed BuilderFlag.FP16). To build a
    native FP16 TensorRT 11 engine cleanly without pulling in nvidia-modelopt or
    onnxruntime-gpu (which would upgrade NumPy to 2.x and break Ubuntu's GStreamer
    OpenCV), this script exports a native FP16 ONNX graph from PyTorch on CUDA,
    optionally simplifies it with onnxslim, and builds the strongly-typed TensorRT
    engine directly from that FP16 ONNX graph.

    Alongside the .engine file, a sidecar `<stem>.engine.meta.json` is written so
    ``nemesis_dashboard/vision/yolo.py`` can verify SHA-256 freshness, imgsz, task,
    and class names without double-loading the TensorRT runtime.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import os
import shutil
import sys
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np
import torch


REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_PARITY_LIST = REPO_ROOT / "ZACVISIONQUEST" / "dataset" / "own_camera_valid.txt"


def sha256_file(path: Path) -> str:
    """Compute SHA-256 hex digest of a file using streaming reads."""
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _ultralytics_uses_quantize() -> bool:
    """Return True if this Ultralytics version uses ``quantize=16`` instead of ``half=True``."""
    try:
        from ultralytics.cfg import DEFAULT_CFG_DICT

        return "quantize" in DEFAULT_CFG_DICT
    except Exception:
        return False


def _fp16_kwargs(enabled: bool) -> Dict[str, Any]:
    """Return non-deprecated FP16 kwargs for Ultralytics export/predict."""
    if _ultralytics_uses_quantize():
        return {"quantize": 16 if enabled else None}
    return {"half": bool(enabled)}


def _parse_device_index(device: str) -> int:
    text = str(device).strip().lower()
    if text.startswith("cuda:"):
        text = text.split(":", 1)[1]
    if "," in text:
        text = text.split(",", 1)[0]
    try:
        return int(text)
    except ValueError:
        return 0


def _atomic_write_json(path: Path, payload: Dict[str, Any]) -> None:
    tmp = path.with_name(f".{path.name}.tmp.{os.getpid()}")
    tmp.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    os.replace(tmp, path)


def export_tensorrt(
    pt_path: Path,
    output_path: Optional[Path] = None,
    imgsz: int = 1280,
    half: bool = True,
    workspace: float = 8.0,
    batch: int = 1,
    device: str = "0",
    simplify: Optional[bool] = None,
    keep_onnx: bool = False,
    verbose: bool = False,
) -> Tuple[Path, Path]:
    """Export a YOLO ``.pt`` model to a TensorRT ``.engine`` and write sidecar metadata.

    Returns:
        (engine_path, meta_path)
    """
    if not pt_path.is_file():
        raise FileNotFoundError(f"Source model not found: {pt_path}")
    if pt_path.suffix.lower() != ".pt":
        raise ValueError(f"Expected a .pt checkpoint, got: {pt_path}")
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is not available; TensorRT export requires an NVIDIA GPU.")

    import onnx
    import tensorrt as trt
    import ultralytics
    from ultralytics import YOLO
    from ultralytics.utils.export.engine import onnx2engine

    pt_resolved = pt_path.resolve()
    engine_path = (output_path or pt_path.with_suffix(".engine")).resolve()
    engine_path.parent.mkdir(parents=True, exist_ok=True)
    meta_path = engine_path.with_name(engine_path.name + ".meta.json")

    device_idx = _parse_device_index(device)
    gpu_name = torch.cuda.get_device_name(device_idx)
    cc_major, cc_minor = torch.cuda.get_device_capability(device_idx)
    trt_version = trt.__version__
    trt_major = int(trt_version.split(".", 1)[0])
    is_trt11 = trt_major >= 11

    has_onnxslim = importlib.util.find_spec("onnxslim") is not None
    if simplify is None:
        simplify = has_onnxslim
    elif simplify and not has_onnxslim:
        print("[export_tensorrt] WARNING: --simplify requested but onnxslim is not installed; disabling.")
        simplify = False

    pt_stat = pt_resolved.stat()
    pt_sha256 = sha256_file(pt_resolved)

    print(
        f"[export_tensorrt] Source: {pt_resolved} ({pt_stat.st_size / 1e6:.1f} MB, sha256={pt_sha256[:12]}...)\n"
        f"[export_tensorrt] Target: {engine_path}\n"
        f"[export_tensorrt] Config: imgsz={imgsz}, batch={batch}, precision={'FP16' if half else 'FP32'}, "
        f"workspace={workspace} GiB, simplify={simplify}, device={device} ({gpu_name}, SM {cc_major}.{cc_minor}), "
        f"TensorRT {trt_version}"
    )

    t_start = time.perf_counter()

    # Export ONNX in an isolated temporary directory via symlink so we never clobber
    # or leave orphan .onnx files next to the source .pt checkpoint.
    with tempfile.TemporaryDirectory(prefix="nemesis_trt_export_") as tmp_dir_str:
        tmp_dir = Path(tmp_dir_str)
        tmp_pt = tmp_dir / pt_resolved.name
        os.symlink(pt_resolved, tmp_pt)

        model = YOLO(str(tmp_pt))
        task = str(model.task)
        names = {int(k): str(v) for k, v in model.names.items()}
        stride = int(max(model.model.stride)) if hasattr(model.model, "stride") else 32

        # On TensorRT 11+, build a strongly-typed FP16 engine directly from PyTorch's
        # native FP16 ONNX export (avoids Ultralytics triggering AutoUpdate for
        # nvidia-modelopt / onnxruntime-gpu). On TensorRT <=10, export FP32 ONNX and
        # let TensorRT's BuilderFlag.FP16 quantize kernels.
        onnx_fp16 = bool(half and is_trt11)
        export_kwargs: Dict[str, Any] = {
            "format": "onnx",
            "imgsz": imgsz,
            "batch": batch,
            "simplify": False,  # We run onnxslim directly below to avoid onnxruntime-gpu AutoUpdate.
            "device": device,
            **_fp16_kwargs(onnx_fp16),
        }
        onnx_path = Path(model.export(**export_kwargs))
        if not onnx_path.is_file():
            raise RuntimeError(f"ONNX export did not produce expected file: {onnx_path}")

        # Optionally simplify ONNX with onnxslim directly (no onnxruntime needed).
        if simplify:
            try:
                import onnxslim

                om = onnx.load(str(onnx_path))
                n_before = len(om.graph.node)
                om = onnxslim.slim(om)
                n_after = len(om.graph.node)
                onnx.save(om, str(onnx_path))
                print(f"[export_tensorrt] onnxslim {onnxslim.__version__}: {n_before} -> {n_after} nodes")
            except Exception as exc:
                print(f"[export_tensorrt] WARNING: onnxslim failed ({exc}); proceeding with unslimmed ONNX.")

        # Embed standard Ultralytics metadata header inside the .engine so
        # YOLO(engine_path) natively knows task, imgsz, stride, batch, and names.
        embedded_metadata = {
            "description": f"Nemesis TensorRT export of {pt_resolved.name}",
            "author": "Nemesis Dashboard",
            "date": datetime.now(timezone.utc).isoformat(),
            "version": ultralytics.__version__,
            "task": task,
            "batch": batch,
            "imgsz": [imgsz, imgsz],
            "names": names,
            "stride": stride,
            "args": {
                "batch": batch,
                "imgsz": imgsz,
                "half": bool(half),
                "dynamic": False,
                "nms": False,
            },
        }

        # Build atomically to a temp path in the target directory, then os.replace().
        tmp_engine = engine_path.with_name(f".{engine_path.name}.tmp.{os.getpid()}")
        try:
            trt_quantize = None if is_trt11 else (16 if half else None)
            onnx2engine(
                str(onnx_path),
                output_file=tmp_engine,
                workspace=workspace,
                quantize=trt_quantize,
                dynamic=False,
                shape=(batch, 3, imgsz, imgsz),
                metadata=embedded_metadata,
                verbose=verbose,
                prefix="TensorRT:",
            )
            os.replace(tmp_engine, engine_path)
        finally:
            if tmp_engine.exists():
                tmp_engine.unlink()

        if keep_onnx:
            kept_onnx = engine_path.with_suffix(".onnx")
            shutil.copy2(onnx_path, kept_onnx)
            print(f"[export_tensorrt] Kept intermediate ONNX at {kept_onnx}")

    elapsed = time.perf_counter() - t_start
    sidecar = {
        "source_pt": pt_resolved.name,
        "source_pt_path": str(pt_resolved),
        "source_pt_sha256": pt_sha256,
        "source_pt_size": pt_stat.st_size,
        "source_pt_mtime": pt_stat.st_mtime,
        "imgsz": int(imgsz),
        "batch": int(batch),
        "half": bool(half),
        "precision": "fp16" if half else "fp32",
        "gpu_name": gpu_name,
        "gpu_compute_capability": f"{cc_major}.{cc_minor}",
        "tensorrt_version": trt_version,
        "cuda_version": torch.version.cuda,
        "ultralytics_version": ultralytics.__version__,
        "task": task,
        "names": {str(k): v for k, v in names.items()},
        "exported_at": datetime.now(timezone.utc).isoformat(),
    }
    _atomic_write_json(meta_path, sidecar)

    print(
        f"[export_tensorrt] Export complete in {elapsed:.1f}s:\n"
        f"  Engine : {engine_path} ({engine_path.stat().st_size / 1e6:.2f} MB)\n"
        f"  Sidecar: {meta_path}"
    )
    return engine_path, meta_path


def _load_validation_images(list_path: Path, max_frames: int) -> List[Path]:
    if not list_path.is_file():
        return []
    base_dir = list_path.parent
    paths: List[Path] = []
    for raw in list_path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line:
            continue
        p = Path(line) if os.path.isabs(line) else (base_dir / line)
        if p.is_file():
            paths.append(p.resolve())
            if len(paths) >= max_frames:
                break
    return paths


def _make_benchmark_frame(list_path: Path, width: int = 1920, height: int = 1440) -> Tuple[np.ndarray, str]:
    imgs = _load_validation_images(list_path, max_frames=1)
    if imgs:
        im = cv2.imread(str(imgs[0]))
        if im is not None:
            if im.shape[1] != width or im.shape[0] != height:
                im = cv2.resize(im, (width, height), interpolation=cv2.INTER_LINEAR)
            return im, f"real frame ({imgs[0].name}, {width}x{height} BGR)"
    rng = np.random.default_rng(42)
    frame = rng.integers(0, 256, size=(height, width, 3), dtype=np.uint8)
    return frame, f"synthetic frame ({width}x{height} BGR)"


def run_benchmark(
    pt_path: Path,
    engine_path: Path,
    imgsz: int = 1280,
    engine_half: bool = True,
    task: str = "segment",
    warmup: int = 15,
    iters: int = 100,
    parity_list: Path = DEFAULT_PARITY_LIST,
) -> Dict[str, Dict[str, float]]:
    """Benchmark batch-1 inference latency on a 1920x1440 BGR frame."""
    from ultralytics import YOLO

    frame, frame_desc = _make_benchmark_frame(parity_list, width=1920, height=1440)
    print(f"\n=== Benchmark (batch=1, imgsz={imgsz}, warmup={warmup}, iters={iters}, {frame_desc}) ===")

    eng_label = f"Engine ({'FP16' if engine_half else 'FP32'})"
    candidates: List[Tuple[str, Any, Dict[str, Any]]] = [
        ("PyTorch FP32", YOLO(str(pt_path)), {"imgsz": imgsz, "agnostic_nms": False, "verbose": False, **_fp16_kwargs(False)}),
        ("PyTorch FP16", YOLO(str(pt_path)), {"imgsz": imgsz, "agnostic_nms": False, "verbose": False, **_fp16_kwargs(True)}),
        (eng_label, YOLO(str(engine_path), task=task), {"imgsz": imgsz, "agnostic_nms": False, "verbose": False}),
    ]

    stats: Dict[str, Dict[str, float]] = {}
    for label, model, kwargs in candidates:
        for _ in range(warmup):
            model.predict(frame, **kwargs)
        torch.cuda.synchronize()

        wall_ms: List[float] = []
        inf_ms: List[float] = []
        pre_ms: List[float] = []
        post_ms: List[float] = []
        last_dets = 0
        for _ in range(iters):
            t0 = time.perf_counter()
            res = model.predict(frame, **kwargs)[0]
            torch.cuda.synchronize()
            wall_ms.append((time.perf_counter() - t0) * 1000.0)
            inf_ms.append(float(res.speed.get("inference", 0.0)))
            pre_ms.append(float(res.speed.get("preprocess", 0.0)))
            post_ms.append(float(res.speed.get("postprocess", 0.0)))
            last_dets = len(res.boxes) if res.boxes is not None else 0

        arr = np.asarray(wall_ms, dtype=np.float64)
        mean = float(arr.mean())
        p50 = float(np.median(arr))
        p95 = float(np.percentile(arr, 95))
        fps = 1000.0 / mean
        gpu_inf = float(np.mean(inf_ms))
        stats[label] = {
            "mean_ms": mean,
            "p50_ms": p50,
            "p95_ms": p95,
            "fps": fps,
            "pre_ms": float(np.mean(pre_ms)),
            "inf_ms": gpu_inf,
            "post_ms": float(np.mean(post_ms)),
            "dets": float(last_dets),
        }
        print(
            f"  {label:<14s} | predict: mean={mean:6.2f} ms  p50={p50:6.2f} ms  p95={p95:6.2f} ms  "
            f"({fps:6.1f} FPS) | GPU inf={gpu_inf:5.2f} ms (pre={np.mean(pre_ms):.2f}, post={np.mean(post_ms):.2f}) | dets={last_dets}"
        )

    pt32 = stats["PyTorch FP32"]
    pt16 = stats["PyTorch FP16"]
    eng = stats[eng_label]
    print(
        f"  Speedup ({eng_label} vs PyTorch FP32): "
        f"{pt32['mean_ms'] / eng['mean_ms']:.2f}x end-to-end ({pt32['fps']:.1f} -> {eng['fps']:.1f} FPS), "
        f"{pt32['inf_ms'] / eng['inf_ms']:.2f}x GPU inference ({pt32['inf_ms']:.2f} -> {eng['inf_ms']:.2f} ms)"
    )
    print(
        f"  Speedup ({eng_label} vs PyTorch FP16): "
        f"{pt16['mean_ms'] / eng['mean_ms']:.2f}x end-to-end ({pt16['fps']:.1f} -> {eng['fps']:.1f} FPS), "
        f"{pt16['inf_ms'] / eng['inf_ms']:.2f}x GPU inference ({pt16['inf_ms']:.2f} -> {eng['inf_ms']:.2f} ms)"
    )
    return stats


def _rasterize_poly(poly: np.ndarray, h: int, w: int) -> np.ndarray:
    mask = np.zeros((h, w), dtype=np.uint8)
    if len(poly) >= 3:
        pts = np.round(poly).astype(np.int32)
        cv2.fillPoly(mask, [pts], 1)
    return mask


def _mask_area_centroid(mask: np.ndarray) -> Tuple[float, float]:
    ys, xs = np.nonzero(mask)
    if len(xs) == 0:
        return (0.0, 0.0)
    return (float(xs.mean()), float(ys.mean()))


def _bbox_iou(a: np.ndarray, b: np.ndarray) -> float:
    ix1, iy1 = max(float(a[0]), float(b[0])), max(float(a[1]), float(b[1]))
    ix2, iy2 = min(float(a[2]), float(b[2])), min(float(a[3]), float(b[3]))
    iw, ih = max(0.0, ix2 - ix1), max(0.0, iy2 - iy1)
    inter = iw * ih
    if inter <= 0.0:
        return 0.0
    area_a = max(0.0, float(a[2] - a[0])) * max(0.0, float(a[3] - a[1]))
    area_b = max(0.0, float(b[2] - b[0])) * max(0.0, float(b[3] - b[1]))
    union = area_a + area_b - inter
    return inter / union if union > 0.0 else 0.0


def run_parity_check(
    pt_path: Path,
    engine_path: Path,
    imgsz: int = 1280,
    task: str = "segment",
    num_frames: int = 30,
    parity_list: Path = DEFAULT_PARITY_LIST,
) -> Dict[str, Any]:
    """Compare .pt (FP32) vs .engine detections across validation frames."""
    from ultralytics import YOLO

    img_paths = _load_validation_images(parity_list, max_frames=num_frames)
    if not img_paths:
        raise FileNotFoundError(
            f"No validation images found from {parity_list}. Pass --parity-list to specify another file."
        )

    print(f"\n=== Parity Check (.pt FP32 vs .engine on {len(img_paths)} frames from {parity_list.name}) ===")
    m_pt = YOLO(str(pt_path))
    m_eng = YOLO(str(engine_path), task=task)

    mask_ious: List[float] = []
    bbox_ious: List[float] = []
    area_centroid_diffs: List[float] = []
    bbox_centroid_diffs: List[float] = []
    contour_centroid_diffs: List[float] = []
    conf_diffs: List[float] = []

    total_pt = 0
    total_eng = 0
    matched_total = 0
    cls_agreed = 0
    count_diff_frames = 0

    for img_path in img_paths:
        im = cv2.imread(str(img_path))
        if im is None:
            continue
        h, w = im.shape[:2]

        r_pt = m_pt.predict(im, imgsz=imgsz, agnostic_nms=False, verbose=False, **_fp16_kwargs(False))[0]
        r_en = m_eng.predict(im, imgsz=imgsz, agnostic_nms=False, verbose=False)[0]

        n_pt = len(r_pt.boxes) if r_pt.boxes is not None else 0
        n_en = len(r_en.boxes) if r_en.boxes is not None else 0
        total_pt += n_pt
        total_eng += n_en
        if n_pt != n_en:
            count_diff_frames += 1

        if n_pt == 0 or n_en == 0:
            continue

        has_masks = (
            task == "segment"
            and r_pt.masks is not None
            and r_en.masks is not None
            and len(r_pt.masks.xy) == n_pt
            and len(r_en.masks.xy) == n_en
        )
        pt_masks = [_rasterize_poly(p, h, w) for p in r_pt.masks.xy] if has_masks else []
        en_masks = [_rasterize_poly(p, h, w) for p in r_en.masks.xy] if has_masks else []

        pt_boxes = r_pt.boxes.xyxy.cpu().numpy()
        en_boxes = r_en.boxes.xyxy.cpu().numpy()
        pt_cls = r_pt.boxes.cls.cpu().numpy().astype(int)
        en_cls = r_en.boxes.cls.cpu().numpy().astype(int)
        pt_conf = r_pt.boxes.conf.cpu().numpy()
        en_conf = r_en.boxes.conf.cpu().numpy()

        # Greedy 1-to-1 matching by highest IoU (mask IoU for seg, bbox IoU for box).
        pairs: List[Tuple[float, int, int]] = []
        for i in range(n_pt):
            for j in range(n_en):
                if has_masks:
                    inter = int(np.logical_and(pt_masks[i], en_masks[j]).sum())
                    union = int(np.logical_or(pt_masks[i], en_masks[j]).sum())
                    score = (inter / union) if union > 0 else 0.0
                else:
                    score = _bbox_iou(pt_boxes[i], en_boxes[j])
                pairs.append((score, i, j))
        pairs.sort(key=lambda t: t[0], reverse=True)

        used_pt, used_en = set(), set()
        for score, i, j in pairs:
            if score < 0.30 or i in used_pt or j in used_en:
                continue
            used_pt.add(i)
            used_en.add(j)
            matched_total += 1

            if pt_cls[i] == en_cls[j]:
                cls_agreed += 1

            conf_diffs.append(abs(float(pt_conf[i]) - float(en_conf[j])))
            bbox_ious.append(_bbox_iou(pt_boxes[i], en_boxes[j]))

            bc_pt = ((pt_boxes[i][0] + pt_boxes[i][2]) * 0.5, (pt_boxes[i][1] + pt_boxes[i][3]) * 0.5)
            bc_en = ((en_boxes[j][0] + en_boxes[j][2]) * 0.5, (en_boxes[j][1] + en_boxes[j][3]) * 0.5)
            bbox_centroid_diffs.append(float(np.hypot(bc_pt[0] - bc_en[0], bc_pt[1] - bc_en[1])))

            if has_masks:
                mask_ious.append(score)
                ac_pt = _mask_area_centroid(pt_masks[i])
                ac_en = _mask_area_centroid(en_masks[j])
                area_centroid_diffs.append(float(np.hypot(ac_pt[0] - ac_en[0], ac_pt[1] - ac_en[1])))

                if len(r_pt.masks.xy[i]) > 0 and len(r_en.masks.xy[j]) > 0:
                    cc_pt = r_pt.masks.xy[i].mean(axis=0)
                    cc_en = r_en.masks.xy[j].mean(axis=0)
                    contour_centroid_diffs.append(float(np.hypot(cc_pt[0] - cc_en[0], cc_pt[1] - cc_en[1])))

    cls_pct = 100.0 * cls_agreed / max(1, matched_total)
    summary: Dict[str, Any] = {
        "frames": len(img_paths),
        "total_pt": total_pt,
        "total_eng": total_eng,
        "matched": matched_total,
        "count_diff_frames": count_diff_frames,
        "cls_agreed": cls_agreed,
        "cls_agreement_pct": cls_pct,
        "mean_mask_iou": float(np.mean(mask_ious)) if mask_ious else None,
        "median_mask_iou": float(np.median(mask_ious)) if mask_ious else None,
        "min_mask_iou": float(np.min(mask_ious)) if mask_ious else None,
        "mean_bbox_iou": float(np.mean(bbox_ious)) if bbox_ious else None,
        "mean_area_centroid_diff_px": float(np.mean(area_centroid_diffs)) if area_centroid_diffs else None,
        "p95_area_centroid_diff_px": float(np.percentile(area_centroid_diffs, 95)) if area_centroid_diffs else None,
        "max_area_centroid_diff_px": float(np.max(area_centroid_diffs)) if area_centroid_diffs else None,
        "mean_bbox_centroid_diff_px": float(np.mean(bbox_centroid_diffs)) if bbox_centroid_diffs else None,
        "mean_contour_centroid_diff_px": float(np.mean(contour_centroid_diffs)) if contour_centroid_diffs else None,
        "mean_conf_diff": float(np.mean(conf_diffs)) if conf_diffs else None,
        "max_conf_diff": float(np.max(conf_diffs)) if conf_diffs else None,
    }

    print(f"  Detections          : pt={total_pt}, engine={total_eng}, matched={matched_total}, count_diff_frames={count_diff_frames}")
    print(f"  Class agreement     : {cls_agreed}/{matched_total} ({cls_pct:.2f}%)")
    if mask_ious:
        print(
            f"  Mask IoU            : mean={summary['mean_mask_iou']:.4f}, "
            f"median={summary['median_mask_iou']:.4f}, min={summary['min_mask_iou']:.4f}"
        )
        print(
            f"  Mask-area centroid Δ: mean={summary['mean_area_centroid_diff_px']:.2f} px, "
            f"p95={summary['p95_area_centroid_diff_px']:.2f} px, max={summary['max_area_centroid_diff_px']:.2f} px"
        )
    if bbox_ious:
        print(
            f"  BBox IoU / center Δ : mean_iou={summary['mean_bbox_iou']:.4f}, "
            f"mean_center_diff={summary['mean_bbox_centroid_diff_px']:.2f} px"
        )
    if contour_centroid_diffs:
        print(
            f"  Contour-mean Δ      : mean={summary['mean_contour_centroid_diff_px']:.2f} px "
            f"(p95={float(np.percentile(contour_centroid_diffs, 95)):.2f} px)"
        )
    if conf_diffs:
        print(f"  Confidence Δ        : mean={summary['mean_conf_diff']:.4f}, max={summary['max_conf_diff']:.4f}")

    ok = (
        matched_total > 0
        and cls_pct >= 98.0
        and (summary["mean_mask_iou"] is None or summary["mean_mask_iou"] >= 0.90)
        and (summary["mean_area_centroid_diff_px"] is None or summary["mean_area_centroid_diff_px"] <= 3.0)
    )
    print(f"  Parity verdict      : {'PASS ✅' if ok else 'WARN ⚠️  (review metrics above)'}")
    summary["passed"] = ok
    return summary


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Export a YOLO .pt model to a TensorRT .engine with sidecar metadata.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument("model", type=Path, help="Path to source YOLO .pt model")
    p.add_argument("--imgsz", type=int, default=1280, help="Static square inference resolution")
    p.add_argument(
        "--half",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Build FP16 TensorRT engine (use --no-half for FP32)",
    )
    p.add_argument("--workspace", type=float, default=8.0, help="TensorRT workspace limit in GiB")
    p.add_argument("--batch", type=int, default=1, help="Static batch size")
    p.add_argument("--device", type=str, default="0", help="CUDA device index (e.g. 0)")
    p.add_argument(
        "--simplify",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Run onnxslim before building engine (default: auto if onnxslim is installed)",
    )
    p.add_argument("--output", type=Path, default=None, help="Output .engine path (default: next to MODEL.pt)")
    p.add_argument("--keep-onnx", action="store_true", help="Keep intermediate .onnx alongside .engine")
    p.add_argument("--benchmark", action="store_true", help="Benchmark .pt (FP32 & FP16) vs .engine latency")
    p.add_argument("--parity-check", action="store_true", help="Compare .pt vs .engine accuracy on validation frames")
    p.add_argument("--parity-frames", type=int, default=30, help="Number of frames for --parity-check")
    p.add_argument("--parity-list", type=Path, default=DEFAULT_PARITY_LIST, help="Validation image list for parity check")
    p.add_argument("--warmup", type=int, default=15, help="Benchmark warmup frames")
    p.add_argument("--iters", type=int, default=100, help="Benchmark timed frames")
    p.add_argument("--verbose", action="store_true", help="Verbose TensorRT builder logs")
    return p


def main(argv: Optional[List[str]] = None) -> int:
    args = build_parser().parse_args(argv)
    engine_path, meta_path = export_tensorrt(
        pt_path=args.model,
        output_path=args.output,
        imgsz=args.imgsz,
        half=args.half,
        workspace=args.workspace,
        batch=args.batch,
        device=args.device,
        simplify=args.simplify,
        keep_onnx=args.keep_onnx,
        verbose=args.verbose,
    )
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    task = str(meta.get("task", "segment"))

    if args.benchmark:
        run_benchmark(
            pt_path=args.model,
            engine_path=engine_path,
            imgsz=args.imgsz,
            engine_half=args.half,
            task=task,
            warmup=args.warmup,
            iters=args.iters,
            parity_list=args.parity_list,
        )

    if args.parity_check:
        parity = run_parity_check(
            pt_path=args.model,
            engine_path=engine_path,
            imgsz=args.imgsz,
            task=task,
            num_frames=args.parity_frames,
            parity_list=args.parity_list,
        )
        if not parity.get("passed"):
            return 2

    return 0


if __name__ == "__main__":
    sys.exit(main())
