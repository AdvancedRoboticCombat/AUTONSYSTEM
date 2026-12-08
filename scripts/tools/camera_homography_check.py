#!/usr/bin/env python3
"""Camera, lens intrinsics, homography, coordinate handedness & YOLO validator.

Modes:
  --offline   No camera needed:
                * Validates nemesis_dashboard/vision/camera_calibration.npz
                  (camera matrix, distortion coeffs, image size, focal lengths,
                  principal point, RMS error, undistortion sanity).
                * Validates HOMOG_DEST & DEFAULT_CLICKED_POINTS in
                  nemesis_dashboard/backend/config.py plus reference homography
                  (fight_video_homography.json or --homography-json):
                  reprojection error, condition number (raw + Hartley-normalized),
                  arena bounds, and automatic coordinate handedness (`y_down`)
                  via homography Jacobian determinant det(J).
                * Verifies YOLO model files exist, load on CUDA, expose expected
                  classes, and benchmarks inference latency.
  --live      Default when --offline is omitted. Adds hardware checks:
                * Verifies OpenCV GStreamer support and lists GigE cameras via
                  arv-tool-0.8.
                * Opens the GStreamer pipeline, measures live FPS & jitter,
                  exposure / brightness / clipping / sharpness stats, live
                  undistortion timing, and live YOLO inference latency.

Usage:
    .venv/bin/python scripts/tools/camera_homography_check.py --offline
    .venv/bin/python scripts/tools/camera_homography_check.py --offline --require-floor-homography
    .venv/bin/python scripts/tools/camera_homography_check.py --live --seconds 5
"""

from __future__ import annotations

import argparse
import json
import math
import os
import re
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional

# Ensure Ultralytics never tries to hit the network or pip-install anything.
os.environ.setdefault("YOLO_OFFLINE", "1")
os.environ.setdefault("YOLO_AUTOINSTALL", "false")

import cv2
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "scripts"))
from test_exports import queue_files
DASHBOARD_DIR = REPO_ROOT / "nemesis_dashboard"
if str(DASHBOARD_DIR) not in sys.path:
    sys.path.insert(0, str(DASHBOARD_DIR))

from backend import config as dash_config  # noqa: E402

DEFAULT_INTRINSICS_PATH = DASHBOARD_DIR / "vision" / "camera_calibration.npz"
DEFAULT_ARENA_HOMOGRAPHY_PATH = DASHBOARD_DIR / "arena_homography.json"
DEFAULT_CAMERA_SETTINGS_PATH = DASHBOARD_DIR / "camera_settings.json"
DEFAULT_POLICY_YAML = REPO_ROOT / "nemesis_policy_engine" / "config" / "saw_policy.yaml"
DEFAULT_SIM2REAL_YAML = REPO_ROOT / "SIM2REAL" / "settings.yaml"
EXPECTED_CAMERA_SIZE = (1920, 1440)


def validate_camera_settings(path: Path = DEFAULT_CAMERA_SETTINGS_PATH) -> dict[str, Any]:
    """Validate nemesis_dashboard/camera_settings.json (GigE camera ROI, exposure, IP, YOLO size)."""
    checks: list[dict[str, str]] = []
    info: dict[str, Any] = {"path": str(path), "exists": path.is_file(), "checks": checks}
    if not path.is_file():
        checks.append({
            "name": "camera_settings_json",
            "status": "WARN",
            "detail": f"Missing {path.name} (will be created when running scripts/camera.sh)",
        })
        return info
    try:
        cfg = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(cfg, dict):
            raise ValueError("JSON root must be an object")
    except Exception as exc:
        checks.append({"name": "camera_settings_json", "status": "FAIL", "detail": f"Invalid JSON: {exc}"})
        return info

    w = int(cfg.get("Width", 0) or 0)
    h = int(cfg.get("Height", 0) or 0)
    fps = float(cfg.get("AcquisitionFrameRate", 0.0) or 0.0)
    exp = float(cfg.get("ExposureTime", 0.0) or 0.0)
    pix = str(cfg.get("PixelFormat", ""))
    ip = str(cfg.get("CameraIP", ""))
    orient = str(cfg.get("Orientation", ""))
    yolo_sz = int(cfg.get("YOLOSize", 0) or 0)

    info.update({
        "camera_ip": ip,
        "orientation": orient,
        "resolution": [w, h],
        "fps": round(fps, 2),
        "exposure_us": round(exp, 1),
        "pixel_format": pix,
        "yolo_size": yolo_sz,
    })

    issues = []
    if w <= 0 or h <= 0:
        issues.append(f"invalid Width/Height ({w}x{h})")
    if exp <= 0 or exp > 100000:
        issues.append(f"unusual ExposureTime={exp}")
    if fps <= 0:
        issues.append(f"invalid AcquisitionFrameRate={fps}")
    if not pix:
        issues.append("missing PixelFormat")

    if issues:
        checks.append({"name": "camera_settings_json", "status": "FAIL", "detail": "; ".join(issues)})
    else:
        checks.append({
            "name": "camera_settings_json",
            "status": "PASS",
            "detail": f"{w}x{h} {pix} @ {fps:.1f} FPS, exp={exp:.0f}us, IP={ip or 'auto'}, "
            f"orient={orient or 'normal'}, YOLOSize={yolo_sz}",
        })
    return info


def _read_yaml_simple(path: Path) -> dict[str, Any]:
    """Read YAML safely using PyYAML if available, else minimal line parser."""
    if not path.is_file():
        return {}
    try:
        import yaml  # type: ignore

        data = yaml.safe_load(path.read_text()) or {}
        if isinstance(data, dict) and "/**" in data and isinstance(data["/**"], dict):
            return data["/**"].get("ros__parameters", {}) or {}
        return data if isinstance(data, dict) else {}
    except Exception:
        out: dict[str, Any] = {}
        for raw in path.read_text().splitlines():
            line = raw.split("#", 1)[0].strip()
            if ":" not in line:
                continue
            k, v = [p.strip() for p in line.split(":", 1)]
            if v.lower() in ("true", "false"):
                out[k] = v.lower() == "true"
            else:
                v_unq = v.strip("'\"")
                try:
                    out[k] = float(v_unq)
                except ValueError:
                    out[k] = v_unq
        return out


def _hartley_norm_matrix(pts: np.ndarray) -> np.ndarray:
    mean = np.mean(pts, axis=0)
    dists = np.linalg.norm(pts - mean, axis=1)
    mean_dist = float(np.mean(dists))
    scale = math.sqrt(2.0) / max(mean_dist, 1e-9)
    return np.array(
        [
            [scale, 0.0, -scale * mean[0]],
            [0.0, scale, -scale * mean[1]],
            [0.0, 0.0, 1.0],
        ],
        dtype=np.float64,
    )


def validate_intrinsics(path: Path) -> dict[str, Any]:
    """Validate camera_calibration.npz matrix, distortion, size, RMS, and undistortion."""
    checks: list[dict[str, str]] = []
    info: dict[str, Any] = {"path": str(path), "exists": path.is_file(), "checks": checks}

    if not path.is_file():
        checks.append({
            "name": "intrinsics_file",
            "status": "FAIL",
            "detail": f"Missing {path}. Run scripts/calibrate.sh camera to calibrate.",
        })
        return info

    try:
        data = np.load(str(path))
    except Exception as exc:
        checks.append({"name": "intrinsics_load", "status": "FAIL", "detail": f"Could not load npz: {exc}"})
        return info

    keys = list(data.files)
    info["keys"] = keys
    missing = [k for k in ("camera_matrix", "dist_coeffs") if k not in data]
    if missing:
        checks.append({"name": "intrinsics_keys", "status": "FAIL", "detail": f"Missing required keys: {missing}"})
        return info

    K = np.asarray(data["camera_matrix"], dtype=np.float64)
    D = np.asarray(data["dist_coeffs"], dtype=np.float64)
    w = int(data["image_width"]) if "image_width" in data else None
    h = int(data["image_height"]) if "image_height" in data else None
    if (w is None or h is None) and "image_size" in data:
        sz = np.asarray(data["image_size"]).ravel()
        if sz.size >= 2:
            w, h = int(sz[0]), int(sz[1])
    rms = float(data["rms_reprojection_error"]) if "rms_reprojection_error" in data else None
    floor_rms_ft = float(data["floor_rms_ft"]) if "floor_rms_ft" in data else None
    div_k1 = float(data["division_k1"]) if "division_k1" in data else None

    if K.shape != (3, 3) or not np.all(np.isfinite(K)):
        checks.append({"name": "camera_matrix", "status": "FAIL", "detail": f"Invalid K shape={K.shape} or non-finite values"})
        return info

    if D.size not in (4, 5, 8, 12, 14) or not np.all(np.isfinite(D)):
        checks.append({"name": "dist_coeffs", "status": "FAIL", "detail": f"Invalid dist_coeffs shape={D.shape} or non-finite"})
        return info

    fx, fy = float(K[0, 0]), float(K[1, 1])
    cx, cy = float(K[0, 2]), float(K[1, 2])
    skew = float(K[0, 1])
    aspect = fx / fy if fy > 0 else float("inf")

    info.update({
        "image_size": [w, h] if (w and h) else None,
        "fx": round(fx, 3),
        "fy": round(fy, 3),
        "cx": round(cx, 3),
        "cy": round(cy, 3),
        "aspect_fx_fy": round(aspect, 4),
        "dist_coeffs": [round(float(x), 6) for x in D.ravel()],
        "rms_reprojection_error_px": round(rms, 4) if rms is not None else None,
        "floor_rms_ft": round(floor_rms_ft, 4) if floor_rms_ft is not None else None,
        "division_k1": round(div_k1, 5) if div_k1 is not None else None,
    })

    # Matrix structure & focal length checks
    bottom_ok = abs(K[2, 0]) < 1e-6 and abs(K[2, 1]) < 1e-6 and abs(K[2, 2] - 1.0) < 1e-6 and abs(K[1, 0]) < 1e-6
    if not bottom_ok or fx <= 0 or fy <= 0:
        checks.append({"name": "camera_matrix", "status": "FAIL", "detail": f"Malformed K: fx={fx:.2f} fy={fy:.2f} K[2]={K[2].tolist()}"})
    elif not (0.85 <= aspect <= 1.15):
        checks.append({"name": "camera_matrix", "status": "FAIL", "detail": f"Suspicious focal ratio fx/fy={aspect:.3f} (fx={fx:.1f}, fy={fy:.1f})"})
    elif not (0.95 <= aspect <= 1.05) or abs(skew) > 1.0:
        checks.append({"name": "camera_matrix", "status": "WARN", "detail": f"fx={fx:.1f} fy={fy:.1f} ratio={aspect:.3f} skew={skew:.3f}"})
    else:
        checks.append({"name": "camera_matrix", "status": "PASS", "detail": f"fx={fx:.1f} fy={fy:.1f} (ratio={aspect:.3f}), cx={cx:.1f} cy={cy:.1f}"})

    # Image size & principal point check
    if w and h:
        cx_off = abs(cx - w / 2.0) / w
        cy_off = abs(cy - h / 2.0) / h
        if cx_off > 0.30 or cy_off > 0.30 or not (0 < cx < w and 0 < cy < h):
            checks.append({"name": "principal_point", "status": "FAIL", "detail": f"(cx,cy)=({cx:.1f},{cy:.1f}) far from center ({w/2:.0f},{h/2:.0f})"})
        elif cx_off > 0.15 or cy_off > 0.15:
            checks.append({"name": "principal_point", "status": "WARN", "detail": f"(cx,cy)=({cx:.1f},{cy:.1f}) offset >15% from ({w/2:.0f},{h/2:.0f})"})
        else:
            size_note = "" if (w, h) == EXPECTED_CAMERA_SIZE else f" (default camera_setup is {EXPECTED_CAMERA_SIZE[0]}x{EXPECTED_CAMERA_SIZE[1]})"
            checks.append({"name": "principal_point", "status": "PASS", "detail": f"{w}x{h}, (cx,cy)=({cx:.1f},{cy:.1f}) within {max(cx_off, cy_off)*100:.1f}% of center{size_note}"})
        # Horizontal FOV estimate
        hfov_deg = math.degrees(2.0 * math.atan2(w / 2.0, fx))
        vfov_deg = math.degrees(2.0 * math.atan2(h / 2.0, fy))
        info["fov_deg"] = {"horizontal": round(hfov_deg, 2), "vertical": round(vfov_deg, 2)}
    else:
        checks.append({"name": "image_size", "status": "WARN", "detail": "image_width / image_height not recorded in .npz"})

    # RMS reprojection error check
    if rms is not None:
        if rms <= 1.0:
            checks.append({"name": "intrinsics_rms", "status": "PASS", "detail": f"RMS reprojection error = {rms:.4f} px (<= 1.0 px)"})
        elif rms <= 3.0:
            checks.append({
                "name": "intrinsics_rms",
                "status": "WARN",
                "detail": f"RMS reprojection error = {rms:.4f} px (> 1.0 px; consider re-calibrating with 15+ varied chessboard views)",
            })
        else:
            checks.append({"name": "intrinsics_rms", "status": "FAIL", "detail": f"RMS reprojection error = {rms:.4f} px (> 3.0 px; recalibrate lens!)"})
    elif floor_rms_ft is not None:
        div_note = f", division_k1={div_k1:.5f}" if div_k1 is not None else ""
        st = "PASS" if floor_rms_ft <= 0.75 else ("WARN" if floor_rms_ft <= 1.5 else "FAIL")
        checks.append({
            "name": "intrinsics_floor_rms",
            "status": st,
            "detail": f"Floor calibration RMS = {floor_rms_ft:.3f} ft{div_note}",
        })

    # Distortion & undistortion grid sanity check
    test_w, test_h = (w or 1920), (h or 1440)
    gx, gy = np.meshgrid(np.linspace(0.05 * test_w, 0.95 * test_w, 5), np.linspace(0.05 * test_h, 0.95 * test_h, 5))
    pts = np.stack([gx.ravel(), gy.ravel()], axis=1).reshape(-1, 1, 2).astype(np.float64)
    try:
        undist = cv2.undistortPoints(pts, K, D, P=K).reshape(-1, 2)
        if not np.all(np.isfinite(undist)):
            checks.append({"name": "undistort_sanity", "status": "FAIL", "detail": "cv2.undistortPoints produced non-finite coordinates"})
        else:
            shifts = np.linalg.norm(undist - pts.reshape(-1, 2), axis=1)
            max_shift = float(np.max(shifts))
            info["max_undistort_shift_px"] = round(max_shift, 2)
            if max_shift > 0.5 * max(test_w, test_h):
                checks.append({"name": "undistort_sanity", "status": "WARN", "detail": f"Extreme distortion shift up to {max_shift:.1f} px (check dist_coeffs)"})
            else:
                checks.append({"name": "undistort_sanity", "status": "PASS", "detail": f"25-point undistortion grid valid (max corner shift {max_shift:.1f} px)"})
    except Exception as exc:
        checks.append({"name": "undistort_sanity", "status": "FAIL", "detail": f"cv2.undistortPoints failed: {exc}"})

    return info


def evaluate_homography_points(
    label: str,
    src_points: list,
    dst_points: list,
    policy_y_down: Optional[bool] = None,
    policy_units: str = "ft",
    policy_arena: Optional[tuple[float, float]] = None,
    max_rms_warn: float = 1.0,
    max_rms_fail: float = 3.0,
) -> dict[str, Any]:
    """Evaluate a pixel -> arena planar homography including Jacobian y_down handedness."""
    checks: list[dict[str, str]] = []
    res: dict[str, Any] = {"label": label, "num_points": len(src_points), "checks": checks}

    if len(src_points) != len(dst_points):
        checks.append({
            "name": f"{label}_count",
            "status": "FAIL",
            "detail": f"Point count mismatch: {len(src_points)} pixel points vs {len(dst_points)} arena points",
        })
        return res

    if len(src_points) < 4:
        checks.append({
            "name": f"{label}_count",
            "status": "FAIL",
            "detail": f"Need >= 4 point pairs, got {len(src_points)}",
        })
        return res

    src = np.asarray(src_points, dtype=np.float64).reshape(-1, 2)
    dst = np.asarray(dst_points, dtype=np.float64).reshape(-1, 2)
    if not (np.all(np.isfinite(src)) and np.all(np.isfinite(dst))):
        checks.append({"name": f"{label}_finite", "status": "FAIL", "detail": "Non-finite coordinates in homography points"})
        return res

    H, mask = cv2.findHomography(src.astype(np.float32), dst.astype(np.float32), cv2.RANSAC, 5.0)
    if H is None or not np.all(np.isfinite(H)):
        checks.append({"name": f"{label}_solve", "status": "FAIL", "detail": "cv2.findHomography failed (points may be collinear)"})
        return res

    inliers = int(mask.sum()) if mask is not None else len(src)
    inlier_ratio = inliers / len(src)

    # Forward reprojection error (pixel -> arena)
    src_h = np.hstack([src, np.ones((len(src), 1), dtype=np.float64)])
    proj = (H @ src_h.T).T
    w = proj[:, 2]
    if np.any(np.abs(w) < 1e-9):
        checks.append({"name": f"{label}_projective", "status": "FAIL", "detail": "Homography maps a calibration point to infinity (w ~ 0)"})
        return res

    pred_dst = proj[:, :2] / w[:, None]
    err_arena = np.linalg.norm(pred_dst - dst, axis=1)
    rms_arena = float(math.sqrt(np.mean(err_arena ** 2)))
    max_arena = float(np.max(err_arena))

    # Inverse reprojection error (arena -> pixel)
    try:
        H_inv = np.linalg.inv(H)
        dst_h = np.hstack([dst, np.ones((len(dst), 1), dtype=np.float64)])
        proj_px = (H_inv @ dst_h.T).T
        pred_src = proj_px[:, :2] / proj_px[:, 2:3]
        rms_px = float(math.sqrt(np.mean(np.sum((pred_src - src) ** 2, axis=1))))
    except np.linalg.LinAlgError:
        checks.append({"name": f"{label}_invertible", "status": "FAIL", "detail": "Homography matrix H is singular"})
        return res

    # Condition numbers: raw + Hartley-normalized
    cond_raw = float(np.linalg.cond(H))
    T_src = _hartley_norm_matrix(src)
    T_dst = _hartley_norm_matrix(dst)
    H_norm = T_dst @ H @ np.linalg.inv(T_src)
    cond_norm = float(np.linalg.cond(H_norm))

    # Automatic coordinate handedness via homography Jacobian determinant:
    # For projective mapping f(u,v) = (H [u,v,1]^T)[:2] / w, det(J(u,v)) = det(H) / w^3.
    # This quantity is invariant to nonzero scalar scaling of H (even negative scaling).
    # In image coordinates, +u is right and +v is down (CLOCKWISE from above).
    #   det(J) < 0  => orientation-reversing => arena (X, Y) is CCW / right-handed => y_down: false
    #   det(J) > 0  => orientation-preserving => arena (X, Y) is CW / image-style  => y_down: true
    det_H = float(np.linalg.det(H))
    det_J_pts = det_H / (w ** 3)
    centroid_u, centroid_v = float(np.mean(src[:, 0])), float(np.mean(src[:, 1]))
    w_c = float(H[2, 0] * centroid_u + H[2, 1] * centroid_v + H[2, 2])
    det_J_center = det_H / (w_c ** 3) if abs(w_c) > 1e-12 else 0.0

    all_pos = bool(np.all(det_J_pts > 0))
    all_neg = bool(np.all(det_J_pts < 0))
    sign_consistent = all_pos or all_neg
    detected_y_down: Optional[bool] = None
    if sign_consistent:
        detected_y_down = bool(all_pos)  # det(J) > 0 => image-style CW => y_down: true

    # Arena bounds
    x_min, x_max = float(np.min(dst[:, 0])), float(np.max(dst[:, 0]))
    y_min, y_max = float(np.min(dst[:, 1])), float(np.max(dst[:, 1]))
    span_x = x_max - x_min
    span_y = y_max - y_min

    res.update({
        "inliers": inliers,
        "inlier_ratio": round(inlier_ratio, 4),
        "reprojection_rms_arena": round(rms_arena, 4),
        "reprojection_max_arena": round(max_arena, 4),
        "reprojection_rms_px": round(rms_px, 2),
        "cond_raw": round(cond_raw, 2),
        "cond_normalized": round(cond_norm, 3),
        "jacobian_det_center": det_J_center,
        "jacobian_det_min": float(np.min(det_J_pts)),
        "jacobian_det_max": float(np.max(det_J_pts)),
        "jacobian_sign_consistent": sign_consistent,
        "detected_y_down": detected_y_down,
        "arena_bounds": {
            "x_min": round(x_min, 3),
            "x_max": round(x_max, 3),
            "y_min": round(y_min, 3),
            "y_max": round(y_max, 3),
            "span_x": round(span_x, 3),
            "span_y": round(span_y, 3),
        },
    })

    # Checks
    # 1. Reprojection error & inliers
    if inlier_ratio < 0.75 or rms_arena > max_rms_fail:
        checks.append({
            "name": f"{label}_reproj",
            "status": "FAIL",
            "detail": f"RMS={rms_arena:.3f} {policy_units} (max={max_arena:.3f}), px_rms={rms_px:.1f}px, inliers={inliers}/{len(src)}",
        })
    elif rms_arena > max_rms_warn or inlier_ratio < 0.95:
        checks.append({
            "name": f"{label}_reproj",
            "status": "WARN",
            "detail": f"RMS={rms_arena:.3f} {policy_units} (max={max_arena:.3f}), px_rms={rms_px:.1f}px, inliers={inliers}/{len(src)}",
        })
    else:
        checks.append({
            "name": f"{label}_reproj",
            "status": "PASS",
            "detail": f"RMS={rms_arena:.3f} {policy_units} (max={max_arena:.3f}), px_rms={rms_px:.1f}px, inliers={inliers}/{len(src)}",
        })

    # 2. Condition number (Hartley-normalized is scale-free)
    if cond_norm > 1000.0:
        checks.append({
            "name": f"{label}_conditioning",
            "status": "FAIL",
            "detail": f"Poorly conditioned homography: norm_cond={cond_norm:.1f} (raw={cond_raw:.0f}); points near-collinear!",
        })
    elif cond_norm > 100.0:
        checks.append({
            "name": f"{label}_conditioning",
            "status": "WARN",
            "detail": f"Elevated homography condition number: norm_cond={cond_norm:.1f} (raw={cond_raw:.0f})",
        })
    else:
        checks.append({
            "name": f"{label}_conditioning",
            "status": "PASS",
            "detail": f"norm_cond={cond_norm:.2f} (raw={cond_raw:.0f})",
        })

    # 3. Handedness (y_down) via Jacobian determinant
    if not sign_consistent:
        checks.append({
            "name": f"{label}_handedness",
            "status": "FAIL",
            "detail": f"Jacobian det(J) changes sign across points [{np.min(det_J_pts):.2e}..{np.max(det_J_pts):.2e}]! "
            "Homography folds / crosses vanishing line — check clicked point order!",
        })
    else:
        hand_desc = (
            "CW / image-style (+y down in image) -> set y_down: true"
            if detected_y_down
            else "CCW / right-handed (+y up in image) -> set y_down: false"
        )
        if policy_y_down is not None and label in ("floor_homography", "arena_homography") and detected_y_down != policy_y_down:
            checks.append({
                "name": f"{label}_handedness",
                "status": "FAIL",
                "detail": f"HANDEDNESS MISMATCH! det(J)={det_J_center:+.3e} says y_down={str(detected_y_down).lower()} "
                f"({hand_desc}), but saw_policy.yaml has y_down={str(policy_y_down).lower()}! Every turn would be mirrored!",
            })
        else:
            extra = ""
            if policy_y_down is not None and detected_y_down != policy_y_down:
                extra = f" [note: saw_policy.yaml currently has y_down: {str(policy_y_down).lower()}]"
            checks.append({
                "name": f"{label}_handedness",
                "status": "PASS",
                "detail": f"det(J)={det_J_center:+.3e} -> {hand_desc}{extra}",
            })

    # 4. Arena bounds sanity
    if span_x <= 0.1 or span_y <= 0.1:
        checks.append({"name": f"{label}_bounds", "status": "FAIL", "detail": f"Degenerate arena span {span_x:.2f} x {span_y:.2f}"})
    else:
        scale_ft = 1.0 if policy_units == "ft" else 1.0 / 0.3048
        span_x_ft, span_y_ft = span_x * scale_ft, span_y * scale_ft
        bounds_status = "PASS"
        bounds_note = ""
        if span_x_ft > 48.5 or span_y_ft > 48.5:
            bounds_status = "WARN"
            bounds_note = " (exceeds 48 ft BattleBox frame!)"
        elif policy_arena is not None and policy_arena[0] > 0 and policy_arena[1] > 0:
            if span_x_ft > policy_arena[0] + 1.0 or span_y_ft > policy_arena[1] + 1.0:
                bounds_status = "WARN"
                bounds_note = f" (exceeds saw_policy.yaml {policy_arena[0]:.0f}x{policy_arena[1]:.0f} ft)"
        checks.append({
            "name": f"{label}_bounds",
            "status": bounds_status,
            "detail": f"x=[{x_min:.1f}..{x_max:.1f}], y=[{y_min:.1f}..{y_max:.1f}] ({span_x:.1f} x {span_y:.1f} {policy_units}){bounds_note}",
        })

    return res


def validate_homography_configs(
    require_floor: bool,
    custom_json: Optional[Path] = None,
    camera_settings_info: Optional[dict[str, Any]] = None,
) -> dict[str, Any]:
    """Validate arena_homography.json, config.py floor homography, and fight_video_homography.json."""
    from utils.homography import Homography

    checks: list[dict[str, str]] = []
    policy = _read_yaml_simple(DEFAULT_POLICY_YAML)
    policy_y_down = bool(policy["y_down"]) if "y_down" in policy else None
    policy_units = str(policy.get("units", "ft"))
    policy_arena = (
        float(policy.get("arena_width_ft", 0.0)),
        float(policy.get("arena_height_ft", 0.0)),
    )

    result: dict[str, Any] = {
        "policy_yaml": {
            "path": str(DEFAULT_POLICY_YAML),
            "units": policy_units,
            "origin": policy.get("origin"),
            "y_down": policy_y_down,
            "arena_width_ft": policy_arena[0],
            "arena_height_ft": policy_arena[1],
        },
        "arena_homography": None,
        "floor_homography": None,
        "reference_homography": None,
        "checks": checks,
    }

    has_active_floor = False

    # 1. Active arena_homography.json (Dec 4 BattleBox floor calibration + radial lens + painted walls)
    arena_json_rel = getattr(dash_config, "ARENA_HOMOGRAPHY_PATH", "arena_homography.json")
    arena_json_path = Path(dash_config.resolve(arena_json_rel))
    if arena_json_path.is_file():
        try:
            ar_data = json.loads(arena_json_path.read_text(encoding="utf-8"))
            px_pts = ar_data.get("pixel_points", [])
            ar_pts = ar_data.get("arena_points_ft") or ar_data.get("arena_points", [])
            lens = ar_data.get("lens")
            eval_px = px_pts
            if lens and len(px_pts) >= 4:
                H_helper = Homography(ar_pts, [], 0.0, lens=lens)
                eval_px = H_helper.undistort_points(px_pts).tolist()
            ar_eval = evaluate_homography_points(
                "arena_homography",
                eval_px,
                ar_pts,
                policy_y_down=policy_y_down,
                policy_units="ft",
                policy_arena=policy_arena,
            )
            ar_eval["path"] = str(arena_json_path)
            ar_eval["lens"] = lens
            ar_eval["image_size"] = ar_data.get("image_size")
            ar_eval["keep_out_count"] = len(ar_data.get("keep_out") or [])
            result["arena_homography"] = ar_eval
            checks.extend(ar_eval["checks"])
            if not any(c["status"] == "FAIL" for c in ar_eval["checks"]):
                has_active_floor = True

            # Cross-check arena_homography.json image_size vs camera_settings.json resolution
            ar_sz = ar_data.get("image_size")
            cam_sz = (camera_settings_info or {}).get("resolution")
            if ar_sz and cam_sz and len(ar_sz) == 2 and len(cam_sz) == 2 and cam_sz[0] > 0:
                if [int(ar_sz[0]), int(ar_sz[1])] != [int(cam_sz[0]), int(cam_sz[1])]:
                    checks.append({
                        "name": "arena_cam_size_match",
                        "status": "WARN",
                        "detail": f"arena_homography.json image_size={ar_sz} != camera_settings.json {cam_sz}!",
                    })
                else:
                    checks.append({
                        "name": "arena_cam_size_match",
                        "status": "PASS",
                        "detail": f"arena_homography.json matches camera_settings.json ({ar_sz[0]}x{ar_sz[1]}), "
                        f"{ar_eval['keep_out_count']} keep_out box(es), lens={'k1=' + str(lens.get('k1')) if lens else 'planar'}",
                    })
        except Exception as exc:
            checks.append({"name": "arena_homography", "status": "FAIL", "detail": f"Error reading {arena_json_path}: {exc}"})

    # 2. Fallback config.py floor homography (only required if arena_homography.json is absent)
    clicked = list(dash_config.DEFAULT_CLICKED_POINTS)
    dest = list(dash_config.HOMOG_DEST)
    dest3d = list(dash_config.HOMOG_DEST3D)

    if len(clicked) >= 4 and len(dest) >= 4:
        floor_eval = evaluate_homography_points(
            "floor_homography",
            clicked,
            dest,
            policy_y_down=policy_y_down,
            policy_units=policy_units,
            policy_arena=policy_arena,
        )
        result["floor_homography"] = floor_eval
        checks.extend(floor_eval["checks"])
        if not any(c["status"] == "FAIL" for c in floor_eval["checks"]):
            has_active_floor = True
    elif not has_active_floor:
        status = "FAIL" if require_floor else "WARN"
        detail = (
            f"No valid arena_homography.json and config.py has DEFAULT_CLICKED_POINTS={len(clicked)}, "
            f"HOMOG_DEST={len(dest)}, HOMOG_DEST3D={len(dest3d)} (need >= 4 pairs for floor/fight readiness)."
        )
        checks.append({"name": "floor_homography", "status": status, "detail": detail})

    # 3. Reference / custom homography JSON
    ref_path = custom_json if custom_json is not None else Path(dash_config.resolve(dash_config.FIGHT_HOMOGRAPHY_PATH))
    if ref_path.is_file():
        try:
            ref_data = json.loads(ref_path.read_text())
            px_pts = ref_data.get("pixel_points", [])
            ar_pts = ref_data.get("arena_points_ft") or ref_data.get("arena_points", [])
            lens = ref_data.get("lens")
            eval_px = px_pts
            if lens and len(px_pts) >= 4:
                H_helper = Homography(ar_pts, [], 0.0, lens=lens)
                eval_px = H_helper.undistort_points(px_pts).tolist()
            ref_eval = evaluate_homography_points(
                "custom_homography" if custom_json else "fight_video_ref",
                eval_px,
                ar_pts,
                policy_y_down=policy_y_down,
                policy_units="ft",
            )
            ref_eval["path"] = str(ref_path)
            result["reference_homography"] = ref_eval
            checks.extend(ref_eval["checks"])
        except Exception as exc:
            checks.append({"name": "reference_homography", "status": "FAIL", "detail": f"Error reading {ref_path}: {exc}"})
    elif custom_json is not None:
        checks.append({"name": "custom_homography", "status": "FAIL", "detail": f"File not found: {custom_json}"})
    else:
        checks.append({"name": "fight_video_ref", "status": "WARN", "detail": f"Reference file missing: {ref_path}"})

    return result


def validate_yolo_offline(
    model_path: Path,
    imgsz: int,
    run_bench: bool = True,
    bench_frames: int = 5,
) -> dict[str, Any]:
    """Check YOLO model files, CUDA availability, class names, and synthetic latency."""
    import torch
    from vision.yolo import YoloDetector

    checks: list[dict[str, str]] = []
    models_dir = DASHBOARD_DIR / "YOLO_models"
    available_models = sorted(p.name for p in models_dir.glob("*.pt")) if models_dir.is_dir() else []

    cuda_avail = bool(torch.cuda.is_available())
    gpu_name = torch.cuda.get_device_name(0) if cuda_avail else None

    info: dict[str, Any] = {
        "model_path": str(model_path),
        "imgsz": imgsz,
        "available_models": available_models,
        "cuda_available": cuda_avail,
        "gpu_name": gpu_name,
        "checks": checks,
    }

    if cuda_avail:
        checks.append({"name": "cuda_device", "status": "PASS", "detail": f"CUDA available: {gpu_name}"})
    else:
        checks.append({"name": "cuda_device", "status": "WARN", "detail": "CUDA not available; YOLO will run slowly on CPU"})

    if not model_path.is_file():
        checks.append({
            "name": "yolo_model_file",
            "status": "FAIL",
            "detail": f"Primary VISION_MODEL_PATH missing: {model_path} (found in YOLO_models/: {available_models})",
        })
        return info

    size_mb = model_path.stat().st_size / (1024 * 1024)
    info["model_size_mb"] = round(size_mb, 1)
    checks.append({"name": "yolo_model_file", "status": "PASS", "detail": f"{model_path.name} ({size_mb:.1f} MB)"})

    t_load0 = time.perf_counter()
    try:
        detector = YoloDetector(str(model_path), mode=dash_config.VISION_MODE, imgsz=imgsz)
    except Exception as exc:
        checks.append({"name": "yolo_load", "status": "FAIL", "detail": f"Failed to load YOLO model: {exc}"})
        return info
    load_s = time.perf_counter() - t_load0

    names = dict(detector.model.names)
    info["load_s"] = round(load_s, 3)
    info["classes"] = names
    info["nemesis_class"] = detector.nemesis_class

    has_nemesis = detector.nemesis_class is not None
    has_robot = any(v == "robot" for v in names.values())
    if has_nemesis and has_robot:
        checks.append({"name": "yolo_classes", "status": "PASS", "detail": f"Loaded in {load_s:.2f}s; classes={names}"})
    else:
        checks.append({
            "name": "yolo_classes",
            "status": "WARN",
            "detail": f"Loaded in {load_s:.2f}s; classes={names} (expected two-class 'robot' + 'nemesis')",
        })

    if run_bench:
        dummy = np.zeros((EXPECTED_CAMERA_SIZE[1], EXPECTED_CAMERA_SIZE[0], 3), dtype=np.uint8)
        # Warmup passes (cuDNN autotune + GPU clock ramp)
        for _ in range(3):
            detector.detect(dummy)
        if cuda_avail:
            torch.cuda.synchronize()
        lat_ms = []
        for _ in range(max(1, bench_frames)):
            t0 = time.perf_counter()
            detector.detect(dummy)
            if cuda_avail:
                torch.cuda.synchronize()
            lat_ms.append((time.perf_counter() - t0) * 1000.0)
        mean_ms = float(np.mean(lat_ms))
        p95_ms = float(np.percentile(lat_ms, 95))
        max_fps = 1000.0 / max(mean_ms, 1e-3)
        info["synthetic_bench"] = {
            "frames": len(lat_ms),
            "mean_ms": round(mean_ms, 2),
            "p95_ms": round(p95_ms, 2),
            "max_fps": round(max_fps, 1),
        }
        if max_fps >= 30.0:
            status = "PASS"
        elif max_fps >= 15.0:
            status = "WARN"
        else:
            status = "FAIL"
        checks.append({
            "name": "yolo_offline_bench",
            "status": status,
            "detail": f"imgsz={imgsz} mean={mean_ms:.1f}ms p95={p95_ms:.1f}ms (~{max_fps:.0f} FPS on {'CUDA' if cuda_avail else 'CPU'})",
        })

    # Informational check on FIGHT_MODEL_PATH
    fight_model = Path(dash_config.resolve(dash_config.FIGHT_MODEL_PATH))
    info["fight_model_exists"] = fight_model.is_file()
    return info


def run_live_camera_check(
    video_source: str,
    seconds: float,
    intrinsics_path: Path,
    model_path: Path,
    imgsz: int,
    yolo_frames: int,
    run_yolo: bool,
) -> dict[str, Any]:
    """Check arv-tool-0.8, open GStreamer pipeline, measure FPS, exposure, undistort & live YOLO."""
    checks: list[dict[str, str]] = []
    info: dict[str, Any] = {"video_source": video_source, "checks": checks}

    # 1. OpenCV GStreamer support
    if not re.search(r"GStreamer:\s+YES", cv2.getBuildInformation()):
        checks.append({"name": "opencv_gstreamer", "status": "FAIL", "detail": "OpenCV built without GStreamer support (run scripts/setup_env.sh)"})
        return info
    checks.append({"name": "opencv_gstreamer", "status": "PASS", "detail": "OpenCV GStreamer backend enabled"})

    # 2. arv-tool-0.8 discovery
    try:
        found = subprocess.run(["arv-tool-0.8"], capture_output=True, text=True, timeout=15)
        listing = (found.stdout + found.stderr).strip()
    except FileNotFoundError:
        checks.append({"name": "aravis_discovery", "status": "FAIL", "detail": "arv-tool-0.8 not found (sudo apt install aravis-tools)"})
        return info
    except subprocess.TimeoutExpired:
        checks.append({"name": "aravis_discovery", "status": "FAIL", "detail": "arv-tool-0.8 timed out after 15s"})
        return info

    info["aravis_devices"] = [line.strip() for line in listing.splitlines() if line.strip()]
    if not listing or "No device found" in listing:
        checks.append({
            "name": "aravis_discovery",
            "status": "FAIL",
            "detail": "No GigE camera found via arv-tool-0.8. Check PoE power, Ethernet cables, and wait ~60s after boot.",
        })
        return info
    checks.append({"name": "aravis_discovery", "status": "PASS", "detail": f"Found: {'; '.join(info['aravis_devices'])}"})

    # 3. Open GStreamer pipeline & measure capture FPS + image stats
    cap = cv2.VideoCapture(video_source, cv2.CAP_GSTREAMER)
    if not cap.isOpened():
        checks.append({"name": "gstreamer_open", "status": "FAIL", "detail": f"Could not open GStreamer pipeline: {video_source}"})
        return info

    timestamps: list[float] = []
    sampled_frames: list[np.ndarray] = []
    last_frame: Optional[np.ndarray] = None
    shape = None
    t0 = time.perf_counter()
    try:
        while time.perf_counter() - t0 < seconds:
            ok, frame = cap.read()
            if not ok or frame is None:
                continue
            now = time.perf_counter()
            timestamps.append(now)
            shape = frame.shape
            last_frame = frame
            if len(sampled_frames) < 10 and (len(timestamps) == 1 or len(timestamps) % 15 == 0):
                sampled_frames.append(frame.copy())
    finally:
        cap.release()

    elapsed = max(time.perf_counter() - t0, 1e-6)
    if not timestamps or shape is None or last_frame is None:
        checks.append({"name": "live_capture", "status": "FAIL", "detail": "Stream opened but 0 frames arrived"})
        return info

    h, w = int(shape[0]), int(shape[1])
    fps = (len(timestamps) - 1) / (timestamps[-1] - timestamps[0]) if len(timestamps) >= 2 else len(timestamps) / elapsed
    dt_ms = np.diff(timestamps) * 1000.0 if len(timestamps) >= 2 else np.array([0.0])
    info["capture"] = {
        "frames": len(timestamps),
        "elapsed_s": round(elapsed, 2),
        "fps": round(float(fps), 1),
        "resolution": [w, h],
        "frame_dt_p50_ms": round(float(np.percentile(dt_ms, 50)), 2),
        "frame_dt_p95_ms": round(float(np.percentile(dt_ms, 95)), 2),
        "frame_dt_max_ms": round(float(np.max(dt_ms)), 2),
    }

    if fps >= 30.0:
        checks.append({
            "name": "live_capture",
            "status": "PASS",
            "detail": f"{len(timestamps)} frames in {elapsed:.1f}s = {fps:.1f} FPS at {w}x{h} (dt p95={np.percentile(dt_ms, 95):.1f}ms)",
        })
    elif fps >= 15.0:
        checks.append({
            "name": "live_capture",
            "status": "WARN",
            "detail": f"Low FPS: {fps:.1f} FPS at {w}x{h} (check ExposureTime / DeviceLinkThroughputLimit)",
        })
    else:
        checks.append({
            "name": "live_capture",
            "status": "FAIL",
            "detail": f"Very low FPS: {fps:.1f} FPS at {w}x{h}",
        })

    # 4. Exposure / brightness / clipping / sharpness stats
    grays = [cv2.cvtColor(f, cv2.COLOR_BGR2GRAY) for f in sampled_frames]
    means = [float(np.mean(g)) for g in grays]
    stds = [float(np.std(g)) for g in grays]
    dark_pcts = [float(np.mean(g <= 5) * 100.0) for g in grays]
    clip_pcts = [float(np.mean(g >= 250) * 100.0) for g in grays]
    p5, p50, p95 = [float(v) for v in np.percentile(grays[-1], [5, 50, 95])]
    sharpness = float(cv2.Laplacian(grays[-1], cv2.CV_64F).var())

    mean_luma = float(np.mean(means))
    mean_std = float(np.mean(stds))
    mean_dark = float(np.mean(dark_pcts))
    mean_clip = float(np.mean(clip_pcts))
    info["exposure"] = {
        "mean_luma": round(mean_luma, 1),
        "contrast_std": round(mean_std, 1),
        "p5_p50_p95": [round(p5, 1), round(p50, 1), round(p95, 1)],
        "underexposed_pct": round(mean_dark, 2),
        "clipped_pct": round(mean_clip, 2),
        "laplacian_sharpness": round(sharpness, 1),
    }

    if mean_luma < 35.0:
        exp_status = "WARN"
        exp_note = "Image is dark — increase ExposureTime or Gamma in scripts/camera.sh"
    elif mean_luma > 220.0 or mean_clip > 5.0:
        exp_status = "WARN"
        exp_note = f"Image is overexposed/clipped ({mean_clip:.1f}% >= 250) — lower ExposureTime"
    elif mean_std < 12.0:
        exp_status = "WARN"
        exp_note = "Very low contrast (lens cap on or flat wall?)"
    else:
        exp_status = "PASS"
        exp_note = "exposure healthy"
    checks.append({
        "name": "live_exposure",
        "status": exp_status,
        "detail": f"luma={mean_luma:.1f} std={mean_std:.1f} [p5={p5:.0f}, p50={p50:.0f}, p95={p95:.0f}] "
        f"dark={mean_dark:.1f}% clip={mean_clip:.1f}% sharp={sharpness:.0f} ({exp_note})",
    })

    # 5. Live undistortion test
    if intrinsics_path.is_file():
        try:
            d = np.load(str(intrinsics_path))
            K = d["camera_matrix"].astype(np.float64)
            D = d["dist_coeffs"].astype(np.float64)
            cal_w = int(d["image_width"]) if "image_width" in d else w
            cal_h = int(d["image_height"]) if "image_height" in d else h
            if (cal_w, cal_h) != (w, h):
                checks.append({
                    "name": "live_undistort",
                    "status": "WARN",
                    "detail": f"Resolution mismatch: live camera is {w}x{h}, camera_calibration.npz was calibrated at {cal_w}x{cal_h}!",
                })
            else:
                map1, map2 = cv2.initUndistortRectifyMap(K, D, None, K, (w, h), cv2.CV_16SC2)
                t_u0 = time.perf_counter()
                undist = cv2.remap(last_frame, map1, map2, cv2.INTER_LINEAR)
                undist_ms = (time.perf_counter() - t_u0) * 1000.0
                info["live_undistort_ms"] = round(undist_ms, 2)
                checks.append({
                    "name": "live_undistort",
                    "status": "PASS",
                    "detail": f"Undistort remap succeeded at {w}x{h} in {undist_ms:.2f} ms (valid pixels={int(np.any(undist > 0, axis=2).mean()*100)}%)",
                })
        except Exception as exc:
            checks.append({"name": "live_undistort", "status": "FAIL", "detail": f"Undistort failed: {exc}"})

    # 6. Live YOLO inference latency on captured frames
    if run_yolo and model_path.is_file():
        try:
            import torch
            from vision.yolo import YoloDetector

            det = YoloDetector(str(model_path), mode=dash_config.VISION_MODE, imgsz=imgsz)
            det.detect(sampled_frames[0])  # warmup
            if torch.cuda.is_available():
                torch.cuda.synchronize()
            lat_ms = []
            det_counts = []
            last_dets = []
            for i in range(max(1, yolo_frames)):
                frame = sampled_frames[i % len(sampled_frames)]
                t_y0 = time.perf_counter()
                dets = det.detect(frame)
                if torch.cuda.is_available():
                    torch.cuda.synchronize()
                lat_ms.append((time.perf_counter() - t_y0) * 1000.0)
                det_counts.append(len(dets))
                last_dets = dets

            mean_ms = float(np.mean(lat_ms))
            p95_ms = float(np.percentile(lat_ms, 95))
            yolo_fps = 1000.0 / max(mean_ms, 1e-3)
            names = det.model.names
            det_summary = [
                {
                    "class": names.get(d.class_id, str(d.class_id)),
                    "conf": round(d.confidence, 3),
                    "center_px": [round(d.center[0], 1), round(d.center[1], 1)],
                }
                for d in last_dets
            ]
            info["live_yolo"] = {
                "frames": len(lat_ms),
                "mean_ms": round(mean_ms, 2),
                "p95_ms": round(p95_ms, 2),
                "achievable_fps": round(yolo_fps, 1),
                "mean_detections": round(float(np.mean(det_counts)), 2),
                "sample_detections": det_summary,
            }
            checks.append({
                "name": "live_yolo",
                "status": "PASS" if yolo_fps >= 30.0 else "WARN",
                "detail": f"mean={mean_ms:.1f}ms p95={p95_ms:.1f}ms (~{yolo_fps:.0f} FPS), "
                f"detections={det_summary if det_summary else 'none'}",
            })
        except Exception as exc:
            checks.append({"name": "live_yolo", "status": "FAIL", "detail": f"Live YOLO failed: {exc}"})

    return info


def print_report(report: dict[str, Any]) -> None:
    print("=" * 72)
    print(f"CAMERA, INTRINSICS, HOMOGRAPHY & YOLO CHECK  (mode={report['mode']})")
    print("=" * 72)

    sections = [
        ("Camera Settings (camera_settings.json)", report.get("camera_settings")),
        ("Camera Intrinsics", report.get("intrinsics")),
        ("Homography & Coordinate Handedness", report.get("homography")),
        ("YOLO Models & CUDA", report.get("yolo_offline")),
        ("Live Camera & Vision", report.get("live")),
    ]
    for title, sec in sections:
        if not sec:
            continue
        print(f"\n[{title}]")
        for c in sec.get("checks", []):
            print(f"  [{c['status']:4s}] {c['name']:28s} {c['detail']}")

    # Highlight y_down recommendation if any homography was evaluated
    hom = report.get("homography") or {}
    for key in ("arena_homography", "floor_homography", "reference_homography"):
        h_info = hom.get(key)
        if h_info and h_info.get("detected_y_down") is not None:
            print(
                f"\n  Handedness ({h_info['label']}): "
                f"y_down: {str(h_info['detected_y_down']).lower()}  "
                f"(assumes un-mirrored camera view; verify in saw_policy.yaml)"
            )

    print("\n" + "-" * 72)
    print(f"OVERALL: {report['overall_status']}")


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(
        description="Validate camera intrinsics, homography/handedness, YOLO, and live GigE stream.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    mode = ap.add_mutually_exclusive_group()
    mode.add_argument("--offline", action="store_true", help="Offline validation only (no camera required)")
    mode.add_argument("--live", action="store_true", help="Run live GigE camera + YOLO check (default)")
    ap.add_argument(
        "--live-only",
        action="store_true",
        help="With --live, skip offline intrinsics/homography/model checks",
    )
    ap.add_argument(
        "--require-floor-homography",
        action="store_true",
        help="FAIL if HOMOG_DEST / DEFAULT_CLICKED_POINTS in config.py are empty (pre-fight mode)",
    )
    ap.add_argument("--intrinsics", default=str(DEFAULT_INTRINSICS_PATH), help="Path to camera_calibration.npz")
    ap.add_argument("--homography-json", default=None, help="Optional extra homography JSON to validate")
    ap.add_argument(
        "--model",
        default=dash_config.resolve(dash_config.VISION_MODEL_PATH),
        help="Path to YOLO .pt model",
    )
    ap.add_argument("--imgsz", type=int, default=dash_config.VISION_MODEL_IMGSZ, help="YOLO image size")
    ap.add_argument("--source", default=dash_config.VIDEO_SOURCE, help="GStreamer pipeline for live mode")
    ap.add_argument("--seconds", type=float, default=4.0, help="Live capture duration in seconds (default: 4.0)")
    ap.add_argument("--yolo-frames", type=int, default=10, help="Frames to benchmark YOLO on in live mode (default: 10)")
    ap.add_argument("--no-yolo-bench", action="store_true", help="Skip YOLO inference benchmark")
    ap.add_argument("--json", action="store_true", help="Print JSON report to stdout")
    ap.add_argument("--output", default=None, help="Save JSON report to path")
    ap.add_argument("--strict", action="store_true", help="Exit non-zero on WARN as well as FAIL")
    return ap.parse_args()


def main() -> int:
    args = parse_args()
    is_offline = args.offline
    mode_name = "offline" if is_offline else ("live-only" if args.live_only else "live+offline")

    intrinsics_path = Path(args.intrinsics)
    model_path = Path(args.model)
    custom_homog = Path(args.homography_json) if args.homography_json else None

    report: dict[str, Any] = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "mode": mode_name,
        "camera_settings": None,
        "intrinsics": None,
        "homography": None,
        "yolo_offline": None,
        "live": None,
    }

    if is_offline or not args.live_only:
        report["camera_settings"] = validate_camera_settings(DEFAULT_CAMERA_SETTINGS_PATH)
        report["intrinsics"] = validate_intrinsics(intrinsics_path)
        report["homography"] = validate_homography_configs(
            require_floor=args.require_floor_homography,
            custom_json=custom_homog,
            camera_settings_info=report["camera_settings"],
        )
        report["yolo_offline"] = validate_yolo_offline(
            model_path=model_path,
            imgsz=args.imgsz,
            run_bench=not args.no_yolo_bench,
            bench_frames=5,
        )

    if not is_offline:
        report["live"] = run_live_camera_check(
            video_source=args.source,
            seconds=args.seconds,
            intrinsics_path=intrinsics_path,
            model_path=model_path,
            imgsz=args.imgsz,
            yolo_frames=args.yolo_frames,
            run_yolo=not args.no_yolo_bench,
        )

    all_checks: list[dict[str, str]] = []
    for key in ("camera_settings", "intrinsics", "homography", "yolo_offline", "live"):
        sec = report.get(key)
        if sec and "checks" in sec:
            all_checks.extend(sec["checks"])

    statuses = [c["status"] for c in all_checks]
    if "FAIL" in statuses:
        overall = "FAIL"
    elif "WARN" in statuses:
        overall = "WARN"
    else:
        overall = "PASS"
    report["overall_status"] = overall

    if args.output:
        out_path = Path(args.output)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(report, indent=2) + "\n")
        if not is_offline:
            queue_files("diagnostics", out_path, [out_path])

    if args.json:
        print(json.dumps(report, indent=2))
    else:
        print_report(report)

    if overall == "FAIL":
        return 1
    if args.strict and overall == "WARN":
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
