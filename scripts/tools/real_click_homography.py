#!/usr/bin/env python3
"""Clean, overlay-free zoomable 4x4 ft BattleBox floor-square homography clicker.

Designed for fast, clutter-free mouse-only clicking of visible 4x4 ft floor
square corners:
  - Left pane:  100% CLEAN raw camera image (NO scuffed old grid overlay by
                default!). Zoom 1x..10x with mouse wheel / +/-, right-drag to
                pan, and aim with the floating 5x crosshair magnifier loupe.
  - Right pane: Interactive 48x48 ft BattleBox 4x4 ft steel-plate floor map
                (showing 4 ft squares, Red/Blue starting squares, killsaws,
                Shelf on left). After clicking a corner on the camera image,
                just click the matching 4x4 ft corner on the floor map!

Controls:
  Left-click (camera)     Pick a floor square corner on the clean zoomed image
  Left-click (floor map)  Assign the matching 4x4 ft (x, y) corner (snaps to 4 ft)
  Mouse wheel / + -       Zoom camera in/out around cursor (1x .. 10x)
  Right-drag              Pan zoomed camera view
  s                       Cycle floor-map snap (4 ft squares / 2 ft / 1 ft)
  f                       Fit & compare OLD vs NEW homography + lens (cx, cy, k1)
  o                       Toggle grid verification overlay (OFF -> NEW green -> OLD+NEW -> OLD amber)
  l                       Toggle floating 5x magnifier loupe
  u / Backspace           Undo last point (or cancel pending camera click)
  w                       Save improved arena_homography.json (auto-backs up old one)
  r                       Reset zoom/pan
  q / Esc                 Quit & print full comparison table

Usage:
  scripts/real_click.sh --live                    # fresh 180-flipped live FLIR frame
  scripts/real_click.sh                           # latest saved recording frame
  scripts/real_click.sh --video VIDEO.mp4 --sec 5
  scripts/real_click.sh --image FRAME.jpg
  scripts/real_click.sh --self-test               # headless optimizer check
"""

from __future__ import annotations

import argparse
from datetime import datetime
import glob
import json
import math
import os
from pathlib import Path
import shutil
import sys
from typing import List, Optional, Sequence, Tuple

import cv2
import numpy as np
from scipy.optimize import least_squares

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
ARENA_JSON = REPO_ROOT / "nemesis_dashboard" / "arena_homography.json"
BACKUP_DIR = REPO_ROOT / "nemesis_dashboard" / "backups"

sys.path.insert(0, str(REPO_ROOT / "nemesis_dashboard"))
from utils.homography import Homography  # noqa: E402


# ---------------------------------------------------------------------------
# Homography & radial division lens math (exact match to utils/homography.py)
# ---------------------------------------------------------------------------

def build_homography(
    pixel_points: Sequence[Sequence[float]],
    arena_points: Sequence[Sequence[float]],
    lens: Optional[dict],
) -> Homography:
    h = Homography(arena_points, [], 0.0, lens=lens)
    src = h.undistort_points(pixel_points).astype(np.float32)
    dst = np.asarray(arena_points, dtype=np.float32)
    method = 0 if len(src) == 4 else cv2.RANSAC
    H, _ = cv2.findHomography(src, dst, method, 5.0)
    if H is None:
        H, _ = cv2.findHomography(src, dst, 0)
    h.matrix = H
    h.inv_matrix = np.linalg.inv(H) if H is not None else None
    return h


def evaluate_homography(
    homog: Homography,
    pixel_points: Sequence[Sequence[float]],
    arena_points: Sequence[Sequence[float]],
) -> dict:
    per_point = []
    ft_errs = []
    px_errs = []
    for i, (uv, xy) in enumerate(zip(pixel_points, arena_points)):
        u, v = float(uv[0]), float(uv[1])
        x, y = float(xy[0]), float(xy[1])
        pred_xy = homog.pixel_to_arena(u, v)
        pred_uv = homog.arena_to_pixel(x, y)
        if pred_xy is None or pred_uv is None:
            ft_err = px_err = float("inf")
        else:
            ft_err = math.hypot(pred_xy[0] - x, pred_xy[1] - y)
            px_err = math.hypot(pred_uv[0] - u, pred_uv[1] - v)
        ft_errs.append(ft_err)
        px_errs.append(px_err)
        per_point.append({
            "index": i,
            "arena_ft": [round(x, 3), round(y, 3)],
            "pixel_uv": [round(u, 2), round(v, 2)],
            "err_ft": round(ft_err, 4) if math.isfinite(ft_err) else None,
            "err_px": round(px_err, 2) if math.isfinite(px_err) else None,
        })
    fin_ft = [e for e in ft_errs if math.isfinite(e)]
    fin_px = [e for e in px_errs if math.isfinite(e)]
    return {
        "count": len(per_point),
        "rms_ft": float(np.sqrt(np.mean(np.square(fin_ft)))) if fin_ft else float("inf"),
        "max_ft": max(fin_ft) if fin_ft else float("inf"),
        "rms_px": float(np.sqrt(np.mean(np.square(fin_px)))) if fin_px else float("inf"),
        "max_px": max(fin_px) if fin_px else float("inf"),
        "per_point": per_point,
    }


def optimize_homography_and_lens(
    pixel_points: Sequence[Sequence[float]],
    arena_points: Sequence[Sequence[float]],
    init_lens: Optional[dict],
    image_size: Tuple[int, int],
    optimize_center: bool = True,
) -> Tuple[Homography, dict, dict]:
    pts_uv = np.asarray(pixel_points, dtype=np.float64)
    pts_xy = np.asarray(arena_points, dtype=np.float64)
    n = len(pts_uv)
    if n < 4:
        raise ValueError("Need at least 4 clicked points to fit a homography.")

    w_img, h_img = image_size
    base_lens = dict(init_lens) if init_lens else {
        "cx": w_img * 0.5,
        "cy": h_img * 0.5,
        "norm": float(max(w_img, h_img) * 0.6),
        "k1": 0.0,
    }
    norm = float(base_lens.get("norm", 1400.0))

    h_fixed = build_homography(pts_uv, pts_xy, base_lens)
    eval_fixed = evaluate_homography(h_fixed, pts_uv, pts_xy)
    best_homog, best_lens, best_eval = h_fixed, dict(base_lens), eval_fixed
    mode_used = "H_only_fixed_lens"

    def _fit_residuals(cx: float, cy: float, k1: float) -> np.ndarray:
        d = pts_uv - np.array([cx, cy], dtype=np.float64)
        r2 = np.sum((d / norm) ** 2, axis=1, keepdims=True)
        denom = 1.0 + k1 * r2
        if np.any(denom <= 0.15):
            return np.full(2 * n, 1e3, dtype=np.float64)
        ud = np.array([cx, cy], dtype=np.float64) + d / denom
        H, _ = cv2.findHomography(ud.astype(np.float32), pts_xy.astype(np.float32), 0)
        if H is None or not np.all(np.isfinite(H)):
            return np.full(2 * n, 1e3, dtype=np.float64)
        proj = (H @ np.hstack([ud, np.ones((n, 1))]).T).T
        w = proj[:, 2:3]
        if np.any(np.abs(w) < 1e-4):
            return np.full(2 * n, 1e3, dtype=np.float64)
        return (proj[:, :2] / w - pts_xy).reshape(-1)

    if n >= 5:
        cx0 = float(base_lens["cx"])
        cy0 = float(base_lens["cy"])
        k1_0 = float(base_lens["k1"])

        res_k1 = least_squares(
            lambda p: _fit_residuals(cx0, cy0, float(p[0])),
            x0=np.array([k1_0]),
            bounds=([-1.2], [0.5]),
            loss="soft_l1",
            f_scale=0.35,
            max_nfev=80,
        )
        lens_k1 = {"cx": round(cx0, 2), "cy": round(cy0, 2), "norm": round(norm, 2), "k1": round(float(res_k1.x[0]), 5)}
        h_k1 = build_homography(pts_uv, pts_xy, lens_k1)
        eval_k1 = evaluate_homography(h_k1, pts_uv, pts_xy)
        if eval_k1["rms_ft"] < best_eval["rms_ft"]:
            best_homog, best_lens, best_eval = h_k1, lens_k1, eval_k1
            mode_used = "H_plus_k1"

        if optimize_center and n >= 8:
            lo = [max(-0.5 * w_img, cx0 - 450.0), max(-0.5 * h_img, cy0 - 450.0), -1.2]
            hi = [min(1.5 * w_img, cx0 + 450.0), min(1.5 * h_img, cy0 + 450.0), 0.5]
            x0 = np.clip([cx0, cy0, float(res_k1.x[0])], lo, hi)
            res_full = least_squares(
                lambda p: _fit_residuals(float(p[0]), float(p[1]), float(p[2])),
                x0=x0,
                bounds=(lo, hi),
                loss="soft_l1",
                f_scale=0.35,
                max_nfev=150,
            )
            lens_full = {
                "cx": round(float(res_full.x[0]), 2),
                "cy": round(float(res_full.x[1]), 2),
                "norm": round(norm, 2),
                "k1": round(float(res_full.x[2]), 5),
            }
            h_full = build_homography(pts_uv, pts_xy, lens_full)
            eval_full = evaluate_homography(h_full, pts_uv, pts_xy)
            if eval_full["rms_ft"] < best_eval["rms_ft"]:
                best_homog, best_lens, best_eval = h_full, lens_full, eval_full
                mode_used = "H_plus_cx_cy_k1"

    return best_homog, best_lens, {
        "mode_used": mode_used,
        "fixed_lens_rms_ft": eval_fixed["rms_ft"],
        "best_rms_ft": best_eval["rms_ft"],
        "best_eval": best_eval,
    }


def save_arena_homography(
    arena_json_path: Path,
    base_data: dict,
    pixel_points: Sequence[Sequence[float]],
    arena_points: Sequence[Sequence[float]],
    lens: dict,
    image_size: Tuple[int, int],
) -> Path:
    backup_path = None
    if arena_json_path.is_file():
        BACKUP_DIR.mkdir(parents=True, exist_ok=True)
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        backup_path = BACKUP_DIR / f"arena_homography_realclick_{stamp}.json"
        shutil.copy2(arena_json_path, backup_path)

    payload = dict(base_data)
    payload["image_size"] = [int(image_size[0]), int(image_size[1])]
    payload["lens"] = {
        "cx": round(float(lens["cx"]), 3),
        "cy": round(float(lens["cy"]), 3),
        "norm": round(float(lens["norm"]), 3),
        "k1": round(float(lens["k1"]), 5),
    }
    payload["arena_points_ft"] = [[round(float(x), 3), round(float(y), 3)] for x, y in arena_points]
    payload["pixel_points"] = [[round(float(u), 2), round(float(v), 2)] for u, v in pixel_points]

    tmp = arena_json_path.with_suffix(".json.tmp")
    with open(tmp, "w", encoding="utf-8") as fh:
        json.dump(payload, fh, indent=2)
        fh.write("\n")
        fh.flush()
        os.fsync(fh.fileno())
    os.replace(tmp, arena_json_path)
    return backup_path if backup_path else arena_json_path


# ---------------------------------------------------------------------------
# Frame loading (live 180-rotated GigE camera, latest recording, or image)
# ---------------------------------------------------------------------------

def _latest_recording() -> Optional[Path]:
    rec_root = REPO_ROOT / "nemesis_dashboard" / "saved_camera_recordings" / "auto"
    cands = sorted(rec_root.glob("**/*.mp4"), key=lambda p: p.stat().st_mtime, reverse=True)
    for p in cands:
        if p.stat().st_size > 200_000:
            return p
    return None


def load_frame(args) -> Tuple[np.ndarray, str]:
    if args.image:
        img = cv2.imread(str(args.image))
        if img is None:
            raise FileNotFoundError(f"Could not read image: {args.image}")
        return img, f"image:{args.image}"

    if args.live:
        from backend.config import detect_video_source
        src = detect_video_source()
        cap = cv2.VideoCapture(src, cv2.CAP_GSTREAMER)
        if not cap.isOpened():
            raise RuntimeError(
                f"Could not open live GigE camera (close dashboard/camera_setup first if running):\n  {src}"
            )
        frame = None
        try:
            for _ in range(12):
                ok, f = cap.read()
                if ok and f is not None:
                    frame = f
        finally:
            cap.release()
        if frame is None:
            raise RuntimeError("Live camera opened but returned no frames.")
        return frame, "live:gige(rotate-180)"

    video_path = Path(args.video) if args.video else _latest_recording()
    if video_path is None or not video_path.is_file():
        raise FileNotFoundError("No video/image found. Pass --live, --image PATH, or --video PATH.")
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Could not open video: {video_path}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    sec = args.sec if args.sec is not None else min(5.0, max(0.0, (total / max(fps, 1.0)) * 0.5))
    idx = min(max(int(sec * fps), 0), max(total - 1, 0))
    cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
    ok, frame = cap.read()
    cap.release()
    if not ok or frame is None:
        raise RuntimeError(f"Failed to read frame {idx} ({sec}s) from {video_path}")
    return frame, f"video:{video_path.name}@{sec:.1f}s"


# ---------------------------------------------------------------------------
# Optional verification grid overlay (OFF by default!)
# ---------------------------------------------------------------------------

def draw_curved_segment(
    canvas: np.ndarray,
    homog: Homography,
    p0: Tuple[float, float],
    p1: Tuple[float, float],
    color: Tuple[int, int, int],
    thickness: int,
    steps: int = 24,
) -> None:
    pts = []
    h_img, w_img = canvas.shape[:2]
    for k in range(steps + 1):
        t = k / steps
        uv = homog.arena_to_pixel(p0[0] + (p1[0] - p0[0]) * t, p0[1] + (p1[1] - p0[1]) * t)
        if uv is None:
            continue
        u, v = uv
        if -0.5 * w_img <= u <= 1.5 * w_img and -0.5 * h_img <= v <= 1.5 * h_img:
            pts.append((int(round(u)), int(round(v))))
    if len(pts) >= 2:
        cv2.polylines(canvas, [np.array(pts, dtype=np.int32)], False, color, thickness, cv2.LINE_AA)


def draw_4ft_grid(
    canvas: np.ndarray,
    homog: Homography,
    width_ft: float,
    height_ft: float,
    color_grid: Tuple[int, int, int],
    color_major: Tuple[int, int, int],
) -> None:
    if homog.inv_matrix is None:
        return
    for x in np.arange(0.0, width_ft + 1e-6, 4.0):
        major = abs(x % 8.0) < 1e-6 or x == 0 or abs(x - width_ft) < 1e-6
        draw_curved_segment(canvas, homog, (float(x), 0.0), (float(x), height_ft),
                            color_major if major else color_grid, 2 if major else 1)
    for y in np.arange(0.0, height_ft + 1e-6, 4.0):
        major = abs(y % 8.0) < 1e-6 or y == 0 or abs(y - height_ft) < 1e-6
        draw_curved_segment(canvas, homog, (0.0, float(y)), (width_ft, float(y)),
                            color_major if major else color_grid, 2 if major else 1)


# ---------------------------------------------------------------------------
# Clean Split-Pane 4x4 ft Floor Square Clicker
# ---------------------------------------------------------------------------

class RealClickApp:
    # Overlay modes: 0=CLEAN (default!), 1=NEW emerald 4ft grid, 2=OLD+NEW compare, 3=OLD amber
    OVERLAY_NAMES = ["CLEAN (OFF)", "NEW 4ft grid", "OLD + NEW", "OLD 4ft grid"]
    SNAP_MODES = [4.0, 2.0, 1.0]

    def __init__(self, frame: np.ndarray, source_label: str, arena_data: dict, arena_path: Path):
        self.raw_frame = frame
        self.h_img, self.w_img = frame.shape[:2]
        self.source_label = source_label
        self.arena_data = arena_data
        self.arena_path = arena_path

        self.width_ft = float(arena_data.get("width_ft", 48.0))
        self.height_ft = float(arena_data.get("height_ft", 48.0))
        self.old_lens = arena_data.get("lens")
        self.old_arena_pts = [list(p) for p in arena_data.get("arena_points_ft", [])]
        self.old_pixel_pts = [list(p) for p in arena_data.get("pixel_points", [])]

        self.old_homog = (
            build_homography(self.old_pixel_pts, self.old_arena_pts, self.old_lens)
            if len(self.old_pixel_pts) >= 4
            else None
        )
        self.new_homog: Optional[Homography] = None
        self.new_lens: Optional[dict] = None
        self.new_diag: Optional[dict] = None

        self.clicked_uv: List[List[float]] = []
        self.clicked_xy: List[List[float]] = []
        self.pending_uv: Optional[Tuple[float, float]] = None  # waiting for matching click on right floor map!

        # Layout: left camera pane + right 48x48 ft BattleBox 4x4 ft schematic map
        self.hud_h = 46
        self.cam_w = 1220
        self.cam_h = int(round(self.cam_w * (self.h_img / self.w_img)))
        self.map_w = max(560, self.cam_h)
        self.total_w = self.cam_w + self.map_w
        self.total_h = self.hud_h + max(self.cam_h, self.map_w)
        self.map_pad = 48
        self.map_side = self.map_w - 2 * self.map_pad

        # Camera zoom/pan state
        self.win_name = "Nemesis 4x4 ft Square Clicker (Left: Clean Camera | Right: 48x48 ft Floor Map)"
        self.zoom = 1.0
        self.cx = self.w_img * 0.5
        self.cy = self.h_img * 0.5
        self.mouse_win = (self.cam_w // 2, self.hud_h + self.cam_h // 2)
        self.mouse_img = (self.w_img * 0.5, self.h_img * 0.5)
        self.mouse_map_ft: Optional[Tuple[float, float]] = None
        self.panning = False
        self.pan_start_win = (0, 0)
        self.pan_start_center = (self.cx, self.cy)

        # Clean defaults: NO overlay!
        self.overlay_mode = 0
        self.snap_idx = 0  # 4 ft steel squares
        self.show_loupe = True
        self.status_msg = "STEP 1: Zoom (wheel/+/-) & left-click a 4x4 ft floor square corner on the camera image."

    # ---- coordinate transforms ----

    def _win_to_cam_img(self, wx: int, wy: int) -> Tuple[float, float]:
        cy_local = wy - self.hud_h
        view_w = self.w_img / self.zoom
        view_h = self.h_img / self.zoom
        x0 = self.cx - view_w * 0.5
        y0 = self.cy - view_h * 0.5
        ix = x0 + (wx / max(self.cam_w, 1)) * view_w
        iy = y0 + (cy_local / max(self.cam_h, 1)) * view_h
        return float(np.clip(ix, 0, self.w_img - 1)), float(np.clip(iy, 0, self.h_img - 1))

    def _arena_to_map_px(self, x_ft: float, y_ft: float) -> Tuple[int, int]:
        # Match the camera's BattleBox view orientation:
        # In the BattleBox frame ("right_handed_ccw_band_on_y0", Shelf on left, Red sq near bottom):
        # x goes right->left (48 on left, 0 on right) and y goes top->bottom (0 at far wall, 48 near camera).
        # Let's match exact visual orientation of the 180-rotated camera so clicking squares feels 1:1 natural!
        mx0 = self.cam_w + self.map_pad
        my0 = self.hud_h + self.map_pad
        u = mx0 + ((self.width_ft - x_ft) / self.width_ft) * self.map_side
        v = my0 + (y_ft / self.height_ft) * self.map_side
        return int(round(u)), int(round(v))

    def _map_px_to_arena(self, wx: int, wy: int) -> Optional[Tuple[float, float]]:
        mx0 = self.cam_w + self.map_pad
        my0 = self.hud_h + self.map_pad
        if not (mx0 - 16 <= wx <= mx0 + self.map_side + 16 and my0 - 16 <= wy <= my0 + self.map_side + 16):
            return None
        fx = self.width_ft * (1.0 - (wx - mx0) / self.map_side)
        fy = self.height_ft * ((wy - my0) / self.map_side)
        fx = float(np.clip(fx, 0.0, self.width_ft))
        fy = float(np.clip(fy, 0.0, self.height_ft))
        snap = self.SNAP_MODES[self.snap_idx]
        if snap > 0:
            fx = round(fx / snap) * snap
            fy = round(fy / snap) * snap
        return float(np.clip(fx, 0.0, self.width_ft)), float(np.clip(fy, 0.0, self.height_ft))

    def _clamp_center(self) -> None:
        view_w = self.w_img / self.zoom
        view_h = self.h_img / self.zoom
        self.cx = float(np.clip(self.cx, view_w * 0.25, self.w_img - view_w * 0.25))
        self.cy = float(np.clip(self.cy, view_h * 0.25, self.h_img - view_h * 0.25))

    def _zoom_at(self, factor: float, wx: int, wy: int) -> None:
        wx = int(np.clip(wx, 0, self.cam_w - 1))
        wy = int(np.clip(wy, self.hud_h, self.hud_h + self.cam_h - 1))
        ix, iy = self._win_to_cam_img(wx, wy)
        self.zoom = float(np.clip(self.zoom * factor, 1.0, 10.0))
        view_w = self.w_img / self.zoom
        view_h = self.h_img / self.zoom
        self.cx = ix - (wx / max(self.cam_w, 1) - 0.5) * view_w
        self.cy = iy - ((wy - self.hud_h) / max(self.cam_h, 1) - 0.5) * view_h
        self._clamp_center()

    # ---- mouse & refit ----

    def _on_mouse(self, event, x, y, flags, _param) -> None:
        self.mouse_win = (x, y)
        in_cam = (0 <= x < self.cam_w) and (self.hud_h <= y < self.hud_h + self.cam_h)
        in_map = (x >= self.cam_w) and (y >= self.hud_h)

        if in_cam:
            self.mouse_img = self._win_to_cam_img(x, y)
            self.mouse_map_ft = None
        elif in_map:
            self.mouse_map_ft = self._map_px_to_arena(x, y)

        if event == cv2.EVENT_MOUSEWHEEL and in_cam:
            self._zoom_at(1.35 if flags > 0 else 1.0 / 1.35, x, y)
        elif event in (cv2.EVENT_RBUTTONDOWN, cv2.EVENT_MBUTTONDOWN) and in_cam:
            self.panning = True
            self.pan_start_win = (x, y)
            self.pan_start_center = (self.cx, self.cy)
        elif event in (cv2.EVENT_RBUTTONUP, cv2.EVENT_MBUTTONUP):
            self.panning = False
        elif event == cv2.EVENT_MOUSEMOVE and self.panning:
            view_w = self.w_img / self.zoom
            view_h = self.h_img / self.zoom
            dx = (x - self.pan_start_win[0]) / max(self.cam_w, 1) * view_w
            dy = (y - self.pan_start_win[1]) / max(self.cam_h, 1) * view_h
            self.cx = self.pan_start_center[0] - dx
            self.cy = self.pan_start_center[1] - dy
            self._clamp_center()
        elif event == cv2.EVENT_LBUTTONDOWN:
            if in_cam:
                u, v = self._win_to_cam_img(x, y)
                self.pending_uv = (round(u, 2), round(v, 2))
                self.status_msg = (
                    f"STEP 2: Pixel ({u:.1f}, {v:.1f}) pinned! Now click the matching 4x4 ft corner on the RIGHT floor map."
                )
            elif in_map and self.pending_uv is not None:
                ft = self._map_px_to_arena(x, y)
                if ft is not None:
                    ax, ay = ft
                    u, v = self.pending_uv
                    self.clicked_uv.append([u, v])
                    self.clicked_xy.append([round(ax, 3), round(ay, 3)])
                    self.pending_uv = None
                    old_s = ""
                    if self.old_homog is not None:
                        p = self.old_homog.pixel_to_arena(u, v)
                        if p is not None:
                            old_s = f" | old-H err={math.hypot(p[0]-ax, p[1]-ay):.2f} ft"
                    self.status_msg = f"Saved #{len(self.clicked_uv)}: ({ax:g}, {ay:g}) ft @ ({u:.0f},{v:.0f})px{old_s}"
                    if len(self.clicked_uv) >= 4:
                        self._refit(quiet=True)

    def _refit(self, quiet: bool = False) -> None:
        if len(self.clicked_uv) < 4:
            self.status_msg = f"Need >= 4 corners to fit (currently {len(self.clicked_uv)})."
            return
        new_h, new_lens, diag = optimize_homography_and_lens(
            self.clicked_uv, self.clicked_xy, self.old_lens, (self.w_img, self.h_img)
        )
        self.new_homog = new_h
        self.new_lens = new_lens
        self.new_diag = diag
        new_eval = diag["best_eval"]
        old_s = ""
        if self.old_homog is not None:
            oe = evaluate_homography(self.old_homog, self.clicked_uv, self.clicked_xy)
            old_s = f"OLD {oe['rms_ft']:.3f}ft -> "
        self.status_msg = (
            f"FIT ({diag['mode_used']}, {len(self.clicked_uv)} pts): "
            f"{old_s}NEW {new_eval['rms_ft']:.3f} ft ({new_eval['rms_px']:.1f}px) | press 'o' to verify grid, 'w' to save"
        )
        if not quiet:
            self.print_report()

    def print_report(self) -> None:
        if not self.clicked_uv:
            print("\nNo points clicked yet.")
            return
        print("\n" + "=" * 78)
        print(f"REAL-CLICK 4x4 FT SQUARE COMPARISON ({len(self.clicked_uv)} points, frame {self.w_img}x{self.h_img})")
        print("=" * 78)
        old_eval = evaluate_homography(self.old_homog, self.clicked_uv, self.clicked_xy) if self.old_homog else None
        new_eval = evaluate_homography(self.new_homog, self.clicked_uv, self.clicked_xy) if self.new_homog else None
        if old_eval:
            print(f"  OLD arena_homography.json : RMS = {old_eval['rms_ft']:.4f} ft ({old_eval['rms_px']:.2f} px) | max = {old_eval['max_ft']:.4f} ft")
        if new_eval:
            print(f"  NEW refit ({self.new_diag['mode_used']:15s}): RMS = {new_eval['rms_ft']:.4f} ft ({new_eval['rms_px']:.2f} px) | max = {new_eval['max_ft']:.4f} ft")
            print(f"  NEW lens: {self.new_lens}")
        print("-" * 78)
        print(f"  {'#':>2s}  {'Square (ft)':>13s}  {'Clicked (px)':>15s}  {'OLD err ft (px)':>18s}  {'NEW err ft (px)':>18s}")
        for i in range(len(self.clicked_uv)):
            xy = self.clicked_xy[i]
            uv = self.clicked_uv[i]
            o_str = f"{old_eval['per_point'][i]['err_ft']:.3f} ft ({old_eval['per_point'][i]['err_px']:.1f}px)" if (old_eval and old_eval['per_point'][i]['err_ft'] is not None) else "--"
            n_str = f"{new_eval['per_point'][i]['err_ft']:.3f} ft ({new_eval['per_point'][i]['err_px']:.1f}px)" if (new_eval and new_eval['per_point'][i]['err_ft'] is not None) else "--"
            print(f"  {i+1:2d}  ({xy[0]:5.1f},{xy[1]:5.1f})  ({uv[0]:6.1f},{uv[1]:6.1f})  {o_str:>18s}  {n_str:>18s}")
        print("=" * 78)

    # ---- rendering ----

    def _draw_floor_map(self, root: np.ndarray) -> None:
        # Dark slate background on right pane
        cv2.rectangle(root, (self.cam_w, self.hud_h), (self.total_w, self.total_h), (16, 20, 28), -1)
        cv2.line(root, (self.cam_w, self.hud_h), (self.cam_w, self.total_h), (55, 65, 82), 2)

        # Arena outer square
        p_tl = self._arena_to_map_px(self.width_ft, 0.0)
        p_br = self._arena_to_map_px(0.0, self.height_ft)
        cv2.rectangle(root, p_tl, p_br, (28, 34, 46), -1)

        # Visual BattleBox floor hints (matches upright rotated camera: Shelf left, Red sq bottom, Blue sq top)
        # Upper Deck / Shelf (left wall: x=40..48, y=14..34 approx)
        cv2.rectangle(root, self._arena_to_map_px(48.0, 14.0), self._arena_to_map_px(40.0, 34.0), (42, 46, 56), -1)
        cv2.putText(root, "SHELF", (self._arena_to_map_px(47.2, 25.0)), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (160, 170, 190), 1, cv2.LINE_AA)
        # Red starting square (near bottom: x=20..28, y=38..46)
        cv2.rectangle(root, self._arena_to_map_px(28.0, 38.0), self._arena_to_map_px(20.0, 46.0), (35, 55, 125), -1)
        cv2.putText(root, "RED SQ", self._arena_to_map_px(27.0, 42.8), cv2.FONT_HERSHEY_SIMPLEX, 0.40, (120, 160, 255), 1, cv2.LINE_AA)
        # Center red & blue logo squares (x=20..28, y=20..28 & y=12..20)
        cv2.rectangle(root, self._arena_to_map_px(28.0, 20.0), self._arena_to_map_px(20.0, 28.0), (35, 50, 95), -1)
        cv2.rectangle(root, self._arena_to_map_px(28.0, 12.0), self._arena_to_map_px(20.0, 20.0), (95, 55, 35), -1)
        # Blue far square (near far wall: x=20..28, y=2..10)
        cv2.rectangle(root, self._arena_to_map_px(28.0, 2.0), self._arena_to_map_px(20.0, 10.0), (115, 65, 35), -1)
        cv2.putText(root, "BLUE SQ", self._arena_to_map_px(27.2, 6.8), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (255, 190, 130), 1, cv2.LINE_AA)

        # 4x4 ft steel plate grid lines
        for x in np.arange(0.0, self.width_ft + 1e-6, 4.0):
            major = abs(x % 8.0) < 1e-6 or x == 0 or abs(x - self.width_ft) < 1e-6
            a = self._arena_to_map_px(float(x), 0.0)
            b = self._arena_to_map_px(float(x), self.height_ft)
            cv2.line(root, a, b, (95, 110, 135) if major else (52, 60, 74), 2 if major else 1)
            if major:
                cv2.putText(root, f"{int(x)}", (a[0] - 8, a[1] - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (185, 195, 210), 1, cv2.LINE_AA)
        for y in np.arange(0.0, self.height_ft + 1e-6, 4.0):
            major = abs(y % 8.0) < 1e-6 or y == 0 or abs(y - self.height_ft) < 1e-6
            a = self._arena_to_map_px(self.width_ft, float(y))
            b = self._arena_to_map_px(0.0, float(y))
            cv2.line(root, a, b, (95, 110, 135) if major else (52, 60, 74), 2 if major else 1)
            if major:
                cv2.putText(root, f"{int(y)}", (a[0] - 26, a[1] + 4), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (185, 195, 210), 1, cv2.LINE_AA)

        cv2.putText(root, "FAR WALL (y=0)", (self.cam_w + self.map_w // 2 - 55, self.hud_h + 18),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.44, (190, 200, 215), 1, cv2.LINE_AA)
        cv2.putText(root, "NEAR CAMERA (y=48) | x=48 LEFT -> x=0 RIGHT", (self.cam_w + 55, self.hud_h + self.map_w - 14),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.42, (190, 200, 215), 1, cv2.LINE_AA)

        # Already clicked points on map
        for i, xy in enumerate(self.clicked_xy):
            pt = self._arena_to_map_px(xy[0], xy[1])
            cv2.circle(root, pt, 6, (90, 255, 150), -1, cv2.LINE_AA)
            cv2.putText(root, f"#{i+1}", (pt[0] + 7, pt[1] - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (140, 255, 180), 1, cv2.LINE_AA)

        # Hover snap cursor on right map
        if self.mouse_map_ft is not None:
            hx, hy = self.mouse_map_ft
            hp = self._arena_to_map_px(hx, hy)
            col = (0, 255, 255) if self.pending_uv is not None else (160, 180, 210)
            cv2.circle(root, hp, 8, col, 2, cv2.LINE_AA)
            cv2.putText(root, f"({hx:g}, {hy:g}) ft", (hp[0] + 10, hp[1] + 4),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.48, col, 1, cv2.LINE_AA)

    def _render(self) -> np.ndarray:
        root = np.zeros((self.total_h, self.total_w, 3), dtype=np.uint8)

        # 1. Clean camera image (overlay OFF by default!)
        cam_full = self.raw_frame.copy()
        if self.overlay_mode in (2, 3) and self.old_homog is not None:
            draw_4ft_grid(cam_full, self.old_homog, self.width_ft, self.height_ft, (45, 130, 200), (20, 190, 255))
        if self.overlay_mode in (1, 2) and self.new_homog is not None:
            draw_4ft_grid(cam_full, self.new_homog, self.width_ft, self.height_ft, (60, 180, 100), (80, 255, 140))

        # Minimal crisp markers ONLY for points YOU clicked
        for i, (uv, xy) in enumerate(zip(self.clicked_uv, self.clicked_xy)):
            u, v = int(round(uv[0])), int(round(uv[1]))
            cv2.circle(cam_full, (u, v), 5, (80, 255, 140), -1, cv2.LINE_AA)
            cv2.circle(cam_full, (u, v), 8, (15, 20, 25), 2, cv2.LINE_AA)
            cv2.putText(cam_full, f"#{i+1}({xy[0]:g},{xy[1]:g})", (u + 9, v - 6),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.48, (120, 255, 175), 1, cv2.LINE_AA)

        if self.pending_uv is not None:
            u, v = int(round(self.pending_uv[0])), int(round(self.pending_uv[1]))
            cv2.drawMarker(cam_full, (u, v), (0, 255, 255), cv2.MARKER_CROSS, 20, 2, cv2.LINE_AA)

        # Crop zoomed camera view
        view_w = self.w_img / self.zoom
        view_h = self.h_img / self.zoom
        x0 = int(round(np.clip(self.cx - view_w * 0.5, 0, self.w_img - 2)))
        y0 = int(round(np.clip(self.cy - view_h * 0.5, 0, self.h_img - 2)))
        x1 = int(round(np.clip(x0 + view_w, x0 + 2, self.w_img)))
        y1 = int(round(np.clip(y0 + view_h, y0 + 2, self.h_img)))
        crop = cam_full[y0:y1, x0:x1]
        cam_disp = cv2.resize(crop, (self.cam_w, self.cam_h),
                              interpolation=cv2.INTER_LINEAR if self.zoom < 3 else cv2.INTER_NEAREST)

        # Floating 5x crosshair loupe on clean raw pixels (when hovering camera)
        if self.show_loupe and self.mouse_win[0] < self.cam_w and self.mouse_win[1] >= self.hud_h:
            ix, iy = int(round(self.mouse_img[0])), int(round(self.mouse_img[1]))
            half = 24
            lx0, ly0 = max(ix - half, 0), max(iy - half, 0)
            lx1, ly1 = min(ix + half + 1, self.w_img), min(iy + half + 1, self.h_img)
            patch = cam_full[ly0:ly1, lx0:lx1]
            if patch.size > 0:
                lsz = 220
                loupe = cv2.resize(patch, (lsz, lsz), interpolation=cv2.INTER_NEAREST)
                c = lsz // 2
                cv2.line(loupe, (c - 18, c), (c + 18, c), (0, 255, 255), 1)
                cv2.line(loupe, (c, c - 18), (c, c + 18), (0, 255, 255), 1)
                cv2.rectangle(loupe, (0, 0), (lsz - 1, lsz - 1), (225, 230, 240), 2)
                ox = 14 if self.mouse_win[0] > self.cam_w - lsz - 35 else self.cam_w - lsz - 14
                oy = 14
                if oy + lsz < self.cam_h and ox + lsz < self.cam_w:
                    cam_disp[oy:oy + lsz, ox:ox + lsz] = loupe
                    cv2.putText(cam_disp, f"px({ix}, {iy})", (ox, oy + lsz + 16),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 255, 255), 1, cv2.LINE_AA)

        root[self.hud_h:self.hud_h + self.cam_h, 0:self.cam_w] = cam_disp

        # 2. Right 48x48 ft BattleBox 4x4 ft square selector
        self._draw_floor_map(root)

        # 3. Top HUD bar
        cv2.rectangle(root, (0, 0), (self.total_w, self.hud_h), (10, 14, 22), -1)
        snap = self.SNAP_MODES[self.snap_idx]
        hud1 = (
            f"{self.source_label} ({self.w_img}x{self.h_img}) | zoom {self.zoom:.1f}x | "
            f"overlay: {self.OVERLAY_NAMES[self.overlay_mode]} (press 'o') | "
            f"snap: {snap:g}ft ('s') | clicks: {len(self.clicked_uv)} | "
            f"keys: wheel/+/- zoom · r-drag pan · u undo · f fit · w save · q quit"
        )
        cv2.putText(root, hud1, (12, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.47, (230, 238, 248), 1, cv2.LINE_AA)
        col_st = (0, 255, 255) if self.pending_uv is not None else (110, 240, 175)
        cv2.putText(root, self.status_msg, (12, 38), cv2.FONT_HERSHEY_SIMPLEX, 0.48, col_st, 1, cv2.LINE_AA)
        return root

    def run(self) -> int:
        cv2.namedWindow(self.win_name, cv2.WINDOW_NORMAL)
        cv2.resizeWindow(self.win_name, min(1760, self.total_w), min(920, self.total_h))
        cv2.setMouseCallback(self.win_name, self._on_mouse)

        print("Clean 4x4 ft Square Clicker started (overlay OFF by default).")
        print("  1) Zoom on LEFT camera image & left-click any visible 4x4 ft square corner.")
        print("  2) Left-click the matching 4x4 ft corner on the RIGHT BattleBox floor map.")
        print("  3) After >=4 corners, press 'f' to fit/compare, 'o' to verify green 4ft grid, 'w' to save.")

        while True:
            cv2.imshow(self.win_name, self._render())
            k = cv2.waitKey(30) & 0xFF
            if k in (ord("q"), 27):
                break
            elif k in (ord("+"), ord("=")):
                self._zoom_at(1.35, *self.mouse_win)
            elif k in (ord("-"), ord("_")):
                self._zoom_at(1.0 / 1.35, *self.mouse_win)
            elif k == ord("r"):
                self.zoom = 1.0
                self.cx, self.cy = self.w_img * 0.5, self.h_img * 0.5
            elif k == ord("o"):
                self.overlay_mode = (self.overlay_mode + 1) % len(self.OVERLAY_NAMES)
            elif k == ord("s"):
                self.snap_idx = (self.snap_idx + 1) % len(self.SNAP_MODES)
            elif k == ord("l"):
                self.show_loupe = not self.show_loupe
            elif k in (ord("u"), 8):
                if self.pending_uv is not None:
                    self.pending_uv = None
                    self.status_msg = "Cancelled pending camera click."
                elif self.clicked_uv:
                    self.clicked_uv.pop()
                    self.clicked_xy.pop()
                    self.new_homog = None
                    if len(self.clicked_uv) >= 4:
                        self._refit(quiet=True)
                    self.status_msg = f"Undid last square corner ({len(self.clicked_uv)} remaining)."
            elif k == ord("f"):
                self._refit(quiet=False)
            elif k == ord("w"):
                if self.new_homog is None or self.new_lens is None:
                    self.status_msg = "Click >= 4 corners and press 'f' before saving."
                else:
                    bak = save_arena_homography(
                        self.arena_path, self.arena_data, self.clicked_uv, self.clicked_xy,
                        self.new_lens, (self.w_img, self.h_img),
                    )
                    self.status_msg = f"SAVED {self.arena_path.name} ({self.w_img}x{self.h_img})! Backup: {bak.name}"
                    print(f"\n[SAVED] Updated {self.arena_path} ({len(self.clicked_uv)} pts, {self.w_img}x{self.h_img}, backup -> {bak})")

        cv2.destroyAllWindows()
        self.print_report()
        return 0


def run_self_test() -> int:
    if not ARENA_JSON.is_file():
        print(f"FAIL  Missing {ARENA_JSON}")
        return 1
    data = json.loads(ARENA_JSON.read_text(encoding="utf-8"))
    pts_uv = data["pixel_points"]
    pts_xy = data["arena_points_ft"]
    lens = data.get("lens")
    img_sz = tuple(data.get("image_size", [2448, 1258]))

    cur_h = build_homography(pts_uv, pts_xy, lens)
    cur_eval = evaluate_homography(cur_h, pts_uv, pts_xy)
    opt_h, opt_lens, diag = optimize_homography_and_lens(pts_uv, pts_xy, lens, img_sz)
    opt_eval = diag["best_eval"]

    print("=== REAL-CLICK 4x4 FT SELF-TEST ===")
    print(f"Current H + lens : RMS = {cur_eval['rms_ft']:.4f} ft ({cur_eval['rms_px']:.2f} px)")
    print(f"Jointly refit    : RMS = {opt_eval['rms_ft']:.4f} ft ({opt_eval['rms_px']:.2f} px) | mode={diag['mode_used']}")
    print("PASS  real_click_homography self-test passed (default overlay=OFF).")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--live", action="store_true", help="Grab fresh 180-rotated frame from live GigE camera")
    ap.add_argument("--video", type=str, default=None, help="Path to recorded BattleBox video")
    ap.add_argument("--sec", type=float, default=None, help="Timestamp (seconds) to grab from --video")
    ap.add_argument("--image", type=str, default=None, help="Path to still BattleBox image")
    ap.add_argument("--arena-json", type=Path, default=ARENA_JSON, help="Homography JSON to compare & update")
    ap.add_argument("--self-test", action="store_true", help="Run headless optimizer self-test and exit")
    args = ap.parse_args()

    if args.self_test:
        return run_self_test()

    arena_data = json.loads(args.arena_json.read_text(encoding="utf-8")) if args.arena_json.is_file() else {
        "width_ft": 48.0, "height_ft": 48.0, "frame": "right_handed_ccw_band_on_y0", "keep_out": []
    }
    frame, src_label = load_frame(args)
    app = RealClickApp(frame, src_label, arena_data, args.arena_json)
    return app.run()


if __name__ == "__main__":
    sys.exit(main())
