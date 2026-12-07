"""Masked Lucas-Kanade optical-flow yaw tracker for inter-IMU heading interpolation.

Computes frame-to-frame rigid rotation `dyaw_rad` (CCW in BattleBox arena coordinates)
strictly inside Nemesis's YOLO segmentation mask at full camera/vision frame rate
(60-93 Hz) in < 1 ms per frame:

  1. Extracts a tight grayscale ROI around Nemesis's mask (avoids full-frame conversion).
  2. Tracks Shi-Tomasi corners strictly inside the eroded segmentation polygon via
     pyramidal Lucas-Kanade (`cv2.calcOpticalFlowPyrLK`) with forward-backward error gating.
  3. Maps matched pixel pairs into flat BattleBox arena feet via `homography.pixel_to_arena`
     so fisheye & perspective distortion are removed before estimating rotation.
  4. Fits a 2D rigid rotation via `cv2.estimateAffinePartial2D(..., RANSAC)` and gates on
     inlier count, inlier ratio, rigid scale, and max angular velocity.

Designed to be anchored by the 10-23 Hz BNO08x quaternion in `saw_policy.py`:
optical flow fills the 44-100 ms gaps between LoRa packets (and brief RF dropouts),
and every fresh IMU packet snaps heading back to exact BNO08x truth with zero drift.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Optional, Sequence, Tuple

import cv2
import numpy as np


@dataclass
class FlowYawEstimate:
    valid: bool
    dyaw_rad: float = 0.0
    omega_rps: float = 0.0
    dt_s: float = 0.0
    inliers: int = 0
    tracked: int = 0
    scale: float = 1.0


class MaskOpticalFlowYaw:
    """Fast (< 1 ms) masked optical-flow rigid-rotation estimator in arena coordinates."""

    def __init__(
        self,
        *,
        max_corners: int = 60,
        min_inliers: int = 6,
        min_inlier_ratio: float = 0.45,
        max_fb_err_px: float = 2.0,
        max_dt_s: float = 0.15,
        max_omega_rps: float = 16.0,
        pad_px: int = 44,
    ):
        self.max_corners = int(max_corners)
        self.min_inliers = int(min_inliers)
        self.min_inlier_ratio = float(min_inlier_ratio)
        self.max_fb_err_px = float(max_fb_err_px)
        self.max_dt_s = float(max_dt_s)
        self.max_omega_rps = float(max_omega_rps)
        self.pad_px = int(pad_px)

        self._prev_gray_roi: Optional[np.ndarray] = None
        self._prev_origin: Tuple[int, int] = (0, 0)
        self._prev_pts_full: Optional[np.ndarray] = None  # (N, 2) float32 in full image coords
        self._prev_t: Optional[float] = None

    def reset(self) -> None:
        self._prev_gray_roi = None
        self._prev_pts_full = None
        self._prev_t = None

    @staticmethod
    def _poly_to_array(seg_poly: Optional[Sequence]) -> Optional[np.ndarray]:
        if seg_poly is None:
            return None
        arr = np.asarray(seg_poly, dtype=np.float32)
        if arr.ndim != 2 or arr.shape[0] < 3 or arr.shape[1] != 2:
            return None
        if not np.all(np.isfinite(arr)):
            return None
        return arr

    def _extract_roi_and_features(
        self,
        frame_bgr: np.ndarray,
        poly: np.ndarray,
    ) -> Tuple[np.ndarray, Tuple[int, int], Optional[np.ndarray]]:
        H, W = frame_bgr.shape[:2]
        x0 = max(0, int(math.floor(float(poly[:, 0].min()))) - self.pad_px)
        y0 = max(0, int(math.floor(float(poly[:, 1].min()))) - self.pad_px)
        x1 = min(W, int(math.ceil(float(poly[:, 0].max()))) + self.pad_px)
        y1 = min(H, int(math.ceil(float(poly[:, 1].max()))) + self.pad_px)
        if x1 - x0 < 16 or y1 - y0 < 16:
            return np.empty((0, 0), np.uint8), (0, 0), None

        crop = frame_bgr[y0:y1, x0:x1]
        gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY) if crop.ndim == 3 else crop

        # Build eroded binary mask inside ROI to exclude background floor/glare border
        mask = np.zeros(gray.shape, dtype=np.uint8)
        local_poly = np.round(poly - np.array([x0, y0], dtype=np.float32)).astype(np.int32)
        cv2.fillPoly(mask, [local_poly], 255)
        eroded = cv2.erode(mask, np.ones((5, 5), np.uint8), iterations=1)
        use_mask = eroded if int(np.count_nonzero(eroded)) >= 120 else mask

        pts = cv2.goodFeaturesToTrack(
            gray,
            maxCorners=self.max_corners,
            qualityLevel=0.02,
            minDistance=4,
            mask=use_mask,
            blockSize=5,
        )
        if pts is None or len(pts) < self.min_inliers:
            return gray, (x0, y0), None

        pts_full = pts.reshape(-1, 2).astype(np.float32) + np.array([x0, y0], dtype=np.float32)
        return gray, (x0, y0), pts_full

    def update(
        self,
        frame_bgr: np.ndarray,
        seg_poly: Optional[Sequence],
        homography,
        t_s: float,
    ) -> FlowYawEstimate:
        """Process one fresh Nemesis detection frame. Returns FlowYawEstimate."""
        poly = self._poly_to_array(seg_poly)
        if poly is None or homography is None or getattr(homography, "matrix", None) is None:
            self.reset()
            return FlowYawEstimate(valid=False)

        H, W = frame_bgr.shape[:2]
        curr_gray, curr_orig, curr_pts = self._extract_roi_and_features(frame_bgr, poly)
        if curr_gray.size == 0:
            self.reset()
            return FlowYawEstimate(valid=False)

        est = FlowYawEstimate(valid=False)
        if (
            self._prev_gray_roi is not None
            and self._prev_pts_full is not None
            and self._prev_t is not None
        ):
            dt = float(t_s) - self._prev_t
            if 0.003 <= dt <= self.max_dt_s:
                est = self._estimate_between(
                    self._prev_gray_roi,
                    self._prev_origin,
                    self._prev_pts_full,
                    frame_bgr,
                    poly,
                    homography,
                    dt,
                    (H, W),
                )

        self._prev_gray_roi = curr_gray
        self._prev_origin = curr_orig
        self._prev_pts_full = curr_pts
        self._prev_t = float(t_s)
        return est

    def _estimate_between(
        self,
        prev_gray: np.ndarray,
        prev_orig: Tuple[int, int],
        prev_pts_full: np.ndarray,
        curr_frame_bgr: np.ndarray,
        curr_poly: np.ndarray,
        homography,
        dt: float,
        hw: Tuple[int, int],
    ) -> FlowYawEstimate:
        H, W = hw
        px0, py0 = prev_orig
        ph, pw = prev_gray.shape[:2]
        # Extract the exact same spatial ROI window from current frame (plus union with current bbox)
        cx0 = max(0, min(px0, int(math.floor(float(curr_poly[:, 0].min()))) - 16))
        cy0 = max(0, min(py0, int(math.floor(float(curr_poly[:, 1].min()))) - 16))
        cx1 = min(W, max(px0 + pw, int(math.ceil(float(curr_poly[:, 0].max()))) + 16))
        cy1 = min(H, max(py0 + ph, int(math.ceil(float(curr_poly[:, 1].max()))) + 16))
        if cx1 - cx0 < 16 or cy1 - cy0 < 16:
            return FlowYawEstimate(valid=False, dt_s=dt)

        # Build aligned previous & current gray patches on the shared union window
        # (fast: only copies the ~180x180 previous gray into union canvas)
        uh, uw = cy1 - cy0, cx1 - cx0
        if uh > 640 or uw > 640:
            return FlowYawEstimate(valid=False, dt_s=dt)

        curr_crop = curr_frame_bgr[cy0:cy1, cx0:cx1]
        curr_u = cv2.cvtColor(curr_crop, cv2.COLOR_BGR2GRAY) if curr_crop.ndim == 3 else curr_crop

        prev_u = np.zeros((uh, uw), dtype=np.uint8)
        ox, oy = px0 - cx0, py0 - cy0
        prev_u[oy:oy + ph, ox:ox + pw] = prev_gray

        p0_local = (prev_pts_full - np.array([cx0, cy0], dtype=np.float32)).reshape(-1, 1, 2)
        lk_params = dict(
            winSize=(15, 15),
            maxLevel=2,
            criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 20, 0.03),
        )
        p1_local, st_fwd, _ = cv2.calcOpticalFlowPyrLK(prev_u, curr_u, p0_local, None, **lk_params)
        if p1_local is None or st_fwd is None:
            return FlowYawEstimate(valid=False, dt_s=dt)

        # Forward-backward consistency check rejects spark / motion-blur outliers
        p0_back, st_bwd, _ = cv2.calcOpticalFlowPyrLK(curr_u, prev_u, p1_local, None, **lk_params)
        if p0_back is None or st_bwd is None:
            return FlowYawEstimate(valid=False, dt_s=dt)

        fb_err = np.linalg.norm(p0_local.reshape(-1, 2) - p0_back.reshape(-1, 2), axis=1)
        good = (st_fwd.reshape(-1) == 1) & (st_bwd.reshape(-1) == 1) & (fb_err <= self.max_fb_err_px)
        n_good = int(np.count_nonzero(good))
        if n_good < self.min_inliers:
            return FlowYawEstimate(valid=False, dt_s=dt, tracked=n_good)

        pts0_px = p0_local.reshape(-1, 2)[good] + np.array([cx0, cy0], dtype=np.float32)
        pts1_px = p1_local.reshape(-1, 2)[good] + np.array([cx0, cy0], dtype=np.float32)

        # Map into flat BattleBox arena coordinates (ft) so rotation is distortion-free
        a0_list = []
        a1_list = []
        for (x0f, y0f), (x1f, y1f) in zip(pts0_px, pts1_px):
            p_a0 = homography.pixel_to_arena(float(x0f), float(y0f))
            p_a1 = homography.pixel_to_arena(float(x1f), float(y1f))
            if p_a0 is not None and p_a1 is not None:
                a0_list.append(p_a0)
                a1_list.append(p_a1)
        if len(a0_list) < self.min_inliers:
            return FlowYawEstimate(valid=False, dt_s=dt, tracked=len(a0_list))

        a0 = np.asarray(a0_list, dtype=np.float32).reshape(-1, 1, 2)
        a1 = np.asarray(a1_list, dtype=np.float32).reshape(-1, 1, 2)
        M, inlier_mask = cv2.estimateAffinePartial2D(
            a0, a1, method=cv2.RANSAC, ransacReprojThreshold=0.18, maxIters=200, confidence=0.99
        )
        if M is None or inlier_mask is None:
            return FlowYawEstimate(valid=False, dt_s=dt, tracked=len(a0_list))

        inliers = int(np.count_nonzero(inlier_mask))
        ratio = inliers / max(1, len(a0_list))
        scale = float(math.hypot(float(M[0, 0]), float(M[1, 0])))
        dyaw = float(math.atan2(float(M[1, 0]), float(M[0, 0])))
        omega = dyaw / dt

        if (
            inliers < self.min_inliers
            or ratio < self.min_inlier_ratio
            or not (0.86 <= scale <= 1.14)
            or not math.isfinite(dyaw)
            or abs(dyaw) > 0.65
            or abs(omega) > self.max_omega_rps
        ):
            return FlowYawEstimate(valid=False, dt_s=dt, inliers=inliers, tracked=len(a0_list), scale=scale)

        return FlowYawEstimate(
            valid=True,
            dyaw_rad=dyaw,
            omega_rps=omega,
            dt_s=dt,
            inliers=inliers,
            tracked=len(a0_list),
            scale=scale,
        )
