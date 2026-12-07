"""Pixel ↔ arena coordinate homography.

Encapsulates the homography state (forward/inverse matrices and, for the 3D
pose variant, the camera intrinsics + pose) so main.py can keep its
calibration config variables but delegate the math here.

The destination point sets and center height are supplied by the caller
(main.py) at construction time.
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Optional, Tuple

import cv2
import numpy as np

# The calibration matrix lives in the vision/ package, regardless of CWD.
_DEFAULT_CALIBRATION_PATH = str(Path(__file__).resolve().parent.parent / "vision" / "camera_calibration.npz")
_MIN_HOMOG_W = 1e-4


class Homography:
    """Computes and stores the pixel ↔ arena homography.

    Args:
        homog_dest: arena-space destination points for the planar homography.
        homog_dest_3d: arena-space destination points for the 3D-pose variant.
        center_height: robot center height used by the 3D-pose variant.
        calibration_path: path to the saved camera intrinsics ``.npz``.
        unit_ft: feet per unit of ``homog_dest`` (for the numbers on the page).
        origin: where its (0, 0) is, "corner" or "center" of the arena.
    """

    def __init__(self, homog_dest, homog_dest_3d, center_height, calibration_path=_DEFAULT_CALIBRATION_PATH,
                 lens=None, unit_ft=1.0, origin="corner"):
        self.unit_ft = unit_ft
        self.origin = origin
        self.homog_dest = np.asarray(homog_dest, dtype=np.float32)
        self.homog_dest_3d = np.asarray(homog_dest_3d, dtype=np.float32)
        self.center_height = center_height
        self.calibration_path = calibration_path
        # Optional radial division lens model: {"cx", "cy", "norm", "k1"}
        # Undistorts distorted camera pixels before the planar homography.
        self.lens = dict(lens) if lens else None

        self.arena_bounds: Tuple[float, float, float, float] = self._compute_arena_bounds()

        self.matrix = None       # forward: (undistorted) pixel → arena
        self.inv_matrix = None   # inverse: arena → (undistorted) pixel
        self.K = None            # camera matrix
        self.D = None            # distortion coefficients
        self.rvec = None         # rotation vector
        self.tvec = None         # translation vector

    def _compute_arena_bounds(self) -> Tuple[float, float, float, float]:
        """Compute (min_x, min_y, max_x, max_y) from destination points, defaulting to 0..48."""
        for pts in (self.homog_dest, self.homog_dest_3d):
            if pts is not None and pts.ndim == 2 and len(pts) > 0 and pts.shape[1] >= 2:
                xs = pts[:, 0]
                ys = pts[:, 1]
                if np.all(np.isfinite(xs)) and np.all(np.isfinite(ys)):
                    return (
                        float(np.min(xs)),
                        float(np.min(ys)),
                        float(np.max(xs)),
                        float(np.max(ys)),
                    )
        return (0.0, 0.0, 48.0, 48.0)

    def undistort_points(self, pts) -> np.ndarray:
        """Apply the division lens model (raw camera pixel → undistorted pixel)."""
        arr = np.asarray(pts, dtype=np.float64)
        if not self.lens:
            return arr
        cx = float(self.lens["cx"])
        cy = float(self.lens["cy"])
        norm = float(self.lens["norm"])
        k1 = float(self.lens["k1"])
        d = arr - np.array([cx, cy], dtype=np.float64)
        r2 = np.sum((d / norm) ** 2, axis=-1, keepdims=True)
        return np.array([cx, cy], dtype=np.float64) + d / (1.0 + k1 * r2)

    def distort_point(self, ux: float, uy: float):
        """Inverse of the division lens model (undistorted pixel → raw camera pixel)."""
        if not self.lens:
            return float(ux), float(uy)
        cx = float(self.lens["cx"])
        cy = float(self.lens["cy"])
        norm = float(self.lens["norm"])
        k1 = float(self.lens["k1"])
        dx = (float(ux) - cx) / norm
        dy = (float(uy) - cy) / norm
        ru2 = dx * dx + dy * dy
        disc = max(1e-9, 1.0 - 4.0 * k1 * ru2)
        scale = 2.0 / (1.0 + np.sqrt(disc))
        return float(cx + dx * norm * scale), float(cy + dy * norm * scale)

    def compute(self, src_points):
        """Compute homography + inverse from pixel-space source points."""
        if self.homog_dest is None or len(self.homog_dest) < 4:
            print("⚠️ Homography destination points not set — skipping compute.")
            return
        src = self.undistort_points(src_points).astype(np.float32)
        method = 0 if len(src) == 4 else cv2.RANSAC
        H, _ = cv2.findHomography(src, self.homog_dest, method, 5.0)
        self.matrix = H
        self.inv_matrix = np.linalg.inv(H) if H is not None else None
        mode = f"lens k1={self.lens['k1']:.3f}" if self.lens else "planar"
        print(f"✅ Homography computed ({mode}, src points: {len(src_points)})")

    def compute_3d_2d(self, src_points):
        """Compute homography + inverse from pixel-space source points (3D pose)."""
        if self.homog_dest_3d is None or len(self.homog_dest_3d) < 4:
            print("⚠️ Homography 3D destination points not set — skipping compute.")
            return
        data = np.load(self.calibration_path)
        self.K = data["camera_matrix"].astype(np.float32)
        self.D = data["dist_coeffs"].astype(np.float32)
        src = np.array(src_points, dtype=np.float32)
        ok, self.rvec, self.tvec = cv2.solvePnP(self.homog_dest_3d, src, self.K, self.D)
        if not ok:
            raise RuntimeError("solvePnP failed to find camera pose.")
        R, _ = cv2.Rodrigues(self.rvec)
        r1 = R[:, 0:1]
        r2 = R[:, 1:2]
        r3 = R[:, 2:3]
        t = self.tvec.reshape(3, 1)
        t_elev = self.center_height * r3 + t
        self.matrix = self.K @ np.hstack([r1, r2, t_elev])
        self.inv_matrix = np.linalg.inv(self.matrix)
        print(f"Homography computed (src points: {len(src_points)})")

    def pixel_to_arena(self, u, v) -> Optional[Tuple[float, float]]:
        if not (math.isfinite(u) and math.isfinite(v)):
            return None
        if self.K is not None and self.D is not None:
            if self.inv_matrix is None:
                return None
            pts = np.array([[[u, v]]], dtype=np.float32)
            ud = cv2.undistortPoints(pts, self.K, self.D, P=self.K)[0, 0]
            if not (math.isfinite(float(ud[0])) and math.isfinite(float(ud[1]))):
                return None
            p = np.array([ud[0], ud[1], 1.0], dtype=np.float64)
            q = self.inv_matrix @ p
        else:
            if self.matrix is None:
                return None
            ud = self.undistort_points([[u, v]])[0]
            if not (math.isfinite(float(ud[0])) and math.isfinite(float(ud[1]))):
                return None
            p = np.array([ud[0], ud[1], 1.0], dtype=np.float64)
            q = self.matrix @ p
        w = float(q[2])
        if not math.isfinite(w) or abs(w) < _MIN_HOMOG_W:
            return None
        x = float(q[0] / w)
        y = float(q[1] / w)
        if not (math.isfinite(x) and math.isfinite(y)):
            return None
        return x, y

    def arena_to_pixel(self, x_arena, y_arena) -> Optional[Tuple[float, float]]:
        if not (math.isfinite(x_arena) and math.isfinite(y_arena)):
            return None
        if self.K is not None and self.D is not None and self.rvec is not None:
            target_3d = np.array([[[x_arena, y_arena, self.center_height]]], dtype=np.float32)
            pixels_2d, _ = cv2.projectPoints(target_3d, self.rvec, self.tvec, self.K, self.D)
            px, py = float(pixels_2d[0, 0, 0]), float(pixels_2d[0, 0, 1])
            if not (math.isfinite(px) and math.isfinite(py)):
                return None
            return px, py
        if self.inv_matrix is None:
            return None
        p = np.array([x_arena, y_arena, 1.0], dtype=np.float64)
        q = self.inv_matrix @ p
        w = float(q[2])
        if not math.isfinite(w) or abs(w) < _MIN_HOMOG_W:
            return None
        ux, uy = float(q[0] / w), float(q[1] / w)
        if not (math.isfinite(ux) and math.isfinite(uy)):
            return None
        px, py = self.distort_point(ux, uy)
        if not (math.isfinite(px) and math.isfinite(py)):
            return None
        return px, py
