#!/usr/bin/env python3
"""
Wall-Safe YOLO (+ Optional IMU) Self-Calibration & Patrol for Nemesis.

Automatically discovers BOTH Tank (CH1=L, CH2=R) and Arcade (CH1=Steer, CH2=Throttle)
Zorro channel mappings using the overhead YOLO centroid (/nemesis/centroid),
with zero IMU required and hard protection against all painted walls.

When /nemesis/imu IS present (unless --no-imu is passed), it ALSO subscribes to
/nemesis/imu to measure live:
  - IMU-fused turn rate (rad/s & deg/s)
  - Linear speed & estimated max speed (ft/s & m/s)
  - Peak linear acceleration (ft/s^2 & g)
  - Angular acceleration (rad/s^2 & deg/s^2)
  - Automatic gyro_sign (+1.0 vs -1.0) verified against YOLO heading change

Sequence:
  1. Single-publisher guard on /policy/channels (refuses to run if saw_policy_node
     or another controller is also publishing).
  2. Countdown after OVERRIDE=OFF so you can flip the Zorro trainer switch
     (while sampling stationary IMU bias & gravity if /nemesis/imu is live).
  3. 4 gentle basis probes [(+,0), (0,+), (+,+), (+,-)] (waiting for real physical
     standstill between every pulse, draining all queued ROS messages on every pass):
       - Evaluates the two orthogonal pairs: Arcade {(+,0), (0,+)} vs Tank {(+,+), (+,-)}.
       - Selects the pair where one probe translates strongly AND its orthogonal partner
         does NOT (refuses to save on thin margin).
       - Optional --facing <deg_or_dir> unambiguously grounds +fwd_vec polarity.
  4. Rotate-then-step check:
       - Step straight -> measure true heading h1, linear speed, and linear accel.
       - Rotate with turn_vec -> measure IMU gyro/quat turn rate, angular accel & sign.
       - Step straight -> measure true heading h2 (ground-truth YOLO delta heading).
       - Refuses to save if measured rotation is < 20 deg!
       - Determines turn_vec's exact CCW/CW sign, IMU-fused turn rate, and gyro_sign.
  5. Composes newly discovered vectors with any already-loaded tread_calibration.json
     mixer (unless --assume-raw is given), saves tread_calibration.json ONLY (never
     mutates saw_policy.yaml), and prompts to restart sim2real.py.
  6. Runs a wall-safe Rotate -> Step -> Verify YOLO patrol with speed-dependent
     braking stop distance and floor size read from arena_homography.json.

Usage:
    scripts/self_calibrate.sh
    scripts/self_calibrate.sh --facing bottom --throttle 0.30
    scripts/self_calibrate.sh --max-speed 0.5 --drive-secs 30
    scripts/self_calibrate.sh --no-imu
"""

from __future__ import annotations

import argparse
from collections import deque
from dataclasses import dataclass, field
from datetime import datetime, timezone
import json
import math
from pathlib import Path
import sys
import time
from types import SimpleNamespace
from typing import Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np
import rclpy
from geometry_msgs.msg import PointStamped
from rclpy.node import Node
from rclpy.qos import HistoryPolicy, QoSProfile, ReliabilityPolicy
from sensor_msgs.msg import Image, Imu
from std_msgs.msg import Bool, Float32MultiArray

REPO_ROOT = Path(__file__).resolve().parent.parent
ARENA_JSON_PATH = REPO_ROOT / "nemesis_dashboard" / "arena_homography.json"
TREAD_CAL_PATH = REPO_ROOT / "nemesis_control" / "tread_calibration.json"

for _p in (str(REPO_ROOT / "nemesis_policy_engine"), str(REPO_ROOT / "nemesis_dashboard")):
    if _p not in sys.path:
        sys.path.insert(0, _p)
from nemesis_policy_engine.safety_shield import nearest_wall, parse_keep_out  # noqa: E402
from utils.homography import Homography  # noqa: E402

ROBOT_RADIUS_FT = 1.917
DEFAULT_ARENA_WIDTH_FT = 48.0
DEFAULT_ARENA_HEIGHT_FT = 48.0
M_TO_FT = 1.0 / 0.3048
FT_TO_M = 0.3048
G_MPS2 = 9.80665
G_FTS2 = G_MPS2 * M_TO_FT  # 32.174 ft/s^2

# Data freshness & pre-save safety thresholds
MAX_SAMPLE_AGE_S = 0.050        # 50 ms target freshness from message stamps
MIN_BASIS_DIST_FT = 0.50        # winning straight probe must move at least this far
MIN_BASIS_CONTRAST = 2.0        # d_fwd / max(d_turn, 0.05) must exceed this
MIN_BASIS_PAIR_MARGIN = 1.4     # winning pair contrast / runner-up pair contrast
MIN_ROTATION_DEG = 20.0         # rotate-then-step & IMU must show >= 20 deg turn
MIN_STEP_DIST_FT = 0.35         # step 1 & step 2 must move at least this far
DEFAULT_V_STILL_FT_S = 0.30     # standstill linear speed threshold (ft/s)
DEFAULT_W_STILL_RAD_S = 0.15    # standstill gyro_z threshold (rad/s)
DEFAULT_STILL_HOLD_S = 0.30     # continuous standstill duration required (s)

IDENTITY_FWD_VEC: Tuple[float, float] = (1.0, 1.0)
IDENTITY_TURN_VEC: Tuple[float, float] = (-1.0, 1.0)

# The 4 basis probes in /policy/channels (CH1, CH2) space:
#   (1, 0) & (0, 1) form the orthogonal Arcade pair
#   (1, 1) & (1,-1) form the orthogonal Tank pair
BASIS_PROBES = [
    ("CH1_ONLY (+,0)",  (1.0,  0.0), ( 0.0, 1.0), "arcade"),
    ("CH2_ONLY (0,+)",  (0.0,  1.0), (-1.0, 0.0), "arcade"),
    ("BOTH_SAME (+,+)", (1.0,  1.0), (-1.0, 1.0), "tank"),
    ("BOTH_OPP (+,-)",  (1.0, -1.0), ( 1.0, 1.0), "tank"),
]

_FACING_MAP = {
    "e": 0.0,
    "east": 0.0,
    "+x": 0.0,
    "x": 0.0,
    "right": 0.0,
    "n": 90.0,
    "north": 90.0,
    "+y": 90.0,
    "y": 90.0,
    "top": 90.0,
    "up": 90.0,
    "w": 180.0,
    "west": 180.0,
    "-x": 180.0,
    "left": 180.0,
    "s": -90.0,
    "south": -90.0,
    "-y": -90.0,
    "bottom": -90.0,
    "down": -90.0,
    "ne": 45.0,
    "nw": 135.0,
    "sw": -135.0,
    "se": -45.0,
}


def _wrap(angle: float) -> float:
    return (angle + math.pi) % (2.0 * math.pi) - math.pi


def _median(vals: Sequence[float]) -> Optional[float]:
    if not vals:
        return None
    s = sorted(vals)
    m = len(s) // 2
    return s[m] if (len(s) % 2 == 1) else 0.5 * (s[m - 1] + s[m])


def _clean_zero(v: float) -> float:
    return 0.0 if abs(v) < 1e-6 else float(v)


def _quat_to_yaw(w: float, x: float, y: float, z: float) -> Optional[float]:
    if not all(math.isfinite(v) for v in (w, x, y, z)):
        return None
    norm = math.sqrt(w * w + x * x + y * y + z * z)
    if not (0.9 < norm < 1.1):
        return None
    qw, qx, qy, qz = w / norm, x / norm, y / norm, z / norm
    return math.atan2(2.0 * (qw * qz + qx * qy), 1.0 - 2.0 * (qy * qy + qz * qz))


def stamp_to_sec(stamp) -> Optional[float]:
    """Convert a ROS builtin_interfaces/Time stamp to seconds, or None if zero/unset."""
    if stamp is None:
        return None
    try:
        sec = int(getattr(stamp, "sec", 0))
        nanosec = int(getattr(stamp, "nanosec", 0))
    except (TypeError, ValueError):
        return None
    if sec == 0 and nanosec == 0:
        return None
    t = float(sec) + 1e-9 * float(nanosec)
    return t if (math.isfinite(t) and t > 0.0) else None


def parse_facing_rad(raw: Optional[str]) -> Optional[float]:
    """Parse --facing <deg_or_dir> into radians CCW from +x.

    Accepts cardinal/axis/edge names (E/+x/right=0, N/+y/top=90, W/-x/left=180,
    S/-y/bottom=-90, NE/NW/SW/SE) or numeric degrees CCW from +x.
    """
    if raw is None:
        return None
    text = str(raw).strip()
    if not text:
        return None
    key = text.lower()
    if key in _FACING_MAP:
        return _wrap(math.radians(_FACING_MAP[key]))
    try:
        deg = float(text)
    except ValueError as exc:
        raise ValueError(
            f"Invalid --facing value {raw!r}: expected degrees CCW from +x or one of "
            "E/+x/right, N/+y/top, W/-x/left, S/-y/bottom."
        ) from exc
    if not math.isfinite(deg):
        raise ValueError(f"Invalid non-finite --facing value {raw!r}.")
    return _wrap(math.radians(deg))


def load_existing_mixer(
    tread_path: Optional[Path] = None,
) -> Tuple[Tuple[float, float], Tuple[float, float], bool]:
    """Read an existing tread_calibration.json using the exact same rules as sim2real.py.

    Returns (fwd_vec, turn_vec, was_loaded). Falls back to identity if absent or invalid.
    """
    path = TREAD_CAL_PATH if tread_path is None else tread_path
    if not path.is_file():
        return IDENTITY_FWD_VEC, IDENTITY_TURN_VEC, False
    try:
        cal = json.loads(path.read_text(encoding="utf-8"))
        if "fwd_vec" in cal and "turn_vec" in cal:
            fv = (float(cal["fwd_vec"][0]), float(cal["fwd_vec"][1]))
            tv = (float(cal["turn_vec"][0]), float(cal["turn_vec"][1]))
        else:
            swap = bool(cal.get("swap_lr", False))
            ls = -1.0 if float(cal.get("left_sign", 1.0)) < 0 else 1.0
            rs = -1.0 if float(cal.get("right_sign", 1.0)) < 0 else 1.0
            fv = (rs, ls) if swap else (ls, rs)
            tv = (rs, -ls) if swap else (-ls, rs)
        if not all(math.isfinite(v) for v in (*fv, *tv)):
            return IDENTITY_FWD_VEC, IDENTITY_TURN_VEC, False
        det = fv[0] * tv[1] - fv[1] * tv[0]
        if abs(det) < 1e-3:
            return IDENTITY_FWD_VEC, IDENTITY_TURN_VEC, False
        return fv, tv, True
    except Exception:
        return IDENTITY_FWD_VEC, IDENTITY_TURN_VEC, False


def compose_mixer(
    fwd_old: Tuple[float, float],
    turn_old: Tuple[float, float],
    fwd_probe: Tuple[float, float],
    turn_probe: Tuple[float, float],
) -> Tuple[Tuple[float, float], Tuple[float, float], str, float, float]:
    """Compose an already-loaded sim2real.py mixer M_old with newly probed residual
    vectors (fwd_probe, turn_probe) in /policy/channels (wL, wR) space.

    In sim2real.py:
        thr  = 0.5 * (wL + wR)
        turn = 0.5 * (wR - wL)
        out  = thr * fwd_old + turn * turn_old = M_old @ U @ [wL, wR]^T

    So the raw PPM vectors that actually drove the robot straight and CCW are:
        fwd_raw  = M_old @ U @ fwd_probe
        turn_raw = M_old @ U @ turn_probe

    Each resulting vector is normalized by its infinity norm (so full command hits
    +/-1.0 PPM). Returns (fwd_final, turn_final, mode, scale_fwd, scale_turn).
    """
    def _apply_old(u: Tuple[float, float]) -> Tuple[float, float]:
        thr = 0.5 * (u[0] + u[1])
        trn = 0.5 * (u[1] - u[0])
        return (
            thr * fwd_old[0] + trn * turn_old[0],
            thr * fwd_old[1] + trn * turn_old[1],
        )

    fwd_raw = _apply_old(fwd_probe)
    turn_raw = _apply_old(turn_probe)
    scale_fwd = max(abs(fwd_raw[0]), abs(fwd_raw[1]))
    scale_turn = max(abs(turn_raw[0]), abs(turn_raw[1]))
    if scale_fwd < 1e-6 or scale_turn < 1e-6:
        raise ValueError(
            f"Degenerate mixer composition: fwd_raw={fwd_raw}, turn_raw={turn_raw} "
            f"(from old={fwd_old}/{turn_old}, probe={fwd_probe}/{turn_probe})"
        )

    fwd_final = (_clean_zero(fwd_raw[0] / scale_fwd), _clean_zero(fwd_raw[1] / scale_fwd))
    turn_final = (_clean_zero(turn_raw[0] / scale_turn), _clean_zero(turn_raw[1] / scale_turn))
    mode = "arcade" if min(abs(fwd_final[0]), abs(fwd_final[1])) < 0.25 else "tank"
    return fwd_final, turn_final, mode, scale_fwd, scale_turn


def load_arena_config(
    arena_json_path: Optional[Path] = None,
) -> Tuple[float, float, Tuple[Tuple[float, float, float, float], ...], Optional[SimpleNamespace], Optional[Homography]]:
    """Load arena floor size (width_ft, height_ft), keep_out boxes, arena_spec for
    nearest_wall(), and Homography from arena_homography.json.

    Falls back to 48 x 48 ft only if arena_homography.json (or its width/height) is absent.
    """
    path = ARENA_JSON_PATH if arena_json_path is None else arena_json_path
    width_ft = DEFAULT_ARENA_WIDTH_FT
    height_ft = DEFAULT_ARENA_HEIGHT_FT
    keep_out: Tuple[Tuple[float, float, float, float], ...] = ()
    homography: Optional[Homography] = None

    if path.is_file():
        try:
            arena_data = json.loads(path.read_text(encoding="utf-8"))
            w_raw = arena_data.get("width_ft")
            h_raw = arena_data.get("height_ft")
            if w_raw is not None and math.isfinite(float(w_raw)) and float(w_raw) > 2.0:
                width_ft = float(w_raw)
            if h_raw is not None and math.isfinite(float(h_raw)) and float(h_raw) > 2.0:
                height_ft = float(h_raw)
            keep_out = parse_keep_out(arena_data.get("keep_out", []))
            if arena_data.get("arena_points_ft") and arena_data.get("pixel_points"):
                H = Homography(
                    [tuple(p) for p in arena_data["arena_points_ft"]],
                    [],
                    0.0,
                    lens=arena_data.get("lens"),
                )
                H.compute([tuple(p) for p in arena_data["pixel_points"]])
                if H.inv_matrix is not None:
                    homography = H
        except Exception as exc:
            print(f"WARN: could not load arena/keep_out from {arena_json_path}: {exc}", flush=True)

    # Custom non-48x48 floor uses plain rectangle walls [0, width_ft] x [0, height_ft];
    # standard 48x48 uses BattleBox walls + bulges (arena=None) plus keep_out boxes.
    is_custom_floor = (
        abs(width_ft - DEFAULT_ARENA_WIDTH_FT) > 0.1
        or abs(height_ft - DEFAULT_ARENA_HEIGHT_FT) > 0.1
    )
    arena_spec = (
        SimpleNamespace(plain=True, off_x=0.0, off_y=0.0, width=width_ft, height=height_ft)
        if is_custom_floor
        else None
    )
    return width_ft, height_ft, keep_out, arena_spec, homography


def compute_patrol_stop_dist(
    speed_ft_s: float,
    *,
    base_margin_ft: float = 3.5,
    robot_radius_ft: float = ROBOT_RADIUS_FT,
    reaction_s: float = 0.25,
    brake_decel_ft_s2: float = 15.0,
    safety_pad_ft: float = 1.0,
) -> float:
    """Compute speed-dependent wall/keep-out stop clearance (ft past robot radius).

    stop_dist = max(base_margin_ft,
                    robot_radius + reaction_s * speed + speed^2 / (2 * brake_decel) + safety_pad)
    """
    v = max(0.0, float(speed_ft_s)) if math.isfinite(speed_ft_s) else 0.0
    a_brk = max(1.0, float(brake_decel_ft_s2)) if math.isfinite(brake_decel_ft_s2) else 15.0
    dyn = float(robot_radius_ft) + float(reaction_s) * v + (v * v) / (2.0 * a_brk) + float(safety_pad_ft)
    return max(float(base_margin_ft), dyn)


def estimate_window_speed_ft_s(
    samples: Sequence[Tuple[float, float, float]],
    window_s: float = 0.16,
) -> Optional[float]:
    """Robustly estimate centroid linear speed (ft/s) over recent (t, x, y) samples.

    Uses a split-half median displacement over the trailing window so single-frame
    YOLO centroid jitter does not falsely report motion while standing still.
    """
    if len(samples) < 2:
        return None
    t_latest = samples[-1][0]
    win = [p for p in samples if (t_latest - p[0]) <= window_s]
    if len(win) < 2:
        win = list(samples[-2:])
    span = win[-1][0] - win[0][0]
    if span < 0.04:
        return None
    if len(win) >= 4:
        mid = len(win) // 2
        h1, h2 = win[:mid], win[mid:]
        t1 = _median([p[0] for p in h1])
        x1 = _median([p[1] for p in h1])
        y1 = _median([p[2] for p in h1])
        t2 = _median([p[0] for p in h2])
        x2 = _median([p[1] for p in h2])
        y2 = _median([p[2] for p in h2])
        dt = (t2 - t1) if (t1 is not None and t2 is not None) else 0.0
        if dt < 0.02 or x1 is None or y1 is None or x2 is None or y2 is None:
            return None
        v = math.hypot(x2 - x1, y2 - y1) / dt
    else:
        v = math.hypot(win[-1][1] - win[0][1], win[-1][2] - win[0][2]) / span
    return v if (math.isfinite(v) and v < 80.0) else None


@dataclass
class PulseTelemetry:
    """Raw time-series samples collected during one commanded _pulse()."""
    label: str
    cmd_mag: float
    dur_s: float
    pos_samples: List[Tuple[float, float, float]] = field(default_factory=list)
    # (t_sample_s, yaw_raw_or_nan, gz_raw_rps, ax_mps2, ay_mps2, az_mps2)
    imu_samples: List[Tuple[float, float, float, float, float, float]] = field(default_factory=list)


def analyze_linear_pulse(
    tel: PulseTelemetry,
    ax_bias: float = 0.0,
    ay_bias: float = 0.0,
) -> dict:
    """Measure linear speed (ft/s), extrapolated max speed (ft/s), and peak linear
    acceleration (ft/s^2 & g) from YOLO centroid trajectory and optional IMU accel."""
    out: Dict[str, Optional[float]] = {
        "peak_speed_ft_s": None,
        "est_max_speed_ft_s": None,
        "cam_accel_ft_s2": None,
        "imu_accel_ft_s2": None,
        "peak_accel_ft_s2": None,
        "peak_accel_g": None,
    }
    cmd = max(0.05, abs(float(tel.cmd_mag)))

    # 1. Camera-derived windowed speed & acceleration
    pts = tel.pos_samples
    if len(pts) >= 3:
        uniq = [pts[0]]
        for p in pts[1:]:
            if p[0] > uniq[-1][0] + 1e-4 and (abs(p[1] - uniq[-1][1]) > 1e-5 or abs(p[2] - uniq[-1][2]) > 1e-5):
                uniq.append(p)
        speeds: List[Tuple[float, float]] = []
        for i in range(len(uniq)):
            t0, x0, y0 = uniq[i]
            for j in range(i + 1, len(uniq)):
                dt = uniq[j][0] - t0
                if dt >= 0.12:
                    v = math.hypot(uniq[j][1] - x0, uniq[j][2] - y0) / dt
                    if math.isfinite(v) and v < 60.0:
                        speeds.append((0.5 * (t0 + uniq[j][0]), v))
                    break
        if speeds:
            v_vals = sorted(v for _, v in speeds)
            idx90 = min(len(v_vals) - 1, int(0.90 * (len(v_vals) - 1)))
            peak_v = v_vals[idx90]
            out["peak_speed_ft_s"] = peak_v
            out["est_max_speed_ft_s"] = peak_v / cmd

            cam_accs: List[float] = []
            for i in range(len(speeds)):
                for j in range(i + 1, len(speeds)):
                    dt = speeds[j][0] - speeds[i][0]
                    if dt >= 0.10:
                        dv = speeds[j][1] - speeds[i][1]
                        if dv > 0.0:
                            cam_accs.append(dv / dt)
                        break
            if cam_accs:
                cam_accs.sort()
                out["cam_accel_ft_s2"] = cam_accs[min(len(cam_accs) - 1, int(0.90 * (len(cam_accs) - 1)))]

    # 2. IMU-derived planar horizontal acceleration (gravity-bias removed)
    if len(tel.imu_samples) >= 3:
        horiz_fts2: List[float] = []
        for _, _, _, ax, ay, _ in tel.imu_samples:
            if math.isfinite(ax) and math.isfinite(ay):
                a_m = math.hypot(ax - ax_bias, ay - ay_bias)
                if a_m < 80.0:
                    horiz_fts2.append(a_m * M_TO_FT)
        if len(horiz_fts2) >= 3:
            smooth = [
                (horiz_fts2[i - 1] + horiz_fts2[i] + horiz_fts2[i + 1]) / 3.0
                for i in range(1, len(horiz_fts2) - 1)
            ]
            smooth.sort()
            out["imu_accel_ft_s2"] = smooth[min(len(smooth) - 1, int(0.95 * (len(smooth) - 1)))]

    best_acc = out["imu_accel_ft_s2"] if out["imu_accel_ft_s2"] is not None else out["cam_accel_ft_s2"]
    if best_acc is not None:
        out["peak_accel_ft_s2"] = best_acc
        out["peak_accel_g"] = best_acc / G_FTS2
    return out


def analyze_rotation_pulse(
    tel: PulseTelemetry,
    gz_bias: float = 0.0,
) -> dict:
    """Measure raw IMU delta yaw, steady/peak angular rate (rad/s), and angular
    acceleration (rad/s^2) during a rotation pulse."""
    out: Dict[str, Optional[float]] = {
        "imu_dyaw_raw_rad": None,
        "imu_gz_steady_raw_rps": None,
        "imu_gz_peak_rps": None,
        "imu_turn_rate_full_rps": None,
        "angular_accel_rad_s2": None,
        "angular_accel_full_rad_s2": None,
        "n_samples": float(len(tel.imu_samples)),
    }
    samples = tel.imu_samples
    if len(samples) < 3:
        return out

    cmd = max(0.05, abs(float(tel.cmd_mag)))
    t0 = samples[0][0]
    t_end = samples[-1][0]
    span = max(t_end - t0, 1e-3)

    dyaw_quat = 0.0
    quat_steps = 0
    prev_yaw = None
    dyaw_gyro = 0.0
    gz_corr: List[Tuple[float, float]] = []

    for idx, (t, yaw, gz, _, _, _) in enumerate(samples):
        g = gz - gz_bias
        gz_corr.append((t, g))
        if math.isfinite(yaw):
            if prev_yaw is not None:
                dyaw_quat += _wrap(yaw - prev_yaw)
                quat_steps += 1
            prev_yaw = yaw
        if idx > 0:
            dt = max(0.0, min(0.25, t - samples[idx - 1][0]))
            g_prev = samples[idx - 1][2] - gz_bias
            dyaw_gyro += 0.5 * (g_prev + g) * dt

    dyaw_raw = dyaw_quat if quat_steps >= max(2, len(samples) // 2) else dyaw_gyro
    out["imu_dyaw_raw_rad"] = dyaw_raw

    mid_rates = [g for t, g in gz_corr if (t - t0) >= 0.30 * span]
    if not mid_rates:
        mid_rates = [g for _, g in gz_corr]
    gz_steady_signed = _median(mid_rates)
    abs_rates = sorted(abs(g) for _, g in gz_corr)
    gz_peak = abs_rates[min(len(abs_rates) - 1, int(0.90 * (len(abs_rates) - 1)))]

    out["imu_gz_steady_raw_rps"] = gz_steady_signed
    out["imu_gz_peak_rps"] = gz_peak

    eff_rate = (
        abs(gz_steady_signed)
        if (gz_steady_signed is not None and abs(gz_steady_signed) > 0.15)
        else (abs(dyaw_raw) / span)
    )
    if eff_rate > 0.05:
        out["imu_turn_rate_full_rps"] = eff_rate / cmd

    alphas: List[float] = []
    for i in range(len(gz_corr)):
        ti, gi = gz_corr[i]
        if (ti - t0) > 0.65 * span:
            break
        for j in range(i + 1, len(gz_corr)):
            dt = gz_corr[j][0] - ti
            if dt >= 0.06:
                d_abs = abs(gz_corr[j][1]) - abs(gi)
                if d_abs > 0.10:
                    alphas.append(d_abs / dt)
                break
    if alphas:
        alphas.sort()
        alpha_obs = alphas[min(len(alphas) - 1, int(0.85 * (len(alphas) - 1)))]
        out["angular_accel_rad_s2"] = alpha_obs
        out["angular_accel_full_rad_s2"] = alpha_obs / cmd
    elif eff_rate > 0.2:
        thresh = 0.80 * eff_rate
        for t, g in gz_corr:
            if abs(g) >= thresh and (t - t0) > 0.02:
                alpha_obs = thresh / (t - t0)
                out["angular_accel_rad_s2"] = alpha_obs
                out["angular_accel_full_rad_s2"] = alpha_obs / cmd
                break

    return out


def pick_basis(
    probe_disps: Sequence[Tuple[str, Tuple[float, float], Tuple[float, float], str, float, float, float]],
    *,
    min_dist_ft: float = MIN_BASIS_DIST_FT,
    min_contrast: float = MIN_BASIS_CONTRAST,
    min_pair_margin: float = MIN_BASIS_PAIR_MARGIN,
    eps_ft: float = 0.05,
) -> dict:
    """Evaluate the two orthogonal probe pairs — Arcade {(+,0), (0,+)} and
    Tank {(+,+), (+,-)} — and select the pair where ONE probe translates strongly
    AND its orthogonal partner does NOT.

    Returns a dict including ``valid`` and ``refusal_reasons`` so callers refuse to
    save calibration when the separation margin is too thin or ambiguous.
    """
    arcade = [p for p in probe_disps if p[3] == "arcade"]
    tank = [p for p in probe_disps if p[3] == "tank"]

    pair_evals = []
    for pair_mode, items in (("arcade", arcade), ("tank", tank)):
        if len(items) < 2:
            continue
        ordered = sorted(items, key=lambda item: float(item[6]), reverse=True)
        win, partner = ordered[0], ordered[1]
        d_fwd = max(0.0, float(win[6]))
        d_turn = max(0.0, float(partner[6]))
        contrast = d_fwd / max(d_turn, eps_ft)
        # Prefer pairs that actually exceed min_dist_ft; rank by translation contrast
        meets_dist = d_fwd >= min_dist_ft
        rank_key = (1 if meets_dist else 0, contrast, d_fwd - d_turn, d_fwd)
        pair_evals.append(
            {
                "pair_mode": pair_mode,
                "win": win,
                "partner": partner,
                "d_fwd": d_fwd,
                "d_turn": d_turn,
                "contrast": contrast,
                "rank_key": rank_key,
            }
        )

    if not pair_evals:
        raise ValueError("pick_basis requires at least one complete orthogonal probe pair.")

    pair_evals.sort(key=lambda e: e["rank_key"], reverse=True)
    best_pair = pair_evals[0]
    runner_up = pair_evals[1] if len(pair_evals) > 1 else None

    name, fwd_vec, turn_vec, mode, dx, dy, dist = best_pair["win"]
    partner = best_pair["partner"]
    d_fwd = best_pair["d_fwd"]
    d_turn = best_pair["d_turn"]
    contrast = best_pair["contrast"]
    runner_contrast = runner_up["contrast"] if runner_up is not None else 1.0
    pair_margin = contrast / max(runner_contrast, 1.0)

    refusal_reasons: List[str] = []
    if d_fwd < min_dist_ft:
        refusal_reasons.append(
            f"Winning straight probe {name} only moved {d_fwd:.2f} ft (< {min_dist_ft:.2f} ft minimum)."
        )
    if contrast < min_contrast:
        refusal_reasons.append(
            f"Thin straight-vs-spin contrast on {mode.upper()} pair: "
            f"{name}={d_fwd:.2f} ft vs {partner[0]}={d_turn:.2f} ft "
            f"(ratio {contrast:.2f} < {min_contrast:.2f})."
        )
    if runner_up is not None and pair_margin < min_pair_margin:
        refusal_reasons.append(
            f"Ambiguous Tank vs Arcade separation: winning {mode.upper()} pair contrast "
            f"{contrast:.2f} vs runner-up {runner_up['pair_mode'].upper()} contrast "
            f"{runner_contrast:.2f} (margin {pair_margin:.2f} < {min_pair_margin:.2f})."
        )

    return {
        "probe_name": name,
        "partner_name": partner[0],
        "mode": mode,
        "fwd_vec": fwd_vec,
        "turn_vec": turn_vec,
        "dx": float(dx),
        "dy": float(dy),
        "dist": d_fwd,
        "partner_dist": d_turn,
        "contrast_ratio": contrast,
        "runner_up_ratio": runner_contrast,
        "pair_margin": pair_margin,
        "valid": len(refusal_reasons) == 0,
        "refusal_reasons": refusal_reasons,
    }


def apply_facing(
    fwd_vec: Tuple[float, float],
    dx: float,
    dy: float,
    facing_rad: Optional[float],
) -> Tuple[Tuple[float, float], float, float, bool, float]:
    """Ground +fwd_vec polarity to the physical robot front using --facing.

    Flips fwd_vec if the measured straight displacement has a negative dot product
    with the unit vector along facing_rad.
    Returns (fwd_vec, dx, dy, flipped, dot_ft).
    """
    if facing_rad is None:
        return fwd_vec, dx, dy, False, 0.0
    dot = dx * math.cos(facing_rad) + dy * math.sin(facing_rad)
    if dot < 0.0:
        return (_clean_zero(-fwd_vec[0]), _clean_zero(-fwd_vec[1])), -dx, -dy, True, dot
    return fwd_vec, dx, dy, False, dot


def validate_calibration_pre_save(
    picked: dict,
    dh_raw_rad: float,
    *,
    d1_ft: float,
    d2_ft: float,
    imu_dyaw_raw_rad: Optional[float] = None,
    min_rot_deg: float = MIN_ROTATION_DEG,
    min_step_dist_ft: float = MIN_STEP_DIST_FT,
) -> Tuple[bool, List[str]]:
    """Run all pre-save safety checks before writing tread_calibration.json.

    Refuses to save on:
      - thin basis separation / weak straight probe distance
      - weak step 1 or step 2 translation (< min_step_dist_ft)
      - rotate-then-step YOLO delta heading < 20 deg
      - live IMU rotation delta < 20 deg
    """
    reasons: List[str] = list(picked.get("refusal_reasons", []))
    min_rot_rad = math.radians(min_rot_deg)

    if not math.isfinite(d1_ft) or d1_ft < min_step_dist_ft:
        reasons.append(
            f"STEP 1 displacement too small ({d1_ft:.2f} ft < {min_step_dist_ft:.2f} ft) to measure heading."
        )
    if not math.isfinite(d2_ft) or d2_ft < min_step_dist_ft:
        reasons.append(
            f"STEP 2 displacement too small ({d2_ft:.2f} ft < {min_step_dist_ft:.2f} ft) to measure heading."
        )
    if not math.isfinite(dh_raw_rad) or abs(dh_raw_rad) < min_rot_rad:
        deg = math.degrees(dh_raw_rad) if math.isfinite(dh_raw_rad) else float("nan")
        reasons.append(
            f"YOLO rotate-then-step measured only {abs(deg):.1f} deg (< {min_rot_deg:.1f} deg minimum); "
            "cannot reliably determine turn sign or turn rate."
        )
    if imu_dyaw_raw_rad is not None:
        if not math.isfinite(imu_dyaw_raw_rad) or abs(imu_dyaw_raw_rad) < min_rot_rad:
            ideg = math.degrees(imu_dyaw_raw_rad) if math.isfinite(imu_dyaw_raw_rad) else float("nan")
            reasons.append(
                f"IMU rotation check measured only {abs(ideg):.1f} deg (< {min_rot_deg:.1f} deg minimum)."
            )

    return len(reasons) == 0, reasons


def save_calibration(
    mode: str,
    fwd_vec: Tuple[float, float],
    turn_vec: Tuple[float, float],
    turn_rate_rps: float,
    latency_s: Optional[float],
    dynamics: Optional[dict] = None,
    tread_path: Optional[Path] = None,
):
    """Write calibrated mixer + dynamics to tread_calibration.json ONLY.

    Never mutates nemesis_policy_engine/config/saw_policy.yaml (measured latency_s
    is printed to stdout/logs only).
    """
    path = TREAD_CAL_PATH if tread_path is None else tread_path
    payload: Dict[str, object] = {
        "mode": mode,
        "fwd_vec": [round(_clean_zero(float(fwd_vec[0])), 3), round(_clean_zero(float(fwd_vec[1])), 3)],
        "turn_vec": [round(_clean_zero(float(turn_vec[0])), 3), round(_clean_zero(float(turn_vec[1])), 3)],
        "turn_rate_rps": round(float(turn_rate_rps), 3),
        "turn_rate_deg_s": round(math.degrees(float(turn_rate_rps)), 1),
    }
    if dynamics:
        if dynamics.get("linear_speed_ft_s") is not None:
            payload["linear_speed_ft_s"] = round(float(dynamics["linear_speed_ft_s"]), 3)
        if dynamics.get("max_speed_ft_s") is not None:
            payload["max_speed_ft_s"] = round(float(dynamics["max_speed_ft_s"]), 3)
        if dynamics.get("peak_accel_ft_s2") is not None:
            payload["peak_accel_ft_s2"] = round(float(dynamics["peak_accel_ft_s2"]), 2)
        if dynamics.get("peak_accel_g") is not None:
            payload["peak_accel_g"] = round(float(dynamics["peak_accel_g"]), 3)
        if dynamics.get("angular_accel_rad_s2") is not None:
            payload["angular_accel_rad_s2"] = round(float(dynamics["angular_accel_rad_s2"]), 2)
        if dynamics.get("gyro_sign") is not None:
            payload["gyro_sign"] = float(dynamics["gyro_sign"])
        payload["imu_used"] = bool(dynamics.get("imu_used", False))
        payload["dynamics"] = dynamics

    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")

    if latency_s is not None:
        print(
            f"  [info] Measured cmd-to-motion latency_s = {latency_s:.3f} s "
            "(logged only; saw_policy.yaml is NOT modified).",
            flush=True,
        )
    print(
        "\n*** Saved tread_calibration.json — RESTART THE PPM NODE (sim2real.py) "
        "for the new calibration to take effect! ***\n",
        flush=True,
    )


class SelfCalibrator(Node):
    def __init__(self, args):
        super().__init__("nemesis_self_calibrator")
        self.args = args

        self.pub = self.create_publisher(Float32MultiArray, "/policy/channels", 10)
        self.create_subscription(PointStamped, "/nemesis/centroid", self._on_centroid, 20)
        self.create_subscription(Bool, "/nemesis/override", self._on_override, 20)

        # Callback counter used by _spin_drain() to empty all queued ROS messages
        self._rx_count: int = 0

        # Optional IMU subscription (calibration works cleanly with OR without /nemesis/imu)
        self.use_imu: bool = not getattr(args, "no_imu", False)
        self.imu_t: float = 0.0            # message stamp time (s)
        self.imu_recv_t: float = 0.0       # receive ROS clock time (s)
        self.last_imu_age_s: float = float("inf")
        self.max_imu_age_s: float = 0.0
        self.imu_times: deque = deque(maxlen=40)
        self.imu_gz: float = 0.0
        self.imu_yaw: float = float("nan")
        self.imu_accel: Tuple[float, float, float] = (0.0, 0.0, 0.0)
        self._still_gz: List[float] = []
        self._still_ax: List[float] = []
        self._still_ay: List[float] = []
        self._still_az: List[float] = []
        self._active_tel: Optional[PulseTelemetry] = None
        self.gyro_sign: Optional[float] = None
        if self.use_imu:
            self.create_subscription(Imu, "/nemesis/imu", self._on_imu, 50)

        # Arena size & painted walls from arena_homography.json (fallback 48x48 only if absent)
        (
            self.arena_width_ft,
            self.arena_height_ft,
            self.keep_out,
            self.arena_spec,
            self.homography,
        ) = load_arena_config(ARENA_JSON_PATH)

        # Check for already-loaded tread_calibration.json in sim2real.py
        if getattr(args, "assume_raw", False):
            self.existing_fwd_vec = IDENTITY_FWD_VEC
            self.existing_turn_vec = IDENTITY_TURN_VEC
            self.existing_cal_loaded = False
        else:
            (
                self.existing_fwd_vec,
                self.existing_turn_vec,
                self.existing_cal_loaded,
            ) = load_existing_mixer(TREAD_CAL_PATH)

        self.facing_rad: Optional[float] = parse_facing_rad(getattr(args, "facing", None))

        self.pos: Optional[Tuple[float, float]] = None
        self.pos_t: float = 0.0            # message stamp time (s)
        self.pos_recv_t: float = 0.0       # receive ROS clock time (s)
        self.last_pos_age_s: float = float("inf")
        self.max_pos_age_s: float = 0.0
        self._pos_history: deque = deque(maxlen=80)
        self._warned_unset_pos_stamp: bool = False
        self._warned_unset_imu_stamp: bool = False
        self._last_age_warn_t: float = 0.0

        self.override: bool = True
        self.override_t: float = 0.0       # std_msgs/Bool has no header; uses ROS clock

        self.latest_frame: Optional[np.ndarray] = None
        self.status_text: str = "Waiting for /nemesis/centroid and OVERRIDE=OFF..."
        self.est_heading: Optional[float] = None
        self.target_pt: Optional[Tuple[float, float]] = None
        self._last_draw_t: float = 0.0
        self._window_name = "Nemesis Self-Calibrate (q / Esc to abort)"
        self._show_window = not args.no_display

        if self._show_window:
            image_qos = QoSProfile(
                reliability=ReliabilityPolicy.BEST_EFFORT,
                history=HistoryPolicy.KEEP_LAST,
                depth=1,
            )
            self.create_subscription(Image, "/camera/image_raw", self._on_image, image_qos)
            cv2.namedWindow(self._window_name, cv2.WINDOW_NORMAL)

    def _now_ros_s(self) -> float:
        return float(self.get_clock().now().nanoseconds) * 1e-9

    def _spin_drain(self, first_timeout_s: float = 0.0, max_msgs: int = 256) -> int:
        """Drain ALL waiting ROS messages so subscription queues never build lag."""
        total = 0
        before = self._rx_count
        rclpy.spin_once(self, timeout_sec=max(0.0, float(first_timeout_s)))
        delta = self._rx_count - before
        total += delta
        if delta == 0:
            return total
        for _ in range(max_msgs - 1):
            before = self._rx_count
            rclpy.spin_once(self, timeout_sec=0.0)
            delta = self._rx_count - before
            if delta == 0:
                break
            total += delta
        return total

    def check_single_publisher(self, topic: str = "/policy/channels") -> int:
        """Refuse to run if another node (e.g. saw_policy_node) is also publishing on topic."""
        n_pubs = int(self.count_publishers(topic))
        if n_pubs > 1:
            raise RuntimeError(
                f"REFUSING to run: detected {n_pubs} publishers on {topic} (expected only 1 = self_calibrate). "
                "Stop saw_policy_node or any other controller before running self_calibrate.py!"
            )
        return n_pubs

    def _pos_age_s(self) -> float:
        if self.pos is None or self.pos_t <= 0.0:
            return float("inf")
        return max(0.0, self._now_ros_s() - self.pos_t)

    def _imu_age_s(self) -> float:
        if not self.use_imu or self.imu_t <= 0.0:
            return float("inf")
        return max(0.0, self._now_ros_s() - self.imu_t)

    def _imu_live(self, max_age_s: float = 1.0) -> bool:
        return self.use_imu and self.imu_t > 0.0 and self._imu_age_s() < max_age_s

    def _imu_hz(self) -> float:
        if len(self.imu_times) < 2:
            return 0.0
        span = self.imu_times[-1] - self.imu_times[0]
        return (len(self.imu_times) - 1) / span if span > 1e-3 else 0.0

    def _imu_biases(self) -> Tuple[float, float, float, Optional[float]]:
        gz_b = _median(self._still_gz) or 0.0
        ax_b = _median(self._still_ax) or 0.0
        ay_b = _median(self._still_ay) or 0.0
        az_m = _median(self._still_az)
        return gz_b, ax_b, ay_b, az_m

    def _on_centroid(self, msg: PointStamped):
        self._rx_count += 1
        if msg.point.z > 0.5:
            return
        x, y = float(msg.point.x), float(msg.point.y)
        if not (math.isfinite(x) and math.isfinite(y)):
            return
        now_ros = self._now_ros_s()
        stamp_s = stamp_to_sec(getattr(msg, "header", None) and msg.header.stamp)
        if stamp_s is None:
            if not self._warned_unset_pos_stamp:
                self._warned_unset_pos_stamp = True
                print("WARN: /nemesis/centroid header.stamp is zero/unset; falling back to receive time.", flush=True)
            sample_t = now_ros
        elif stamp_s > now_ros + 1.0:
            sample_t = now_ros
        else:
            # Drop stale out-of-order frames
            if self.pos_t > 0.0 and stamp_s < self.pos_t - 1e-6:
                return
            sample_t = stamp_s

        age_s = max(0.0, now_ros - sample_t)
        self.last_pos_age_s = age_s
        if age_s > self.max_pos_age_s:
            self.max_pos_age_s = age_s
        if age_s > MAX_SAMPLE_AGE_S and (now_ros - self._last_age_warn_t) > 2.0:
            self._last_age_warn_t = now_ros
            print(
                f"  [warn] /nemesis/centroid stamp age {age_s * 1000.0:.1f} ms (> {MAX_SAMPLE_AGE_S * 1000.0:.0f} ms)",
                flush=True,
            )

        self.pos = (x, y)
        self.pos_t = sample_t
        self.pos_recv_t = now_ros
        self._pos_history.append((sample_t, x, y))
        if self._active_tel is not None:
            self._active_tel.pos_samples.append((sample_t, x, y))

    def _on_imu(self, msg: Imu):
        self._rx_count += 1
        gz = float(msg.angular_velocity.z)
        ax = float(msg.linear_acceleration.x)
        ay = float(msg.linear_acceleration.y)
        az = float(msg.linear_acceleration.z)
        if not all(math.isfinite(v) for v in (gz, ax, ay, az)):
            return
        yaw = _quat_to_yaw(
            float(msg.orientation.w),
            float(msg.orientation.x),
            float(msg.orientation.y),
            float(msg.orientation.z),
        )
        yaw_val = yaw if yaw is not None else float("nan")
        now_ros = self._now_ros_s()
        stamp_s = stamp_to_sec(getattr(msg, "header", None) and msg.header.stamp)
        if stamp_s is None:
            if not self._warned_unset_imu_stamp:
                self._warned_unset_imu_stamp = True
                print("WARN: /nemesis/imu header.stamp is zero/unset; falling back to receive time.", flush=True)
            sample_t = now_ros
        elif stamp_s > now_ros + 1.0:
            sample_t = now_ros
        else:
            if self.imu_t > 0.0 and stamp_s < self.imu_t - 1e-6:
                return
            sample_t = stamp_s

        age_s = max(0.0, now_ros - sample_t)
        self.last_imu_age_s = age_s
        if age_s > self.max_imu_age_s:
            self.max_imu_age_s = age_s

        self.imu_t = sample_t
        self.imu_recv_t = now_ros
        self.imu_times.append(sample_t)
        self.imu_gz = gz
        self.imu_yaw = yaw_val
        self.imu_accel = (ax, ay, az)
        if self._active_tel is not None:
            self._active_tel.imu_samples.append((sample_t, yaw_val, gz, ax, ay, az))

    def _record_still_imu_sample(self):
        if not self._imu_live(0.3):
            return
        if len(self._still_gz) < 250:
            self._still_gz.append(self.imu_gz)
            self._still_ax.append(self.imu_accel[0])
            self._still_ay.append(self.imu_accel[1])
            self._still_az.append(self.imu_accel[2])

    def _on_override(self, msg: Bool):
        self._rx_count += 1
        self.override = bool(msg.data)
        self.override_t = self._now_ros_s()

    def _on_image(self, msg: Image):
        self._rx_count += 1
        if msg.encoding not in ("bgr8", "rgb8") or msg.height == 0 or msg.width == 0:
            return
        arr = np.frombuffer(msg.data, dtype=np.uint8)
        expected = msg.height * msg.width * 3
        if arr.size < expected:
            return
        frame = arr[:expected].reshape((msg.height, msg.width, 3))
        if msg.encoding == "rgb8":
            frame = cv2.cvtColor(frame, cv2.COLOR_RGB2BGR)
        self.latest_frame = frame

    def _nearest_wall(self, x: float, y: float) -> Tuple[float, float, float]:
        return nearest_wall(
            x,
            y,
            arena=self.arena_spec,
            keep_out=self.keep_out,
            robot_radius_ft=ROBOT_RADIUS_FT,
        )

    def _refresh_display(self):
        if not self._show_window:
            return
        now = time.monotonic()
        if now - self._last_draw_t < 1.0 / 25.0:
            return
        self._last_draw_t = now

        if self.latest_frame is None:
            canvas = np.zeros((420, 820, 3), dtype=np.uint8)
            cv2.putText(canvas, "Waiting for /camera/image_raw...", (24, 210),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (180, 220, 255), 2, cv2.LINE_AA)
        else:
            fh, fw = self.latest_frame.shape[:2]
            scale = min(1.0, 1280.0 / fw, 760.0 / fh)
            canvas = cv2.resize(
                self.latest_frame,
                (int(round(fw * scale)), int(round(fh * scale))),
                interpolation=cv2.INTER_AREA,
            )

            def w2d(wx: float, wy: float):
                if self.homography is None:
                    return None
                p = self.homography.arena_to_pixel(wx, wy)
                if p is None:
                    return None
                return (int(round(p[0] * scale)), int(round(p[1] * scale)))

            if self.homography is not None:
                overlay = canvas.copy()
                for x0, x1, y0, y1 in self.keep_out:
                    quad = [w2d(x0, y0), w2d(x1, y0), w2d(x1, y1), w2d(x0, y1)]
                    if all(pt is not None for pt in quad):
                        pts = np.array(quad, dtype=np.int32)
                        cv2.fillPoly(overlay, [pts], (40, 40, 230))
                        cv2.polylines(canvas, [pts], True, (90, 100, 255), 1, cv2.LINE_AA)
                cv2.addWeighted(overlay, 0.30, canvas, 0.70, 0.0, canvas)

                if self.pos is not None:
                    pt = w2d(self.pos[0], self.pos[1])
                    if pt:
                        c, _, _ = self._nearest_wall(self.pos[0], self.pos[1])
                        cv2.circle(canvas, pt, 10, (80, 255, 80), 3)
                        imu_tag = f" IMU={self._imu_hz():.0f}Hz gz={self.imu_gz:+.2f}" if self._imu_live() else ""
                        cv2.putText(canvas, f"NEM ({self.pos[0]:.1f},{self.pos[1]:.1f}) clr={c:.1f}ft{imu_tag}",
                                    (pt[0] + 12, pt[1] - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (80, 255, 80), 2)
                        if self.est_heading is not None:
                            tip = w2d(
                                self.pos[0] + 3.5 * math.cos(self.est_heading),
                                self.pos[1] + 3.5 * math.sin(self.est_heading),
                            )
                            if tip:
                                cv2.arrowedLine(canvas, pt, tip, (0, 255, 255), 3, tipLength=0.3)
                if self.target_pt is not None:
                    tpt = w2d(self.target_pt[0], self.target_pt[1])
                    if tpt:
                        cv2.circle(canvas, tpt, 9, (255, 220, 0), 2)
                        cv2.putText(canvas, "TARGET", (tpt[0] + 10, tpt[1] - 4),
                                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 220, 0), 2)

        cv2.rectangle(canvas, (0, 0), (canvas.shape[1], 36), (15, 15, 15), -1)
        cv2.putText(canvas, self.status_text, (10, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.56, (100, 255, 180), 2, cv2.LINE_AA)
        cv2.imshow(self._window_name, canvas)
        key = cv2.waitKey(1) & 0xFF
        if key in (ord("q"), 27):
            raise RuntimeError("Aborted by user (q/Esc).")

    def _check_alive(self):
        self._spin_drain(0.0)
        now_ros = self._now_ros_s()
        if self.override or (now_ros - self.override_t) > 0.5:
            raise RuntimeError("Aborted: OVERRIDE is active or heartbeat lost.")
        if self.pos is None or self._pos_age_s() > 0.6:
            grace_end = time.monotonic() + self.args.centroid_grace
            neutral = Float32MultiArray(data=[0.0, 0.0, -1.0, 0.0])
            print(f"    [centroid lost] holding neutral, waiting up to {self.args.centroid_grace:.1f}s to recover...", flush=True)
            while time.monotonic() < grace_end:
                self._spin_drain(0.01)
                now_ros = self._now_ros_s()
                if self.override or (now_ros - self.override_t) > 0.5:
                    raise RuntimeError("Aborted: OVERRIDE is active or heartbeat lost.")
                if self.pos is not None and self._pos_age_s() < 0.4:
                    print("    [centroid recovered] resuming.", flush=True)
                    return
                self.pub.publish(neutral)
                self.status_text = f"CENTROID LOST — holding neutral ({max(0.0, grace_end - time.monotonic()):.1f}s grace)"
                self._refresh_display()
                time.sleep(0.01)
            raise RuntimeError(f"Aborted: /nemesis/centroid lost for > {self.args.centroid_grace:.1f}s.")

    def _wait_fresh_centroid(self, max_age_s: float = MAX_SAMPLE_AGE_S, timeout_s: float = 0.25) -> bool:
        """Drain ROS queues and wait briefly until the latest centroid stamp is < max_age_s."""
        deadline = time.monotonic() + timeout_s
        while True:
            self._spin_drain(0.005)
            if self.pos is not None and self._pos_age_s() < max_age_s:
                return True
            if time.monotonic() >= deadline:
                return False
            time.sleep(0.005)

    def _send_neutral(self, secs: float = 0.25):
        msg = Float32MultiArray(data=[0.0, 0.0, -1.0, 0.0])
        end = time.monotonic() + secs
        while time.monotonic() < end:
            self.pub.publish(msg)
            self._spin_drain(0.005)
            self._refresh_display()
            time.sleep(0.01)

    def _wait_for_standstill(
        self,
        *,
        gz_bias: float = 0.0,
        v_still_ft_s: float = DEFAULT_V_STILL_FT_S,
        w_still_rad_s: float = DEFAULT_W_STILL_RAD_S,
        still_hold_s: Optional[float] = None,
        max_wait_s: Optional[float] = None,
    ) -> Tuple[bool, float]:
        """Hold neutral and wait until the robot reaches a real physical standstill:
        centroid speed < v_still_ft_s AND (when IMU is live) |gyro_z| < w_still_rad_s
        held continuously for still_hold_s, up to max_wait_s.
        """
        hold_s = (
            float(still_hold_s)
            if still_hold_s is not None
            else max(0.25, min(0.50, float(getattr(self.args, "settle", DEFAULT_STILL_HOLD_S))))
        )
        timeout_s = float(max_wait_s) if max_wait_s is not None else max(2.0, hold_s * 5.0)
        neutral = Float32MultiArray(data=[0.0, 0.0, -1.0, 0.0])
        t_start = time.monotonic()
        still_since: Optional[float] = None

        while True:
            self._check_alive()
            self.pub.publish(neutral)
            self._spin_drain(0.005)
            self._refresh_display()

            now = time.monotonic()
            v_est = estimate_window_speed_ft_s(self._pos_history, window_s=0.24)
            pos_fresh = self._pos_age_s() < 0.25
            pos_still = pos_fresh and (v_est is not None) and (v_est < v_still_ft_s)
            if self._imu_live(0.25):
                imu_still = abs(self.imu_gz - gz_bias) < w_still_rad_s
            else:
                imu_still = True

            if pos_still and imu_still:
                if still_since is None:
                    still_since = now
                if (now - still_since) >= hold_s:
                    return True, now - t_start
            else:
                still_since = None

            if (now - t_start) >= timeout_s:
                print(
                    f"    [standstill timeout after {now - t_start:.2f}s "
                    f"(v={v_est if v_est is not None else float('nan'):.2f} ft/s, "
                    f"gz={self.imu_gz - gz_bias:+.2f} rad/s)]",
                    flush=True,
                )
                return False, now - t_start
            time.sleep(0.01)

    def _pulse(
        self,
        label: str,
        ch1: float,
        ch2: float,
        dur_s: float,
        stop_wall_ft: float = 3.0,
        cmd_mag: Optional[float] = None,
        gz_bias: float = 0.0,
        use_speed_stop: bool = False,
        brake_decel_ft_s2: float = 15.0,
    ) -> Tuple[float, float, float, Optional[float], PulseTelemetry]:
        """Send (ch1, ch2) on /policy/channels for up to dur_s, stopping early if
        clearance drops below stop_wall_ft (or speed-dependent stop distance) while
        moving toward the wall, then wait for a real physical standstill.
        Returns (dx, dy, dist, cmd_to_vis_s, telemetry).
        """
        self._wait_fresh_centroid()
        self._check_alive()
        x0, y0 = self.pos
        c0, _, _ = self._nearest_wall(x0, y0)
        t0_mono = time.monotonic()
        t_end = t0_mono + dur_s
        t0_stamp = self.pos_t if self.pos_t > 0.0 else self._now_ros_s()
        cmd_to_vis_s: Optional[float] = None
        eff_cmd = cmd_mag if cmd_mag is not None else max(abs(ch1), abs(ch2))
        tel = PulseTelemetry(label=label, cmd_mag=eff_cmd, dur_s=dur_s)
        tel.pos_samples.append((t0_stamp, x0, y0))
        self._active_tel = tel

        msg = Float32MultiArray(data=[float(max(-1.0, min(1.0, ch1))), float(max(-1.0, min(1.0, ch2))), -1.0, 0.0])
        self.status_text = f"{label}: CH1={ch1:+.2f} CH2={ch2:+.2f}"

        try:
            while time.monotonic() < t_end:
                self._check_alive()
                x, y = self.pos
                c, _, _ = self._nearest_wall(x, y)
                eff_stop_ft = stop_wall_ft
                if use_speed_stop:
                    v_live = estimate_window_speed_ft_s(self._pos_history, window_s=0.16) or 0.0
                    eff_stop_ft = compute_patrol_stop_dist(
                        v_live,
                        base_margin_ft=stop_wall_ft,
                        brake_decel_ft_s2=brake_decel_ft_s2,
                    )
                if c < eff_stop_ft and c < c0 - 0.15:
                    print(
                        f"    [wall stop] {label}: clearance dropped to {c:.2f} ft "
                        f"(< {eff_stop_ft:.2f} ft) -> braking early",
                        flush=True,
                    )
                    break
                if cmd_to_vis_s is None and math.hypot(x - x0, y - y0) > 0.20:
                    cmd_to_vis_s = max(0.0, self.pos_t - t0_stamp)
                self.pub.publish(msg)
                self._spin_drain(0.005)
                self._refresh_display()
                time.sleep(0.01)
        finally:
            tel.dur_s = max(1e-3, time.monotonic() - t0_mono)
            self._active_tel = None

        self._wait_for_standstill(gz_bias=gz_bias)
        self._wait_fresh_centroid()
        self._check_alive()
        x1, y1 = self.pos
        dx, dy = x1 - x0, y1 - y0
        dist = math.hypot(dx, dy)
        return dx, dy, dist, cmd_to_vis_s, tel

    def _safe_waypoints(self, min_clearance_ft: float = 4.0) -> List[Tuple[float, float]]:
        """Generate a safe patrol loop sized to the actual floor from arena_homography.json."""
        w = self.arena_width_ft
        h = self.arena_height_ft
        step = max(2.0, min(4.0, min(w, h) / 10.0))
        margin = max(2.0, min(6.0, 0.15 * min(w, h)))
        pts: List[Tuple[float, float]] = []
        gx = margin
        while gx <= w - margin + 1e-6:
            gy = margin
            while gy <= h - margin + 1e-6:
                c, _, _ = self._nearest_wall(gx, gy)
                if c >= min_clearance_ft:
                    pts.append((float(gx), float(gy)))
                gy += step
            gx += step
        if not pts:
            return [(0.5 * w, 0.5 * h)]
        cx = sum(p[0] for p in pts) / len(pts)
        cy = sum(p[1] for p in pts) / len(pts)
        loop: List[Tuple[float, float]] = []
        for s in range(6):
            a0 = -math.pi + s * (2.0 * math.pi / 6)
            a1 = a0 + (2.0 * math.pi / 6)
            in_sec = [p for p in pts if a0 <= math.atan2(p[1] - cy, p[0] - cx) < a1]
            if in_sec:
                loop.append(max(in_sec, key=lambda p: math.hypot(p[0] - cx, p[1] - cy)))
        return loop or [(cx, cy)]

    def run(self):
        # Allow brief DDS graph discovery before single-publisher guard
        t_disc = time.monotonic() + 0.15
        while time.monotonic() < t_disc:
            self._spin_drain(0.02)
        # Single-publisher guard BEFORE touching the robot
        self.check_single_publisher("/policy/channels")

        facing_str = f"{math.degrees(self.facing_rad):+.1f}deg" if self.facing_rad is not None else "unset"
        print(
            f"\n=== Nemesis YOLO (+ Optional IMU) Self-Calibrate & Wall-Safe Drive "
            f"(delay={self.args.delay:.0f}s, probe_thr={self.args.throttle:.2f}, max_speed={self.args.max_speed:.2f}, "
            f"floor={self.arena_width_ft:.1f}x{self.arena_height_ft:.1f}ft, walls={len(self.keep_out)} boxes, "
            f"facing={facing_str}, imu={'auto' if self.use_imu else 'disabled'}) ===",
            flush=True,
        )
        if self.existing_cal_loaded:
            print(
                f"  [existing mixer] Found {TREAD_CAL_PATH.name} "
                f"(fwd={self.existing_fwd_vec}, turn={self.existing_turn_vec}) — "
                "will compose newly probed vectors with it (pass --assume-raw if sim2real.py has none loaded).",
                flush=True,
            )
        print("Waiting for /nemesis/centroid and OVERRIDE=OFF...", flush=True)

        while True:
            self._spin_drain(0.02)
            self._refresh_display()
            now_ros = self._now_ros_s()
            has_pos = self.pos is not None and self._pos_age_s() < 0.5
            has_auto = (not self.override) and (now_ros - self.override_t) < 0.5
            imu_str = f"OK ({self._imu_hz():.0f}Hz)" if self._imu_live() else ("off" if not self.use_imu else "none")
            self.status_text = (
                f"Waiting: centroid={'OK' if has_pos else '--'} | IMU={imu_str} | "
                f"OVERRIDE={'OFF' if has_auto else 'ON'}"
            )
            if has_pos and has_auto:
                break

        # Re-check single publisher after waiting and reset active freshness counters
        # now that startup queue backlog has been flushed
        self.check_single_publisher("/policy/channels")
        self.max_pos_age_s = self._pos_age_s()
        self.max_imu_age_s = self._imu_age_s() if self._imu_live(1.0) else 0.0

        # 0. Countdown to flip the physical Zorro trainer switch (also captures still IMU baseline)
        if self.args.delay > 0:
            t_wait = time.monotonic() + self.args.delay
            last_sec = None
            while True:
                rem = t_wait - time.monotonic()
                if rem <= 0:
                    break
                self._check_alive()
                self.pub.publish(Float32MultiArray(data=[0.0, 0.0, -1.0, 0.0]))
                self._spin_drain(0.005)
                self._record_still_imu_sample()
                sec = math.ceil(rem)
                self.status_text = f"FLIP ZORRO TRAINER SWITCH — starting in {sec}s (q or OVERRIDE to abort)"
                self._refresh_display()
                if sec != last_sec:
                    print(f"  Starting in {sec}...", flush=True)
                    last_sec = sec
                time.sleep(0.01)

        imu_active = self._imu_live(1.5)
        gz_bias, ax_bias, ay_bias, az_still = self._imu_biases()
        if imu_active:
            az_note = f", accel_z={az_still:+.2f} m/s^2" if az_still is not None else ""
            print(
                f">>> /nemesis/imu LIVE ({self._imu_hz():.1f} Hz | gyro_z bias={gz_bias:+.4f} rad/s{az_note}) "
                "— measuring IMU-fused dynamics & gyro_sign!",
                flush=True,
            )
        else:
            print(">>> No /nemesis/imu detected — running in pure YOLO camera-only mode.", flush=True)

        # Ensure robot is physically stationary before first basis probe
        self._wait_for_standstill(gz_bias=gz_bias)

        # 1. Probe all 4 basis vectors (2 orthogonal pairs) to find STRAIGHT vs ROTATE
        print("\n1/3 Finding straight vs rotate channels (4 short probes, works for Tank OR Arcade)...", flush=True)
        thr = self.args.throttle
        probe_results = []
        probe_tels: Dict[str, PulseTelemetry] = {}
        latencies = []
        for name, fv, tv, mode in BASIS_PROBES:
            dx, dy, dist, lat, tel = self._pulse(
                name, fv[0] * thr, fv[1] * thr, self.args.pulse,
                stop_wall_ft=3.5, cmd_mag=thr, gz_bias=gz_bias,
            )
            print(f"  {name:16s} -> disp=({dx:+.2f}, {dy:+.2f}) ft | dist={dist:.2f} ft", flush=True)
            probe_results.append((name, fv, tv, mode, dx, dy, dist))
            probe_tels[name] = tel
            if lat is not None and dist > 0.4:
                latencies.append(lat)
            # Always run the equal-and-opposite return pulse (including spin probes!) so the
            # robot returns to BOTH its starting position AND its starting --facing heading.
            self._pulse(
                f"return {name}", -fv[0] * thr, -fv[1] * thr, self.args.pulse,
                stop_wall_ft=3.5, cmd_mag=thr, gz_bias=gz_bias,
            )

        picked = pick_basis(probe_results)
        fwd_cmd = picked["fwd_vec"]
        turn_cmd = picked["turn_vec"]
        print(
            f"\n>>> Orthogonal pair winner: {picked['mode'].upper()} via {picked['probe_name']} "
            f"(straight={picked['dist']:.2f} ft vs partner {picked['partner_name']}={picked['partner_dist']:.2f} ft | "
            f"contrast={picked['contrast_ratio']:.2f}x, pair_margin={picked['pair_margin']:.2f}x)\n"
            f"    probed fwd_cmd={fwd_cmd}, turn_cmd={turn_cmd}",
            flush=True,
        )

        if not picked["valid"]:
            print("\n!!! REFUSING TO SAVE tread_calibration.json (basis check failed) !!!", flush=True)
            for reason in picked["refusal_reasons"]:
                print(f"  - {reason}", flush=True)
            print("No files were written. Reposition robot in open floor / check throttle and retry.", flush=True)
            return

        # Apply --facing to ground +fwd_cmd polarity unambiguously to physical robot front
        fwd_cmd, dx_fwd, dy_fwd, facing_flipped, facing_dot = apply_facing(
            fwd_cmd, picked["dx"], picked["dy"], self.facing_rad
        )
        if self.facing_rad is not None:
            if facing_flipped:
                print(
                    f"    [--facing {math.degrees(self.facing_rad):+.1f} deg] "
                    f"Flipped fwd_cmd -> {fwd_cmd} (measured dot={facing_dot:+.2f} ft < 0)",
                    flush=True,
                )
            else:
                print(
                    f"    [--facing {math.degrees(self.facing_rad):+.1f} deg] "
                    f"Confirmed fwd_cmd={fwd_cmd} (measured dot={facing_dot:+.2f} ft >= 0)",
                    flush=True,
                )

        # Collect linear dynamics across straight probes & steps
        linear_metrics = []
        if picked["probe_name"] in probe_tels:
            linear_metrics.append(analyze_linear_pulse(probe_tels[picked["probe_name"]], ax_bias, ay_bias))

        # Pre-compute effective raw-PPM scaling from any already-loaded mixer so Step 1/Rotate/Step 2
        # deliver consistent physical motion even when a mismatched mixer is currently loaded.
        _, _, _, pre_scale_fwd, pre_scale_turn = compose_mixer(
            self.existing_fwd_vec,
            self.existing_turn_vec,
            fwd_cmd,
            turn_cmd,
        )
        step_thr = min(0.85, thr / max(pre_scale_fwd, 0.25))

        # 2. Rotate -> Step -> Check YOLO heading (+ IMU dynamics & gyro_sign!)
        print("\n2/3 Rotate -> Step -> Check YOLO heading (+ live IMU dynamics) to learn turn sign, rate & speed...", flush=True)
        dx1, dy1, d1, _, tel_s1 = self._pulse(
            "STEP 1 (straight)", fwd_cmd[0] * step_thr, fwd_cmd[1] * step_thr, 0.50,
            stop_wall_ft=4.0, cmd_mag=step_thr, gz_bias=gz_bias,
        )
        if d1 < MIN_STEP_DIST_FT:
            dx1, dy1, d1, _, tel_s1 = self._pulse(
                "STEP 1 (reverse)", -fwd_cmd[0] * step_thr, -fwd_cmd[1] * step_thr, 0.50,
                stop_wall_ft=4.0, cmd_mag=step_thr, gz_bias=gz_bias,
            )
            dx1, dy1 = -dx1, -dy1
        linear_metrics.append(analyze_linear_pulse(tel_s1, ax_bias, ay_bias))
        h1 = math.atan2(dy1, dx1)
        self.est_heading = h1
        print(f"    Heading 1: {math.degrees(h1):+.1f} deg (moved {d1:.2f} ft)", flush=True)

        rot_dur = 0.45
        rot_cmd = min(0.85, 0.45 / max(pre_scale_turn, 0.25))
        imu_yaw_before_rot = self.imu_yaw if (self._imu_live(0.3) and math.isfinite(self.imu_yaw)) else None
        _, _, _, _, tel_rot = self._pulse(
            "ROTATE TEST", turn_cmd[0] * rot_cmd, turn_cmd[1] * rot_cmd, rot_dur,
            stop_wall_ft=2.0, cmd_mag=rot_cmd, gz_bias=gz_bias,
        )
        rot_imu = analyze_rotation_pulse(tel_rot, gz_bias=gz_bias)
        imu_dyaw_total = rot_imu["imu_dyaw_raw_rad"]
        if imu_yaw_before_rot is not None and self._imu_live(0.3) and math.isfinite(self.imu_yaw):
            dy_settled = _wrap(self.imu_yaw - imu_yaw_before_rot)
            if imu_dyaw_total is None or abs(dy_settled) > abs(imu_dyaw_total):
                imu_dyaw_total = dy_settled

        dx2, dy2, d2, _, tel_s2 = self._pulse(
            "STEP 2 (after rotate)", fwd_cmd[0] * step_thr, fwd_cmd[1] * step_thr, 0.50,
            stop_wall_ft=4.0, cmd_mag=step_thr, gz_bias=gz_bias,
        )
        if d2 < MIN_STEP_DIST_FT:
            dx2, dy2, d2, _, tel_s2 = self._pulse(
                "STEP 2 (reverse)", -fwd_cmd[0] * step_thr, -fwd_cmd[1] * step_thr, 0.50,
                stop_wall_ft=4.0, cmd_mag=step_thr, gz_bias=gz_bias,
            )
            dx2, dy2 = -dx2, -dy2
        linear_metrics.append(analyze_linear_pulse(tel_s2, ax_bias, ay_bias))
        h2 = math.atan2(dy2, dx2)
        self.est_heading = h2
        dh_raw = _wrap(h2 - h1)
        print(f"    Heading 2: {math.degrees(h2):+.1f} deg (YOLO delta = {math.degrees(dh_raw):+.1f} deg)", flush=True)

        # Pre-save safety gate: refuse to save on weak rotation (< 20 deg) or thin margin
        imu_dyaw_raw = imu_dyaw_total
        pre_ok, pre_reasons = validate_calibration_pre_save(
            picked,
            dh_raw,
            d1_ft=d1,
            d2_ft=d2,
            imu_dyaw_raw_rad=imu_dyaw_raw,
        )
        if not pre_ok:
            print("\n!!! REFUSING TO SAVE tread_calibration.json (pre-save safety check failed) !!!", flush=True)
            for reason in pre_reasons:
                print(f"  - {reason}", flush=True)
            print("No files were written. Increase --throttle or check motor/receiver output and retry.", flush=True)
            return

        # Determine gyro_sign by comparing ground-truth YOLO dh_raw vs raw IMU dyaw during ROTATE TEST
        gyro_sign: Optional[float] = None
        gyro_sign_verified = False
        if imu_dyaw_raw is not None and abs(dh_raw) > 0.12 and abs(imu_dyaw_raw) > 0.10:
            gyro_sign = 1.0 if (dh_raw * imu_dyaw_raw > 0.0) else -1.0
            gyro_sign_verified = True
            self.gyro_sign = gyro_sign
            print(
                f"    IMU ROTATE delta={math.degrees(imu_dyaw_raw):+.1f} deg vs YOLO={math.degrees(dh_raw):+.1f} deg "
                f"-> gyro_sign = {gyro_sign:+.1f}",
                flush=True,
            )
        elif az_still is not None and abs(az_still) > 5.0:
            gyro_sign = -1.0 if az_still < -5.0 else 1.0
            self.gyro_sign = gyro_sign
            print(
                f"    IMU gravity hint (accel_z={az_still:+.2f} m/s^2) -> preliminary gyro_sign = {gyro_sign:+.1f}",
                flush=True,
            )

        # If dh_raw < 0, +turn_cmd rotated CW -> flip turn_cmd so +turn_cmd ALWAYS rotates CCW (left)
        dh = dh_raw
        if dh < 0:
            turn_cmd = (_clean_zero(-turn_cmd[0]), _clean_zero(-turn_cmd[1]))
            dh = -dh
            print(f"    Flipped turn_cmd -> {turn_cmd} so +turn = CCW (left)", flush=True)

        # Compose newly probed residual vectors with any already-loaded sim2real.py mixer
        fwd_save, turn_save, mode_save, scale_fwd, scale_turn = compose_mixer(
            self.existing_fwd_vec,
            self.existing_turn_vec,
            fwd_cmd,
            turn_cmd,
        )
        if self.existing_cal_loaded:
            print(
                f"    Composed with loaded mixer -> final raw PPM mixer: mode={mode_save.upper()}, "
                f"fwd_vec={fwd_save}, turn_vec={turn_save} (scale_fwd={scale_fwd:.2f}, scale_turn={scale_turn:.2f})",
                flush=True,
            )

        # YOLO-only and IMU-fused turn rate at full raw PPM command (rad/s)
        eff_rot_ppm = max(0.05, rot_cmd * scale_turn)
        yolo_turn_rate_rps = max(1.0, min(10.0, (abs(dh) / max(tel_rot.dur_s, 0.1)) / eff_rot_ppm))
        imu_turn_rate_rps = (
            rot_imu["imu_turn_rate_full_rps"] / max(scale_turn, 0.05)
            if rot_imu["imu_turn_rate_full_rps"] is not None
            else None
        )
        if imu_turn_rate_rps is not None and 0.5 <= imu_turn_rate_rps <= 15.0:
            turn_rate_rps = max(1.0, min(12.0, 0.70 * imu_turn_rate_rps + 0.30 * yolo_turn_rate_rps))
        else:
            turn_rate_rps = yolo_turn_rate_rps

        # Aggregate linear speed, max speed, linear acceleration, angular acceleration
        obs_speeds = [m["peak_speed_ft_s"] for m in linear_metrics if m["peak_speed_ft_s"] is not None]
        est_vmaxs = [
            m["est_max_speed_ft_s"] / max(scale_fwd, 0.05)
            for m in linear_metrics
            if m["est_max_speed_ft_s"] is not None
        ]
        peak_accs = [m["peak_accel_ft_s2"] for m in linear_metrics if m["peak_accel_ft_s2"] is not None]

        linear_speed_ft_s = max(obs_speeds) if obs_speeds else None
        max_speed_ft_s = _median(est_vmaxs) if est_vmaxs else None
        peak_accel_ft_s2 = max(peak_accs) if peak_accs else None
        angular_accel_rad_s2 = rot_imu["angular_accel_full_rad_s2"] or rot_imu["angular_accel_rad_s2"]
        if angular_accel_rad_s2 is not None and scale_turn > 0.05:
            angular_accel_rad_s2 = angular_accel_rad_s2 / scale_turn

        latency_s = round(sum(latencies) / len(latencies), 3) if latencies else None
        imu_used = bool(imu_active or len(tel_rot.imu_samples) >= 3)

        def _build_dynamics(extra_linear: Optional[List[dict]] = None, extra_rot: Optional[List[dict]] = None) -> dict:
            all_lin = linear_metrics + (extra_linear or [])
            all_rot = ([rot_imu] if rot_imu["n_samples"] and rot_imu["n_samples"] >= 3 else []) + (extra_rot or [])
            os_v = [m["peak_speed_ft_s"] for m in all_lin if m["peak_speed_ft_s"] is not None]
            em_v = [
                m["est_max_speed_ft_s"] / max(scale_fwd, 0.05)
                for m in all_lin
                if m["est_max_speed_ft_s"] is not None
            ]
            ia_v = [m["imu_accel_ft_s2"] for m in all_lin if m["imu_accel_ft_s2"] is not None]
            ca_v = [m["cam_accel_ft_s2"] for m in all_lin if m["cam_accel_ft_s2"] is not None]
            pa_v = [m["peak_accel_ft_s2"] for m in all_lin if m["peak_accel_ft_s2"] is not None]
            aa_v = [
                r["angular_accel_full_rad_s2"] / max(scale_turn, 0.05)
                for r in all_rot
                if r.get("angular_accel_full_rad_s2") is not None
            ]
            ir_v = [
                r["imu_turn_rate_full_rps"] / max(scale_turn, 0.05)
                for r in all_rot
                if r.get("imu_turn_rate_full_rps") is not None
            ]

            lin_spd = max(os_v) if os_v else linear_speed_ft_s
            vmax = _median(em_v) if em_v else max_speed_ft_s
            pacc = max(pa_v) if pa_v else peak_accel_ft_s2
            ang_a = _median(aa_v) if aa_v else angular_accel_rad_s2
            imu_tr = _median(ir_v) if ir_v else imu_turn_rate_rps
            return {
                "imu_used": imu_used,
                "imu_hz": round(self._imu_hz(), 1) if imu_used else 0.0,
                "gyro_bias_rps": round(gz_bias, 5) if imu_used else None,
                "accel_z_mps2": round(az_still, 3) if az_still is not None else None,
                "gyro_sign": gyro_sign,
                "gyro_sign_verified": gyro_sign_verified,
                "yolo_turn_rate_rps": round(yolo_turn_rate_rps, 3),
                "imu_turn_rate_rps": round(imu_tr, 3) if imu_tr is not None else None,
                "turn_rate_fused_rps": round(turn_rate_rps, 3),
                "turn_rate_fused_deg_s": round(math.degrees(turn_rate_rps), 1),
                "linear_speed_ft_s": round(lin_spd, 3) if lin_spd is not None else None,
                "max_speed_ft_s": round(vmax, 3) if vmax is not None else None,
                "max_speed_m_s": round(vmax * FT_TO_M, 3) if vmax is not None else None,
                "peak_accel_ft_s2": round(pacc, 2) if pacc is not None else None,
                "peak_accel_g": round(pacc / G_FTS2, 3) if pacc is not None else None,
                "peak_accel_imu_ft_s2": round(max(ia_v), 2) if ia_v else None,
                "peak_accel_cam_ft_s2": round(max(ca_v), 2) if ca_v else None,
                "angular_accel_rad_s2": round(ang_a, 2) if ang_a is not None else None,
                "angular_accel_deg_s2": round(math.degrees(ang_a), 1) if ang_a is not None else None,
                "latency_s": latency_s,
                "max_pos_age_ms": round(self.max_pos_age_s * 1000.0, 1),
                "max_imu_age_ms": round(self.max_imu_age_s * 1000.0, 1) if imu_used else None,
                "measured_at_utc": datetime.now(timezone.utc).isoformat(),
            }

        def _print_summary(dyn: dict, heading_title: str = "Calibration Complete"):
            f = lambda v, fmt=".2f", na="n/a": na if v is None else format(v, fmt)
            print(
                f"\n==================== {heading_title} ====================\n"
                f"  Mixer mode        : {mode_save.upper()}  (fwd_vec={fwd_save}, turn_vec={turn_save} [+ = CCW])\n"
                f"  IMU status        : {'LIVE @ ' + f(dyn['imu_hz'], '.1f') + ' Hz' if dyn['imu_used'] else 'not detected (YOLO-only)'}\n"
                f"  Turn rate (fused) : {turn_rate_rps:.2f} rad/s  ({math.degrees(turn_rate_rps):.1f} deg/s)  "
                f"[YOLO={f(dyn['yolo_turn_rate_rps'])} rad/s, IMU={f(dyn['imu_turn_rate_rps'])} rad/s]\n"
                f"  Linear speed      : peak observed {f(dyn['linear_speed_ft_s'])} ft/s  |  "
                f"est. max speed {f(dyn['max_speed_ft_s'])} ft/s ({f(dyn['max_speed_m_s'])} m/s)\n"
                f"  Peak acceleration : {f(dyn['peak_accel_ft_s2'])} ft/s^2  ({f(dyn['peak_accel_g'])} g)  "
                f"[IMU={f(dyn['peak_accel_imu_ft_s2'])}, cam={f(dyn['peak_accel_cam_ft_s2'])} ft/s^2]\n"
                f"  Angular accel     : {f(dyn['angular_accel_rad_s2'])} rad/s^2  ({f(dyn['angular_accel_deg_s2'], '.1f')} deg/s^2)\n"
                f"  gyro_sign         : {f(dyn['gyro_sign'], '+.1f')}  "
                f"({'verified vs YOLO' if dyn['gyro_sign_verified'] else 'unverified/no IMU'})\n"
                f"  latency_s         : {latency_s} (logged only; saw_policy.yaml untouched)\n"
                f"  Max stamp age     : pos={f(dyn['max_pos_age_ms'], '.1f')} ms | imu={f(dyn['max_imu_age_ms'], '.1f')} ms\n"
                f"==============================================================",
                flush=True,
            )

        dynamics = _build_dynamics()
        _print_summary(dynamics, "Calibration Complete")

        if not self.args.dry_run:
            save_calibration(mode_save, fwd_save, turn_save, turn_rate_rps, latency_s, dynamics=dynamics)

        # 3. Wall-safe Rotate -> Drive Straight -> Check Wall patrol!
        if self.args.no_drive_test:
            return

        # Re-verify single-publisher guard before patrol
        self.check_single_publisher("/policy/channels")

        spd_cmd = max(0.25, min(1.0, self.args.max_speed))
        est_vmax = max_speed_ft_s if (max_speed_ft_s is not None and 2.0 <= max_speed_ft_s <= 40.0) else 16.0
        est_patrol_speed = spd_cmd * est_vmax * scale_fwd
        brake_decel = (
            max(10.0, min(30.0, 0.7 * peak_accel_ft_s2))
            if (peak_accel_ft_s2 is not None and math.isfinite(peak_accel_ft_s2))
            else 15.0
        )
        patrol_stop_ft = compute_patrol_stop_dist(
            est_patrol_speed,
            base_margin_ft=3.5,
            brake_decel_ft_s2=brake_decel,
        )
        patrol_avoid_ft = max(4.5, patrol_stop_ft + 0.5)
        waypoints = self._safe_waypoints(min_clearance_ft=max(3.5, min(5.0, patrol_stop_ft)))
        wp_idx = 0
        t_end = time.monotonic() + self.args.drive_secs
        patrol_linear: List[dict] = []
        patrol_rot: List[dict] = []
        print(
            f"\n3/3 Starting wall-safe Rotate->Step patrol ({self.args.drive_secs:.0f}s, "
            f"speed={spd_cmd:.2f}, est_v={est_patrol_speed:.1f} ft/s, stop_dist={patrol_stop_ft:.2f} ft, "
            f"floor={self.arena_width_ft:.1f}x{self.arena_height_ft:.1f} ft)...",
            flush=True,
        )

        # Note: during patrol in this session, sim2real.py still runs with the previous mixer,
        # so patrol commands use (fwd_cmd, turn_cmd) in active /policy/channels space!
        live_turn_rate_rps = max(0.5, turn_rate_rps * scale_turn)
        while time.monotonic() < t_end:
            self._check_alive()
            x, y = self.pos
            c, nx, ny = self._nearest_wall(x, y)

            if c < patrol_avoid_ft:
                tx, ty = x + nx * 8.0, y + ny * 8.0
                hx, hy = math.cos(self.est_heading), math.sin(self.est_heading)
                if c < max(3.5, patrol_stop_ft - 0.5) and (hx * nx + hy * ny) < 0.0:
                    print(f"  [wall close {c:.1f}ft < {patrol_stop_ft:.1f}ft] backing away...", flush=True)
                    self._pulse(
                        "BACK AWAY", -fwd_cmd[0] * spd_cmd, -fwd_cmd[1] * spd_cmd, 0.45,
                        stop_wall_ft=1.5, cmd_mag=spd_cmd, gz_bias=gz_bias,
                    )
                    continue
            else:
                tx, ty = waypoints[wp_idx]
                if math.hypot(tx - x, ty - y) < 4.0:
                    wp_idx = (wp_idx + 1) % len(waypoints)
                    tx, ty = waypoints[wp_idx]
            self.target_pt = (tx, ty)

            des_hdg = math.atan2(ty - y, tx - x)
            err = _wrap(des_hdg - self.est_heading)

            if abs(err) > math.radians(20.0):
                turn_sign = 1.0 if err > 0 else -1.0
                rot_t = max(0.12, min(0.70, abs(err) / (live_turn_rate_rps * 0.50)))
                _, _, _, _, tel_p_rot = self._pulse(
                    f"ROTATE {math.degrees(err):+.0f}deg",
                    turn_cmd[0] * turn_sign * 0.50,
                    turn_cmd[1] * turn_sign * 0.50,
                    rot_t,
                    stop_wall_ft=2.0,
                    cmd_mag=0.50,
                    gz_bias=gz_bias,
                )
                r_info = analyze_rotation_pulse(tel_p_rot, gz_bias=gz_bias)
                if r_info["imu_dyaw_raw_rad"] is not None and gyro_sign is not None:
                    patrol_rot.append(r_info)
                    self.est_heading = _wrap(self.est_heading + gyro_sign * r_info["imu_dyaw_raw_rad"])
                else:
                    self.est_heading = _wrap(self.est_heading + err)

            dx, dy, dist, _, tel_p_lin = self._pulse(
                f"DRIVE -> ({tx:.0f},{ty:.0f})",
                fwd_cmd[0] * spd_cmd,
                fwd_cmd[1] * spd_cmd,
                0.70,
                stop_wall_ft=patrol_stop_ft,
                cmd_mag=spd_cmd,
                gz_bias=gz_bias,
                use_speed_stop=True,
                brake_decel_ft_s2=brake_decel,
            )
            if dist > 0.45:
                patrol_linear.append(analyze_linear_pulse(tel_p_lin, ax_bias, ay_bias))
                new_hdg = math.atan2(dy, dx)
                self.est_heading = new_hdg
                print(
                    f"  step moved {dist:.2f}ft -> true heading={math.degrees(new_hdg):+.0f}deg "
                    f"(pos={self.pos[0]:.1f},{self.pos[1]:.1f})",
                    flush=True,
                )

        self.target_pt = None
        self._send_neutral(0.25)

        if patrol_linear or patrol_rot:
            refined = _build_dynamics(extra_linear=patrol_linear, extra_rot=patrol_rot)
            if refined.get("imu_turn_rate_rps") is not None:
                turn_rate_rps = max(1.0, min(12.0, 0.70 * refined["imu_turn_rate_rps"] + 0.30 * yolo_turn_rate_rps))
                refined["turn_rate_fused_rps"] = round(turn_rate_rps, 3)
                refined["turn_rate_fused_deg_s"] = round(math.degrees(turn_rate_rps), 1)
            _print_summary(refined, "Refined Post-Patrol Dynamics")
            if not self.args.dry_run:
                save_calibration(mode_save, fwd_save, turn_save, turn_rate_rps, latency_s, dynamics=refined)

        print("Patrol complete!", flush=True)


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description="Wall-safe YOLO (+ optional IMU) self-calibration & patrol.")
    parser.add_argument("--throttle", type=float, default=0.40, help="Calibration probe throttle (default: 0.40)")
    parser.add_argument("--pulse", type=float, default=0.50, help="Calibration probe duration (default: 0.50s)")
    parser.add_argument("--settle", type=float, default=DEFAULT_STILL_HOLD_S,
                        help="Continuous standstill hold time between pulses (default: 0.30s)")
    parser.add_argument("--delay", type=float, default=5.0,
                        help="Countdown (s) after OVERRIDE=OFF to flip Zorro switch (default: 5.0)")
    parser.add_argument("--centroid-grace", type=float, default=2.5,
                        help="Recovery grace period (s) holding neutral if centroid drops out (default: 2.5)")
    parser.add_argument("--facing", type=str, default=None,
                        help="Physical direction the robot front is facing (degrees CCW from +x, or E/+x/right, N/+y/top, W/-x/left, S/-y/bottom)")
    parser.add_argument("--assume-raw", action="store_true",
                        help="Assume sim2real.py has NO calibration loaded (ignore existing tread_calibration.json when composing)")
    parser.add_argument("--max-speed", type=float, default=0.50, help="Patrol drive speed (default: 0.50 = half speed)")
    parser.add_argument("--drive-secs", type=float, default=25.0, help="Patrol duration after calibration (default: 25s)")
    parser.add_argument("--no-imu", action="store_true", help="Ignore /nemesis/imu and run pure YOLO camera-only mode")
    parser.add_argument("--no-drive-test", action="store_true", help="Stop after calibration without patrolling")
    parser.add_argument("--no-display", action="store_true", help="Disable live camera overlay window")
    parser.add_argument("--dry-run", action="store_true", help="Do not write tread_calibration.json")
    return parser.parse_args(argv)


def main():
    args = parse_args()
    rclpy.init()
    node = SelfCalibrator(args)
    try:
        node.run()
    except (KeyboardInterrupt, RuntimeError) as exc:
        print(f"\nStopped: {exc}", flush=True)
    finally:
        try:
            node._send_neutral(0.25)
        except Exception:
            pass
        if node._show_window:
            cv2.destroyAllWindows()
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()
