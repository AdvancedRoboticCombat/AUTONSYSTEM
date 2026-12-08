#!/usr/bin/env python3
"""
Solo RL & simple-policy floor test runner (no physical enemy robot required).

Supports two controller modes against a virtual target published by
SIM2REAL/phantom_opponent.py:
  --mode simple  Dead-simple proportional heading+distance pursuit controller
                 (zero NN; verifies camera homography, y_down, IMU/gyro sign,
                 HeadingEstimator, and left/right tread signs before RL).
  --mode rl      Runs the real ROS 2 saw_policy_node (default checkpoint:
                 ppo_models/saw_v11_run1/SAW_latest.pt from saw_policy.yaml)
                 against the virtual target with weapon output locked off and
                 SafetyShield max_throttle / max_turn safely capped.

On the live robot, both modes publish on /policy/channels so channel_mux remains
the sole arbiter of /control/channels (enforcing manual override & watchdogs).
Add --dry to run completely off-robot using SIM2REAL/fake_robot.py (and
channel_mux in --mode rl) on an isolated ROS_DOMAIN_ID.

Examples:
    scripts/rl_test.sh --dry --mode simple --pattern static --seconds 8
    scripts/rl_test.sh --dry --mode rl --pattern orbit --seconds 10
    scripts/rl_test.sh --mode simple --floor 20x20 --drive-scale 0.25 --pattern static
    scripts/rl_test.sh --mode rl --floor 20x20 --drive-scale 0.30 --pattern waypoints
"""
import argparse
import json
import math
import os
import signal
import subprocess
import sys
import time
from collections import deque
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts"))
from test_exports import queue_files
AUTON_DIR = ROOT / "auton_training"
SIM2REAL_DIR = ROOT / "SIM2REAL"
DEFAULT_PARAMS = ROOT / "nemesis_policy_engine" / "config" / "saw_policy.yaml"
DEFAULT_CKPT_REL = "ppo_models/saw_v11_run1/SAW_latest.pt"

for _p in (str(AUTON_DIR), str(SIM2REAL_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import rclpy
from geometry_msgs.msg import PointStamped
from rclpy.executors import SingleThreadedExecutor
from rclpy.node import Node
from rclpy.time import Time
from sensor_msgs.msg import Imu
from std_msgs.msg import Bool, Float32MultiArray, String

from config import CTRL_DT, YAW_RATE_MAX
from deploy import Arena, HeadingEstimator
from phantom_opponent import build_plan, default_margin, describe_plan, parse_floor, place_from_plan


def _wrap(a: float) -> float:
    return (a + math.pi) % (2.0 * math.pi) - math.pi


def _clamp(v: float, lo: float, hi: float) -> float:
    return max(lo, min(hi, v))


def _resolve_checkpoint(params_path: Path, override: str) -> Path:
    ckpt = override.strip() if override else ""
    if not ckpt and params_path.is_file():
        try:
            raw = yaml.safe_load(params_path.read_text()) or {}
            ckpt = str(raw.get("/**", {}).get("ros__parameters", {}).get("checkpoint") or "").strip()
        except Exception:
            ckpt = ""
    if not ckpt:
        ckpt = DEFAULT_CKPT_REL
    p = Path(ckpt)
    return p if p.is_absolute() else (AUTON_DIR / p)


class SimplePursuitNode(Node):
    """Dead-simple proportional pursuit controller (zero NN).

    Uses the exact same Arena, HeadingEstimator, tread mixer, IMU sanity guards,
    override silence, and stale-sensor stop logic as saw_policy_node so passing
    a floor test here confirms all drive/IMU/camera signs before running RL.
    """

    def __init__(
        self,
        arena: Arena,
        pub_topic: str = "/policy/channels",
        drive_scale: float = 0.3,
        half_track_ft: float = 1.48,
        v_max_ft: float = 15.5,
        gyro_sign: float = 1.0,
        yaw_source: str = "orientation",
        initial_heading: str = "opponent",
        kp_turn: float = 1.2,
        kp_dist: float = 0.25,
        stop_dist_ft: float = 2.5,
        stale_s: float = 1.0,
        opp_stale_s: float = 2.0,
    ):
        super().__init__("rl_solo_simple_controller")
        self.arena = arena
        self.pub_topic = pub_topic
        self.drive_scale = _clamp(float(drive_scale), 0.0, 1.0)
        self.tread_k = min(1.0, float(half_track_ft) * YAW_RATE_MAX / max(float(v_max_ft), 1.0))
        self.gyro_sign = float(gyro_sign)
        self.yaw_source = str(yaw_source)
        self.initial_heading = str(initial_heading)
        self.kp_turn = float(kp_turn)
        self.kp_dist = float(kp_dist)
        self.stop_dist_ft = max(0.0, float(stop_dist_ft))
        self.stale_s = float(stale_s)
        self.opp_stale_s = float(opp_stale_s)

        self.heading = HeadingEstimator(lag_s=0.08)
        self._own = None
        self._opp = None
        self._own_t = None
        self._opp_t = None
        self._own_new = False
        self._gyro = 0.0
        self._imu_t = None
        self._imu_stamp = None
        self._yaw_last = None
        self._dyaw = 0.0
        self._override = True
        self._override_t = None
        self._tracking = False
        self._driving = False
        self._throttle = 0.0

        self.create_subscription(PointStamped, "/nemesis/centroid", self._on_own, 10)
        self.create_subscription(PointStamped, "/opponent/centroid", self._on_opp, 10)
        self.create_subscription(Imu, "/nemesis/imu", self._on_imu, 50)
        self.create_subscription(Bool, "/nemesis/override", self._on_override, 10)
        self.pub = self.create_publisher(Float32MultiArray, pub_topic, 10)
        self.create_timer(CTRL_DT, self._tick)

    def _on_own(self, msg: PointStamped):
        if not (math.isfinite(msg.point.x) and math.isfinite(msg.point.y) and math.isfinite(msg.point.z)):
            return
        if msg.point.z > 0.5:
            return
        sx, sy = self.arena.to_sim(msg.point.x, msg.point.y)
        if not (math.isfinite(sx) and math.isfinite(sy)):
            return
        self._own = (sx, sy)
        self._own_t = Time.from_msg(msg.header.stamp)
        self._own_new = True

    def _on_opp(self, msg: PointStamped):
        if not (math.isfinite(msg.point.x) and math.isfinite(msg.point.y) and math.isfinite(msg.point.z)):
            return
        if msg.point.z > 0.5:
            return
        sx, sy = self.arena.to_sim(msg.point.x, msg.point.y)
        if not (math.isfinite(sx) and math.isfinite(sy)):
            return
        self._opp = (sx, sy)
        self._opp_t = Time.from_msg(msg.header.stamp)

    def _on_imu(self, msg: Imu):
        q, g, acc = msg.orientation, msg.angular_velocity, msg.linear_acceleration
        vals = (q.w, q.x, q.y, q.z, g.x, g.y, g.z, acc.x, acc.y, acc.z)
        if not all(math.isfinite(float(v)) for v in vals):
            return
        stamp = msg.header.stamp.sec + 1e-9 * msg.header.stamp.nanosec
        norm = math.sqrt(q.w * q.w + q.x * q.x + q.y * q.y + q.z * q.z)
        if self.yaw_source == "orientation":
            if not (0.1 < norm < 10.0):
                return
            qw, qx, qy, qz = q.w / norm, q.x / norm, q.y / norm, q.z / norm
            yaw = self.gyro_sign * math.atan2(2.0 * (qw * qz + qx * qy), 1.0 - 2.0 * (qy * qy + qz * qz))
            if not math.isfinite(yaw):
                return
            if self._yaw_last is not None:
                self._dyaw += _wrap(yaw - self._yaw_last)
            self._yaw_last = yaw
        elif self._imu_stamp is not None:
            dt = stamp - self._imu_stamp
            if math.isfinite(dt):
                self._dyaw += (self.gyro_sign * float(g.z)) * min(max(dt, 0.0), 0.2)
        self._gyro = self.gyro_sign * float(g.z)
        self._imu_stamp = stamp
        self._imu_t = self.get_clock().now()

    def _on_override(self, msg: Bool):
        self._override = bool(msg.data)
        self._override_t = self.get_clock().now()

    def _age(self, t) -> float:
        return (self.get_clock().now() - t).nanoseconds / 1e9

    def _first_heading(self, x: float, y: float, ex: float, ey: float) -> float:
        if self.initial_heading == "opponent":
            return math.atan2(ey - y, ex - x)
        return self.arena.heading_to_sim(math.radians(float(self.initial_heading)))

    def _publish_stop(self):
        self.pub.publish(Float32MultiArray(data=[0.0, 0.0, -1.0, 0.0]))

    def _tick(self):
        dyaw, self._dyaw = self._dyaw, 0.0
        fresh, self._own_new = self._own_new, False
        if self._own is None or self._opp is None or self._imu_t is None:
            return
        x, y = self._own
        ex, ey = self._opp
        dist = math.hypot(ex - x, ey - y)
        if not self._tracking:
            self.heading.reset(self._first_heading(x, y, ex, ey))
            self._tracking = True
        in_manual = self._override or (self._override_t is None) or (self._age(self._override_t) > 0.5)
        a = self.heading.update(x, y, fresh, self._gyro, dyaw, 0.0 if in_manual else self._throttle, dist)

        if in_manual:
            self._throttle = 0.0
            self._driving = False
            return

        own_age = self._age(self._own_t)
        imu_age = self._age(self._imu_t)
        opp_age = self._age(self._opp_t) if self._opp_t is not None else float("inf")
        if own_age > self.stale_s or imu_age > self.stale_s or (self.opp_stale_s > 0.0 and opp_age > self.opp_stale_s):
            self._throttle = 0.0
            if self._driving:
                self._publish_stop()
                self._driving = False
            return

        bearing = _wrap(math.atan2(ey - y, ex - x) - a)
        turn = _clamp(self.kp_turn * bearing, -1.0, 1.0)
        if dist <= self.stop_dist_ft:
            thr = 0.0
        else:
            align = max(0.0, math.cos(bearing))
            thr = _clamp(self.kp_dist * (dist - self.stop_dist_ft) * align, 0.0, 1.0)

        over = max(1.0, abs(thr) + self.tread_k * abs(turn))
        thr_m, turn_m = thr / over, turn / over
        left = _clamp((thr_m - self.tread_k * turn_m) * self.drive_scale, -1.0, 1.0)
        right = _clamp((thr_m + self.tread_k * turn_m) * self.drive_scale, -1.0, 1.0)
        out = [left, right, -1.0, 0.0]
        if not all(math.isfinite(v) for v in out):
            self._throttle = 0.0
            self._publish_stop()
            self._driving = False
            return
        self._throttle = thr
        self.pub.publish(Float32MultiArray(data=out))
        self._driving = True


class SoloTelemetryMonitor(Node):
    """Observes the solo test topics, computes live telemetry & PASS/FAIL metrics."""

    def __init__(
        self,
        arena: Arena,
        stop_topic: str = "/policy/channels",
        gyro_sign: float = 1.0,
        yaw_source: str = "orientation",
        initial_heading: str = "opponent",
        stale_s: float = 1.0,
        opp_stale_s: float = 2.0,
    ):
        super().__init__("rl_solo_monitor")
        self.arena = arena
        self.gyro_sign = float(gyro_sign)
        self.yaw_source = str(yaw_source)
        self.initial_heading = str(initial_heading)
        self.stale_s = float(stale_s)
        self.opp_stale_s = float(opp_stale_s)

        self.heading = HeadingEstimator(lag_s=0.08)
        self._tracking = False
        self._yaw_last = None
        self._imu_stamp = None
        self._dyaw = 0.0
        self._own_new = False

        # Latest values
        self.own_arena = None
        self.opp_arena = None
        self.own_sim = None
        self.opp_sim = None
        self.heading_rad = None
        self.gyro_z = 0.0
        self.speed_fts = 0.0
        self.cmd = None
        self.override = False
        self.phantom_status = {}

        # Timestamps for rate & staleness tracking
        self._own_times = deque()
        self._opp_times = deque()
        self._imu_times = deque()
        self._cmd_times = deque()
        self._pos_hist = deque(maxlen=25)
        self.own_last_t = None
        self.opp_last_t = None
        self.imu_last_t = None
        self.cmd_last_t = None
        self.first_cmd_t = None

        # Aggregate metrics (collected once active driving begins)
        self.active_start_t = None
        self.start_dist = None
        self.min_dist = float("inf")
        self.last_dist = None
        self.dist_sum = 0.0
        self.dist_n = 0
        self.abs_bearing_sum = 0.0
        self.abs_bearing_n = 0
        self.max_speed_fts = 0.0
        self.path_traveled_ft = 0.0
        self._prev_path_xy = None
        self.total_cmds = 0
        self.total_cam = 0
        self.total_imu = 0
        self.nan_sensor_events = 0
        self.nan_cmd_events = 0
        self.out_of_range_cmds = 0
        self.weapon_violations = 0
        self.stale_events = 0
        self._was_stale = False
        self.override_events = 0
        self._prev_override = False
        self.max_abs_tread = 0.0

        self.create_subscription(PointStamped, "/nemesis/centroid", self._on_own, 20)
        self.create_subscription(PointStamped, "/opponent/centroid", self._on_opp, 20)
        self.create_subscription(Imu, "/nemesis/imu", self._on_imu, 50)
        self.create_subscription(Bool, "/nemesis/override", self._on_override, 10)
        self.create_subscription(Float32MultiArray, "/control/channels", self._on_cmd, 50)
        self.create_subscription(String, "/phantom/status", self._on_phantom, 10)
        self.stop_pub = self.create_publisher(Float32MultiArray, stop_topic, 10)
        self.create_timer(CTRL_DT, self._sample_metrics)

    @staticmethod
    def _prune(q: deque, now: float, win: float = 2.0) -> float:
        cutoff = now - win
        while q and q[0] < cutoff:
            q.popleft()
        if len(q) < 2:
            return 0.0
        span = max(0.25, now - q[0])
        return len(q) / span

    def rates(self) -> tuple[float, float, float]:
        now = time.monotonic()
        return (
            self._prune(self._own_times, now),
            self._prune(self._imu_times, now),
            self._prune(self._cmd_times, now),
        )

    def stale_reason(self) -> str:
        now = time.monotonic()
        if self.own_last_t is None:
            return "NO_CAM"
        if self.imu_last_t is None:
            return "NO_IMU"
        if self.opp_last_t is None:
            return "NO_OPP"
        if now - self.own_last_t > self.stale_s:
            return "CAM_STALE"
        if now - self.imu_last_t > self.stale_s:
            return "IMU_STALE"
        if self.opp_stale_s > 0.0 and now - self.opp_last_t > self.opp_stale_s:
            return "OPP_STALE"
        return ""

    def _on_own(self, msg: PointStamped):
        if not (math.isfinite(msg.point.x) and math.isfinite(msg.point.y) and math.isfinite(msg.point.z)):
            self.nan_sensor_events += 1
            return
        if msg.point.z > 0.5:
            return
        now = time.monotonic()
        self.own_arena = (float(msg.point.x), float(msg.point.y))
        self.own_sim = self.arena.to_sim(msg.point.x, msg.point.y)
        self.own_last_t = now
        self._own_new = True
        self._own_times.append(now)
        self.total_cam += 1

        # Smooth finite-difference speed over ~0.25 s window
        self._pos_hist.append((now, self.own_sim[0], self.own_sim[1]))
        for t0, x0, y0 in reversed(self._pos_hist):
            dt = now - t0
            if dt >= 0.2:
                self.speed_fts = math.hypot(self.own_sim[0] - x0, self.own_sim[1] - y0) / dt
                break

    def _on_opp(self, msg: PointStamped):
        if not (math.isfinite(msg.point.x) and math.isfinite(msg.point.y) and math.isfinite(msg.point.z)):
            self.nan_sensor_events += 1
            return
        if msg.point.z > 0.5:
            return
        now = time.monotonic()
        self.opp_arena = (float(msg.point.x), float(msg.point.y))
        self.opp_sim = self.arena.to_sim(msg.point.x, msg.point.y)
        self.opp_last_t = now
        self._opp_times.append(now)

    def _on_imu(self, msg: Imu):
        q, g, acc = msg.orientation, msg.angular_velocity, msg.linear_acceleration
        vals = (q.w, q.x, q.y, q.z, g.x, g.y, g.z, acc.x, acc.y, acc.z)
        if not all(math.isfinite(float(v)) for v in vals):
            self.nan_sensor_events += 1
            return
        now = time.monotonic()
        stamp = msg.header.stamp.sec + 1e-9 * msg.header.stamp.nanosec
        norm = math.sqrt(q.w * q.w + q.x * q.x + q.y * q.y + q.z * q.z)
        if self.yaw_source == "orientation":
            if not (0.1 < norm < 10.0):
                self.nan_sensor_events += 1
                return
            qw, qx, qy, qz = q.w / norm, q.x / norm, q.y / norm, q.z / norm
            yaw = self.gyro_sign * math.atan2(2.0 * (qw * qz + qx * qy), 1.0 - 2.0 * (qy * qy + qz * qz))
            if self._yaw_last is not None:
                self._dyaw += _wrap(yaw - self._yaw_last)
            self._yaw_last = yaw
        elif self._imu_stamp is not None:
            dt = stamp - self._imu_stamp
            if math.isfinite(dt):
                self._dyaw += (self.gyro_sign * float(g.z)) * min(max(dt, 0.0), 0.2)
        self.gyro_z = self.gyro_sign * float(g.z)
        self._imu_stamp = stamp
        self.imu_last_t = now
        self._imu_times.append(now)
        self.total_imu += 1

    def _on_override(self, msg: Bool):
        val = bool(msg.data)
        if val and not self._prev_override:
            self.override_events += 1
        self._prev_override = val
        self.override = val

    def _on_cmd(self, msg: Float32MultiArray):
        now = time.monotonic()
        data = [float(v) for v in msg.data]
        self.cmd = data
        self.cmd_last_t = now
        self._cmd_times.append(now)
        self.total_cmds += 1
        if len(data) < 4 or not all(math.isfinite(v) for v in data[:4]):
            self.nan_cmd_events += 1
            return
        l, r, blade, arm = data[:4]
        if self.first_cmd_t is None and (abs(l) > 1e-3 or abs(r) > 1e-3 or self.total_cmds >= 15):
            self.first_cmd_t = now
        self.max_abs_tread = max(self.max_abs_tread, abs(l), abs(r))
        if not (-1.0001 <= l <= 1.0001 and -1.0001 <= r <= 1.0001):
            self.out_of_range_cmds += 1
        if abs(blade - (-1.0)) > 1e-4 or abs(arm - 0.0) > 1e-4:
            self.weapon_violations += 1

    def _on_phantom(self, msg: String):
        try:
            self.phantom_status = json.loads(msg.data)
        except json.JSONDecodeError:
            pass

    def _sample_metrics(self):
        dyaw, self._dyaw = self._dyaw, 0.0
        fresh, self._own_new = self._own_new, False
        if self.own_sim is None or self.opp_sim is None or self.imu_last_t is None:
            return
        x, y = self.own_sim
        ex, ey = self.opp_sim
        dist = math.hypot(ex - x, ey - y)
        if not self._tracking:
            init_h = (math.atan2(ey - y, ex - x) if self.initial_heading == "opponent"
                      else self.arena.heading_to_sim(math.radians(float(self.initial_heading))))
            self.heading.reset(init_h)
            self._tracking = True
        thr = 0.0
        if self.cmd and len(self.cmd) >= 2 and all(math.isfinite(v) for v in self.cmd[:2]) and not self.override:
            thr = 0.5 * (self.cmd[0] + self.cmd[1])
        self.heading_rad = self.heading.update(x, y, fresh, self.gyro_z, dyaw, thr, dist)

        if self.first_cmd_t is None:
            return
        if self.active_start_t is None:
            self.active_start_t = time.monotonic()

        stale = bool(self.stale_reason())
        if stale and not self._was_stale:
            self.stale_events += 1
        self._was_stale = stale
        if self.override or stale:
            return

        if self.start_dist is None:
            self.start_dist = dist
        self.min_dist = min(self.min_dist, dist)
        self.last_dist = dist
        self.dist_sum += dist
        self.dist_n += 1
        bearing = _wrap(math.atan2(ey - y, ex - x) - self.heading_rad)
        self.abs_bearing_sum += abs(math.degrees(bearing))
        self.abs_bearing_n += 1
        if self.speed_fts > self.max_speed_fts:
            self.max_speed_fts = self.speed_fts
        if self._prev_path_xy is None:
            self._prev_path_xy = (x, y)
        else:
            step_d = math.hypot(x - self._prev_path_xy[0], y - self._prev_path_xy[1])
            if 0.35 <= step_d < 5.0:
                self.path_traveled_ft += step_d
                self._prev_path_xy = (x, y)
            elif step_d >= 5.0:
                self._prev_path_xy = (x, y)

    def send_final_stop(self):
        if not self.override:
            self.stop_pub.publish(Float32MultiArray(data=[0.0, 0.0, -1.0, 0.0]))


def _choose_dry_start(floor: tuple[float, float], plan: dict) -> tuple[float, float, float]:
    """Pick a safe starting (x, y, deg) inside the floor facing the initial virtual target."""
    w, h = floor
    tx, ty = place_from_plan(plan, 0.0, 0)
    margin = default_margin(w, h)
    # Stay well clear of BattleBox y=0 band (4 ft) and wall bulges on 48x48
    candidates = [
        (max(8.0, min(margin + 4.0, w * 0.25)), h * 0.55),
        (w * 0.5, max(10.0, min(margin + 6.0, h * 0.30))),
        (w - max(8.0, min(margin + 4.0, w * 0.25)), h * 0.55),
    ]
    if w < 30.0 or h < 30.0:
        candidates = [
            (max(2.0, min(margin, w * 0.25)), h * 0.5),
            (w * 0.5, max(2.0, min(margin, h * 0.25))),
            (w - max(2.0, min(margin, w * 0.25)), h * 0.5),
        ]
    sx, sy = max(candidates, key=lambda p: math.hypot(tx - p[0], ty - p[1]))
    deg = math.degrees(math.atan2(ty - sy, tx - sx))
    return sx, sy, deg


def _stop_procs(procs: list[tuple[str, subprocess.Popen]]):
    for _, proc in reversed(procs):
        if proc.poll() is None:
            try:
                os.killpg(proc.pid, signal.SIGINT)
            except ProcessLookupError:
                pass
    deadline = time.monotonic() + 4.0
    for _, proc in reversed(procs):
        rem = max(0.1, deadline - time.monotonic())
        if proc.poll() is None:
            try:
                proc.wait(timeout=rem)
            except subprocess.TimeoutExpired:
                try:
                    os.killpg(proc.pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass


def _render_dashboard(
    mon: SoloTelemetryMonitor,
    args,
    plan_desc: str,
    elapsed_active: float,
    total_elapsed: float,
    tty: bool,
) -> str:
    cam_hz, imu_hz, cmd_hz = mon.rates()
    stale = mon.stale_reason()
    if mon.override:
        state = "OVERRIDE (MANUAL)"
    elif stale:
        state = f"STALE ({stale})"
    elif mon.first_cmd_t is None:
        state = "WAITING FOR CONTROLLER..."
    else:
        state = "DRIVING"

    nx, ny = mon.own_arena if mon.own_arena else (float("nan"), float("nan"))
    tx, ty = mon.opp_arena if mon.opp_arena else (float("nan"), float("nan"))
    hdg_deg = math.degrees(mon.heading_rad) if mon.heading_rad is not None else float("nan")
    if mon.own_sim and mon.opp_sim:
        dist = math.hypot(mon.opp_sim[0] - mon.own_sim[0], mon.opp_sim[1] - mon.own_sim[1])
        brg = (math.degrees(_wrap(math.atan2(mon.opp_sim[1] - mon.own_sim[1],
                                             mon.opp_sim[0] - mon.own_sim[0]) - mon.heading_rad))
               if mon.heading_rad is not None else float("nan"))
    else:
        dist, brg = float("nan"), float("nan")

    if mon.cmd and len(mon.cmd) >= 4:
        l, r, blade, arm = mon.cmd[:4]
        cmd_str = f"L={l:+.2f} R={r:+.2f} blade={blade:+.2f} arm={arm:+.2f}"
    else:
        cmd_str = "L=  --  R=  --  blade=  --  arm=  --"

    wp_str = ""
    if mon.phantom_status.get("total_waypoints"):
        wp_str = (f" | WP {mon.phantom_status['waypoint_idx'] + 1}/{mon.phantom_status['total_waypoints']} "
                  f"(reached {mon.phantom_status['waypoints_reached']})")

    dur_str = f"{elapsed_active:5.1f}/{args.seconds:.0f}s" if args.seconds > 0 else f"{elapsed_active:5.1f}s"
    if not tty:
        return (
            f"[{dur_str} | {state:12s}] "
            f"nem=({nx:5.1f},{ny:5.1f}) hdg={hdg_deg:+6.1f}deg v={mon.speed_fts:4.1f}ft/s | "
            f"tgt=({tx:5.1f},{ty:5.1f}) d={dist:4.1f}ft brg={brg:+6.1f}deg{wp_str} | "
            f"{cmd_str} | hz cam={cam_hz:4.1f} imu={imu_hz:4.1f} cmd={cmd_hz:4.1f}"
        )

    lines = [
        f"=== NEMESIS SOLO TEST [{args.mode.upper()}] {'(DRY SIM)' if args.dry else '(LIVE ROS)'} ===",
        f"  Pattern : {plan_desc}   Floor: {args.floor[0]:g}x{args.floor[1]:g} ft   drive_scale: {args.drive_scale:.2f}",
        f"  State   : {state:20s}   Active: {dur_str}   Wall: {total_elapsed:5.1f}s",
        f"  Nemesis : pos=({nx:5.1f}, {ny:5.1f}) ft   hdg={hdg_deg:+6.1f} deg   speed={mon.speed_fts:4.1f} ft/s   gyro={mon.gyro_z:+5.2f} rad/s",
        f"  Target  : pos=({tx:5.1f}, {ty:5.1f}) ft   dist={dist:4.1f} ft   bearing={brg:+6.1f} deg{wp_str}",
        f"  Command : {cmd_str}",
        f"  Health  : cam={cam_hz:4.1f} Hz  imu={imu_hz:4.1f} Hz  cmd={cmd_hz:4.1f} Hz  stale={mon.stale_events}  nan={mon.nan_sensor_events + mon.nan_cmd_events}  wpn_viol={mon.weapon_violations}",
    ]
    return "\n".join(lines)


def main():
    ap = argparse.ArgumentParser(
        description="Solo RL policy & simple pursuit floor test runner (no enemy robot needed)."
    )
    ap.add_argument("--mode", choices=("rl", "simple"), default="rl",
                    help="controller to test: 'rl' (saw_policy_node) or 'simple' (P-pursuit baseline)")
    ap.add_argument("--dry", action="store_true",
                    help="run off-robot with SIM2REAL/fake_robot.py on an isolated ROS domain")
    ap.add_argument("--drive-scale", type=float, default=0.3,
                    help="throttle / tread speed cap 0..1 (safe default 0.3 for real floor tests)")
    ap.add_argument("--max-turn", type=float, default=None,
                    help="--mode rl only: SafetyShield max_turn cap 0..1 (default: min(1.0, 1.5 * drive-scale))")
    ap.add_argument("--floor", type=parse_floor, default=(48.0, 48.0), metavar="WxH",
                    help="test floor size WxH in ft (default 48x48)")
    ap.add_argument("--pattern", choices=("static", "orbit", "patrol", "waypoints"), default="static",
                    help="virtual opponent pattern (default static)")
    ap.add_argument("--x", type=float, default=None, help="virtual target/center X in ft")
    ap.add_argument("--y", type=float, default=None, help="virtual target/center Y in ft")
    ap.add_argument("--radius", type=float, default=None, help="orbit radius in ft")
    ap.add_argument("--span", type=float, default=None, help="patrol line span in ft")
    ap.add_argument("--speed", type=float, default=4.0, help="virtual target speed in ft/s (default 4)")
    ap.add_argument("--waypoints", type=str, default=None, help="custom waypoints 'x1,y1;x2,y2;...'")
    ap.add_argument("--reach-ft", type=float, default=3.5, help="waypoint arrival threshold in ft (default 3.5)")
    ap.add_argument("--checkpoint", type=str, default="",
                    help="RL checkpoint path (absolute or relative to auton_training/; empty = saw_policy.yaml default)")
    ap.add_argument("--params", type=str, default=str(DEFAULT_PARAMS),
                    help="saw_policy.yaml parameter file for --mode rl")
    ap.add_argument("--seconds", type=float, default=15.0,
                    help="seconds of active driving before printing summary (0 = run until Ctrl-C)")
    ap.add_argument("--startup-timeout", type=float, default=45.0,
                    help="max seconds to wait for first command before failing (default 45)")
    ap.add_argument("--start", nargs=3, type=float, metavar=("X", "Y", "DEG"), default=None,
                    help="--dry only: fake_robot start pose (default: auto inside floor facing target)")
    ap.add_argument("--gyro-sign", type=float, default=1.0, help="IMU gyro/yaw sign (+1.0 or -1.0)")
    ap.add_argument("--y-down", action="store_true", help="set if camera arena coordinates have y pointing down")
    ap.add_argument("--yaw-source", choices=("orientation", "gyro"), default="orientation",
                    help="heading source from /nemesis/imu (default orientation)")
    ap.add_argument("--initial-heading", type=str, default="opponent",
                    help="'opponent' or start angle in deg (default 'opponent')")
    ap.add_argument("--stop-dist", type=float, default=2.5,
                    help="--mode simple only: stop forward drive within this distance of target (ft)")
    ap.add_argument("--no-phantom", action="store_true",
                    help="do not spawn phantom_opponent.py (use an external /opponent/centroid)")
    args = ap.parse_args()

    if not (0.0 < args.drive_scale <= 1.0):
        ap.error("--drive-scale must be in (0, 1]")

    # Verify RL checkpoint exists up front in --mode rl
    ckpt_path = None
    if args.mode == "rl":
        ckpt_path = _resolve_checkpoint(Path(args.params), args.checkpoint)
        if not ckpt_path.is_file():
            print(f"[rl_solo_test] ERROR: RL checkpoint not found: {ckpt_path}", file=sys.stderr, flush=True)
            sys.exit(1)

    # Isolate ROS domain in --dry mode before rclpy.init()
    if args.dry:
        os.environ.setdefault("ROS_DOMAIN_ID", os.environ.get("RL_TEST_DOMAIN_ID", "89"))
        os.environ.setdefault("ROS_AUTOMATIC_DISCOVERY_RANGE", "LOCALHOST")
        os.environ.setdefault("DODGE_DEVICE", "cpu")

    # Resolve phantom plan so dry start & telemetry banner know target geometry
    plan_ns = argparse.Namespace(
        pattern=args.pattern, floor=args.floor, margin=None, x=args.x, y=args.y,
        radius=args.radius, span=args.span, waypoints=args.waypoints,
        reach_ft=args.reach_ft, speed=args.speed, at=None, line=None, circle=None,
    )
    plan = build_plan(plan_ns)
    plan_desc = describe_plan(plan)

    w, h = args.floor
    is_custom_floor = (abs(w - 48.0) > 1e-3 or abs(h - 48.0) > 1e-3)
    arena = Arena(w if is_custom_floor else None, h if is_custom_floor else None,
                  units_ft=1.0, origin="corner", y_down=args.y_down)

    log_dir = Path(os.environ.get("NEMESIS_LOG_DIR", str(ROOT / "logs")))
    log_dir.mkdir(parents=True, exist_ok=True)
    ts = time.strftime("%Y%m%d_%H%M%S")
    py = sys.executable

    procs: list[tuple[str, subprocess.Popen]] = []
    log_files = []

    def spawn(name: str, cmd: list[str]):
        lf = open(log_dir / f"rl_solo_{ts}_{name}.log", "w")
        log_files.append(lf)
        proc = subprocess.Popen(cmd, stdout=lf, stderr=subprocess.STDOUT, start_new_session=True)
        procs.append((name, proc))
        return proc, lf.name

    ckpt_note = f" ckpt={ckpt_path.name}" if ckpt_path else ""
    print(
        f"[rl_solo_test] mode={args.mode} dry={args.dry} pattern={plan_desc} "
        f"floor={w:g}x{h:g}ft drive_scale={args.drive_scale:.2f} seconds={args.seconds:g}{ckpt_note}",
        flush=True,
    )
    if args.dry:
        print(f"[rl_solo_test] isolated dry domain ROS_DOMAIN_ID={os.environ['ROS_DOMAIN_ID']}", flush=True)

    interrupted = False

    def _on_sig(_signum, _frame):
        nonlocal interrupted
        interrupted = True

    signal.signal(signal.SIGINT, _on_sig)
    signal.signal(signal.SIGTERM, _on_sig)

    # On live robot, publish on /policy/channels so channel_mux remains sole arbiter of /control/channels.
    # In --dry --mode simple, publish directly to /control/channels (no channel_mux needed).
    # In --dry --mode rl, spawn channel_mux to exercise the exact /policy/channels -> /control/channels path.
    cmd_pub_topic = "/control/channels" if (args.dry and args.mode == "simple") else "/policy/channels"

    rclpy.init()
    monitor = SoloTelemetryMonitor(
        arena=arena,
        stop_topic=cmd_pub_topic,
        gyro_sign=args.gyro_sign,
        yaw_source=args.yaw_source,
        initial_heading=args.initial_heading,
    )
    executor = SingleThreadedExecutor()
    executor.add_node(monitor)

    simple_node = None
    policy_log_path = None
    snap_active_s = None
    snap_cam_hz = None
    snap_imu_hz = None
    try:
        # 1. Optional dry-run fake robot (+ channel_mux in --mode rl)
        if args.dry:
            sx, sy, sdeg = tuple(args.start) if args.start else _choose_dry_start(args.floor, plan)
            spawn("fake_robot", [
                py, "-u", str(SIM2REAL_DIR / "fake_robot.py"),
                "--start", f"{sx:.2f}", f"{sy:.2f}", f"{sdeg:.1f}",
                "--pos-noise", "0.08",
            ])
            if args.mode == "rl":
                spawn("channel_mux", ["ros2", "run", "nemesis_control", "channel_mux"])

        # 2. Virtual opponent publisher
        if not args.no_phantom:
            ph_cmd = [
                py, "-u", str(SIM2REAL_DIR / "phantom_opponent.py"),
                "--pattern", args.pattern,
                "--floor", f"{w:g}x{h:g}",
                "--speed", f"{args.speed:g}",
                "--reach-ft", f"{args.reach_ft:g}",
            ]
            if args.x is not None:
                ph_cmd += ["--x", f"{args.x:g}"]
            if args.y is not None:
                ph_cmd += ["--y", f"{args.y:g}"]
            if args.radius is not None:
                ph_cmd += ["--radius", f"{args.radius:g}"]
            if args.span is not None:
                ph_cmd += ["--span", f"{args.span:g}"]
            if args.waypoints is not None:
                ph_cmd += ["--waypoints", args.waypoints]
            spawn("phantom", ph_cmd)

        # 3. Controller: either real saw_policy_node (--mode rl) or in-process P-pursuit (--mode simple)
        if args.mode == "rl":
            max_turn = (
                _clamp(float(args.max_turn), 0.05, 1.0)
                if args.max_turn is not None
                else min(1.0, max(args.drive_scale, args.drive_scale * 1.5))
            )
            ros_cmd = [
                "ros2", "run", "nemesis_policy_engine", "saw_policy_node",
                "--ros-args",
                "--params-file", str(args.params),
                "-p", f"auton_dir:={AUTON_DIR}",
                "-p", "weapon_enabled:=false",
                "-p", f"max_throttle:={args.drive_scale}",
                "-p", f"max_turn:={max_turn}",
                "-p", f"gyro_sign:={args.gyro_sign}",
                "-p", f"y_down:={'true' if args.y_down else 'false'}",
                "-p", f"yaw_source:={args.yaw_source}",
                "-p", f"initial_heading:={args.initial_heading}",
            ]
            if args.dry:
                # Clear physical Dec 4 painted keep_out boxes during synthetic dry-run tests
                ros_cmd += ["-p", 'keep_out:=""']
            if is_custom_floor:
                ros_cmd += ["-p", f"arena_width_ft:={w}", "-p", f"arena_height_ft:={h}"]
            if args.checkpoint:
                ros_cmd += ["-p", f"checkpoint_override:={args.checkpoint}"]
            _, policy_log_path = spawn("saw_policy", ros_cmd)
        else:
            simple_node = SimplePursuitNode(
                arena=arena,
                pub_topic=cmd_pub_topic,
                drive_scale=args.drive_scale,
                gyro_sign=args.gyro_sign,
                yaw_source=args.yaw_source,
                initial_heading=args.initial_heading,
                stop_dist_ft=args.stop_dist,
            )
            executor.add_node(simple_node)

        # 4. Main monitoring loop
        t_wall_start = time.monotonic()
        last_print = 0.0
        tty = sys.stdout.isatty()
        printed_lines = 0
        print_interval = 0.25 if tty else 1.0

        while not interrupted and rclpy.ok():
            executor.spin_once(timeout_sec=0.02)
            now = time.monotonic()
            total_elapsed = now - t_wall_start
            active_elapsed = (now - monitor.first_cmd_t) if monitor.first_cmd_t is not None else 0.0

            # Detect premature crash of a child process
            dead = [(n, p.returncode) for n, p in procs if p.poll() is not None]
            if dead:
                print(f"\n[rl_solo_test] ERROR: child process exited early: {dead}", flush=True)
                break

            if monitor.first_cmd_t is None and total_elapsed > args.startup_timeout:
                print(f"\n[rl_solo_test] ERROR: no commands on /control/channels after {args.startup_timeout:.0f}s",
                      flush=True)
                break

            if now - last_print >= print_interval:
                last_print = now
                frame = _render_dashboard(monitor, args, plan_desc, active_elapsed, total_elapsed, tty)
                if tty:
                    if printed_lines > 0:
                        sys.stdout.write(f"\033[{printed_lines}A\033[J")
                    sys.stdout.write(frame + "\n")
                    sys.stdout.flush()
                    printed_lines = frame.count("\n") + 1
                else:
                    print(frame, flush=True)

            if args.seconds > 0 and monitor.first_cmd_t is not None and active_elapsed >= args.seconds:
                break

        # Snapshot timing & topic rates right before stopping child processes
        snap_active_s = (time.monotonic() - monitor.first_cmd_t) if monitor.first_cmd_t is not None else 0.0
        snap_cam_hz, snap_imu_hz, snap_cmd_hz = monitor.rates()
    finally:
        # Stop controller first, send neutral stop if not overridden, then stop remaining children
        if simple_node is not None:
            executor.remove_node(simple_node)
            simple_node.destroy_node()
        # Kill policy subprocess first so it stops publishing before our final stop pulse
        policy_procs = [item for item in procs if item[0] == "saw_policy"]
        other_procs = [item for item in procs if item[0] != "saw_policy"]
        _stop_procs(policy_procs)
        if rclpy.ok():
            monitor.send_final_stop()
            try:
                executor.spin_once(timeout_sec=0.05)
            except Exception:
                pass
        _stop_procs(other_procs)
        for lf in log_files:
            lf.close()
        if not args.dry:
            queue_files("diagnostics", log_dir / f"rl_solo_{ts}", [lf.name for lf in log_files])

    # Compute final summary metrics
    active_s = snap_active_s if snap_active_s is not None else (
        (time.monotonic() - monitor.first_cmd_t) if monitor.first_cmd_t is not None else 0.0
    )
    avg_dist = (monitor.dist_sum / monitor.dist_n) if monitor.dist_n > 0 else float("nan")
    avg_brg = (monitor.abs_bearing_sum / monitor.abs_bearing_n) if monitor.abs_bearing_n > 0 else float("nan")
    min_dist = monitor.min_dist if math.isfinite(monitor.min_dist) else float("nan")
    start_dist = monitor.start_dist if monitor.start_dist is not None else float("nan")
    final_dist = monitor.last_dist if monitor.last_dist is not None else float("nan")
    closed_ft = (start_dist - min_dist) if (math.isfinite(start_dist) and math.isfinite(min_dist)) else float("nan")

    # Overall average rates across active window (more stable than 2s sliding tail)
    wall_s = max(0.5, active_s if active_s > 0.5 else 1.0)
    cur_cam_hz, cur_imu_hz, _ = monitor.rates()
    cam_hz = snap_cam_hz if snap_cam_hz is not None else cur_cam_hz
    imu_hz = snap_imu_hz if snap_imu_hz is not None else cur_imu_hz
    avg_cmd_hz = monitor.total_cmds / wall_s if monitor.total_cmds else 0.0
    wp_reached = int(monitor.phantom_status.get("waypoints_reached", 0))

    # PASS/FAIL checklist
    sensors_ok = (cam_hz >= 5.0 and imu_hz >= 10.0)
    cmds_ok = (monitor.total_cmds >= 10 and monitor.nan_cmd_events == 0 and monitor.out_of_range_cmds == 0)
    weapon_ok = (monitor.total_cmds > 0 and monitor.weapon_violations == 0)
    moved_ok = (monitor.path_traveled_ft >= 1.5 and monitor.max_abs_tread > 0.05)
    if args.mode == "simple":
        engaged_ok = (
            moved_ok and (
                (math.isfinite(closed_ft) and closed_ft >= 1.5)
                or (math.isfinite(min_dist) and min_dist <= args.stop_dist + 1.5)
                or wp_reached >= 1
            )
        )
    else:
        # RL hammer-saw policy may flank/circle around a spinner opponent rather than charge straight into weapon
        engaged_ok = (
            moved_ok and (
                (math.isfinite(closed_ft) and closed_ft >= 1.0)
                or (math.isfinite(min_dist) and min_dist <= 10.0)
                or wp_reached >= 1
            )
        )
    clean_ok = (monitor.nan_sensor_events == 0 and monitor.nan_cmd_events == 0 and monitor.stale_events == 0)

    checks = [
        ("Sensors live (cam >= 5 Hz, IMU >= 10 Hz)", sensors_ok, f"cam={cam_hz:.1f} Hz, imu={imu_hz:.1f} Hz"),
        ("Commands published & finite in [-1, 1]", cmds_ok,
         f"{monitor.total_cmds} cmds ({avg_cmd_hz:.1f} Hz), max|tread|={monitor.max_abs_tread:.2f}, nan={monitor.nan_cmd_events}"),
        ("Weapon channels safe (blade=-1, arm=0)", weapon_ok, f"violations={monitor.weapon_violations}"),
        ("Active pursuit / motion toward target", engaged_ok,
         f"path={monitor.path_traveled_ft:.1f} ft, start={start_dist:.1f} ft -> min={min_dist:.1f} ft (closed {closed_ft:+.1f} ft)"),
        ("Zero stale / NaN events during test", clean_ok,
         f"stale={monitor.stale_events}, nan_sensor={monitor.nan_sensor_events}, nan_cmd={monitor.nan_cmd_events}"),
    ]

    print("\n" + "=" * 72)
    print(f"SOLO TEST SUMMARY  |  mode={args.mode}  pattern={args.pattern}  dry={args.dry}  drive_scale={args.drive_scale:.2f}")
    print("=" * 72)
    print(f"  Active duration    : {active_s:.1f} s  (overrides: {monitor.override_events})")
    print(f"  Distance to target : start {start_dist:.2f} ft | min {min_dist:.2f} ft | final {final_dist:.2f} ft | avg {avg_dist:.2f} ft")
    print(f"  Tracking & motion  : avg |bearing| {avg_brg:.1f} deg | max speed {monitor.max_speed_fts:.1f} ft/s | path {monitor.path_traveled_ft:.1f} ft")
    if args.pattern == "waypoints":
        print(f"  Waypoints reached  : {wp_reached}")
    print(f"  Topic rates        : camera {cam_hz:.1f} Hz | IMU {imu_hz:.1f} Hz | /control/channels {avg_cmd_hz:.1f} Hz")
    print(f"  Safety counters    : stale={monitor.stale_events} | nan_sensor={monitor.nan_sensor_events} | nan_cmd={monitor.nan_cmd_events} | weapon_violations={monitor.weapon_violations}")
    if ckpt_path:
        print(f"  Checkpoint         : {ckpt_path}")
    if policy_log_path:
        print(f"  Policy log         : {policy_log_path}")
    print("-" * 72)
    for label, ok, detail in checks:
        print(f"  [{'PASS' if ok else 'FAIL'}] {label}  ({detail})")
    passed = sum(1 for _, ok, _ in checks if ok)
    all_ok = (passed == len(checks))
    print("-" * 72)
    print(f"  OVERALL: {'PASS' if all_ok else 'FAIL'} ({passed}/{len(checks)})")
    print("=" * 72, flush=True)

    if rclpy.ok():
        monitor.destroy_node()
        rclpy.shutdown()
    sys.exit(0 if all_ok else 1)


if __name__ == "__main__":
    main()
