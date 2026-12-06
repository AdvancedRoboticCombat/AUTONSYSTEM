#!/usr/bin/env python3
"""
Fast live preflight check before moving the robot in SIM2REAL.

    python SIM2REAL/preflight.py
    python SIM2REAL/preflight.py --floor 20x16 --wait 30
    python SIM2REAL/preflight.py --no-imu

Checks:
  1. /nemesis/imu       rate > 5 Hz, finite gyro/accel/quaternion (norm ~1.0), gravity check
  2. /nemesis/centroid  rate > 5 Hz (non-coasting), finite (x, y), inside floor bounds & clearance
  3. /nemesis/override  rate > 2 Hz, reports whether OVERRIDE is ON (safe) or OFF (live)

Exits 0 on PASS (warnings allowed), 1 on FAIL.
"""
import argparse
import math
import signal
import sys
import time
from pathlib import Path

import rclpy
from geometry_msgs.msg import PointStamped
from rclpy.node import Node
from sensor_msgs.msg import Imu
from std_msgs.msg import Bool

sys.path.insert(0, str(Path(__file__).resolve().parent))
from test_pilot import Floor, load_settings  # noqa: E402


class PreflightNode(Node):
    def __init__(self, use_imu=True):
        super().__init__("sim2real_preflight")
        self.use_imu = use_imu
        self.reset_stats()

        self.create_subscription(PointStamped, "/nemesis/centroid", self._on_pos, 50)
        self.create_subscription(Bool, "/nemesis/override", self._on_override, 50)
        if use_imu:
            self.create_subscription(Imu, "/nemesis/imu", self._on_imu, 100)

    def reset_stats(self):
        self.imu_total = 0
        self.imu_finite = 0
        self.imu_quat_ok = 0
        self.imu_gz = []
        self.imu_az = []
        self.imu_t = []

        self.pos_total = 0
        self.pos_live = 0
        self.pos_coasting = 0
        self.pos_nonfinite = 0
        self.pos_xy = []
        self.pos_t = []

        self.ovr_total = 0
        self.ovr_last = None
        self.ovr_t = []

    def _on_imu(self, msg):
        now = time.monotonic()
        self.imu_total += 1
        self.imu_t.append(now)
        gz = float(msg.angular_velocity.z)
        ax = float(msg.linear_acceleration.x)
        ay = float(msg.linear_acceleration.y)
        az = float(msg.linear_acceleration.z)
        q = msg.orientation
        if all(math.isfinite(v) for v in (gz, ax, ay, az, q.w, q.x, q.y, q.z)):
            self.imu_finite += 1
            self.imu_gz.append(gz)
            self.imu_az.append(az)
            norm = math.sqrt(q.w * q.w + q.x * q.x + q.y * q.y + q.z * q.z)
            if 0.9 < norm < 1.1:
                self.imu_quat_ok += 1

    def _on_pos(self, msg):
        now = time.monotonic()
        self.pos_total += 1
        self.pos_t.append(now)
        if msg.point.z > 0.5:
            self.pos_coasting += 1
            return
        x, y = float(msg.point.x), float(msg.point.y)
        if not (math.isfinite(x) and math.isfinite(y)):
            self.pos_nonfinite += 1
            return
        self.pos_live += 1
        self.pos_xy.append((x, y))

    def _on_override(self, msg):
        now = time.monotonic()
        self.ovr_total += 1
        self.ovr_last = bool(msg.data)
        self.ovr_t.append(now)

    def missing_topics(self):
        miss = []
        if self.ovr_total == 0:
            miss.append("/nemesis/override")
        if self.pos_live == 0:
            miss.append("/nemesis/centroid (live fix)")
        if self.use_imu and self.imu_total == 0:
            miss.append("/nemesis/imu")
        return miss


def _median(vals):
    if not vals:
        return float("nan")
    s = sorted(vals)
    m = len(s) // 2
    return s[m] if len(s) % 2 else 0.5 * (s[m - 1] + s[m])


def _rate(times, window_s):
    if len(times) < 2:
        return len(times) / max(window_s, 1e-3)
    span = times[-1] - times[0]
    if span > 0.25 * window_s:
        return (len(times) - 1) / span
    return len(times) / max(window_s, 1e-3)


def run_preflight(settings, use_imu=True, wait_s=5.0, sample_s=2.5, min_imu_hz=5.0, min_cam_hz=5.0,
                  min_ovr_hz=2.0):
    floor = Floor(settings)
    rclpy.init()
    node = PreflightNode(use_imu=use_imu)
    try:
        # Phase 1: wait for all required topics to appear
        t0 = time.monotonic()
        last_say = 0.0
        while rclpy.ok() and (time.monotonic() - t0) < wait_s:
            rclpy.spin_once(node, timeout_sec=0.05)
            miss = node.missing_topics()
            if not miss:
                break
            now = time.monotonic()
            if now - last_say >= 3.0:
                left = max(0.0, wait_s - (now - t0))
                print(f"[preflight] waiting for {', '.join(miss)} ({left:.0f} s left)...", flush=True)
                last_say = now

        # Phase 2: clean measurement window
        node.reset_stats()
        t_start = time.monotonic()
        while rclpy.ok() and (time.monotonic() - t_start) < sample_s:
            rclpy.spin_once(node, timeout_sec=0.02)
        window = max(time.monotonic() - t_start, 1e-3)

        # Evaluate checks
        checks = []
        failed = False

        # 1. /nemesis/override
        ovr_hz = _rate(node.ovr_t, window) if node.ovr_total else 0.0
        if node.ovr_total == 0 or ovr_hz < min_ovr_hz:
            checks.append(("FAIL", "/nemesis/override",
                           f"{ovr_hz:.1f} Hz ({node.ovr_total} msgs) — need >= {min_ovr_hz:g} Hz (is dashboard running?)"))
            failed = True
        else:
            state = "OVERRIDE ON (safe — driver has control)" if node.ovr_last else "OVERRIDE OFF (LIVE!)"
            level = "PASS" if node.ovr_last else "WARN"
            checks.append((level, "/nemesis/override", f"{ovr_hz:.1f} Hz | state: {state}"))

        # 2. /nemesis/centroid
        cam_hz = _rate(node.pos_t, window) if node.pos_total else 0.0
        live_hz = node.pos_live / window
        coast_pct = 100.0 * node.pos_coasting / max(1, node.pos_total)
        if node.pos_live == 0 or live_hz < min_cam_hz:
            detail = (f"live {live_hz:.1f} Hz (total {cam_hz:.1f} Hz, {coast_pct:.0f}% coasting, "
                      f"{node.pos_nonfinite} non-finite) — need >= {min_cam_hz:g} Hz")
            checks.append(("FAIL", "/nemesis/centroid", detail))
            failed = True
        else:
            mx = _median([p[0] for p in node.pos_xy])
            my = _median([p[1] for p in node.pos_xy])
            in_bounds = (0.0 <= mx <= floor.width) and (0.0 <= my <= floor.height)
            clear, what = floor.clearance(mx, my)
            detail = (f"{live_hz:.1f} Hz (coasting {coast_pct:.0f}%) | pos=({mx:.2f}, {my:.2f}) ft "
                      f"on {floor.width:g}x{floor.height:g} ft floor")
            if node.pos_nonfinite > 0:
                checks.append(("FAIL", "/nemesis/centroid", detail + f" | {node.pos_nonfinite} NaN/Inf fixes!"))
                failed = True
            elif not in_bounds:
                checks.append(("FAIL", "/nemesis/centroid",
                               detail + " | OUT OF FLOOR BOUNDS! Check homography or --floor WxH"))
                failed = True
            elif clear < 0:
                checks.append(("WARN", "/nemesis/centroid",
                               detail + f" | {-clear:.1f} ft inside {floor.margin:g} ft margin of {what} (drive clear before start)"))
            else:
                checks.append(("PASS", "/nemesis/centroid", detail + f" | clearance {clear:.1f} ft from {what}"))

        # 3. /nemesis/imu
        if use_imu:
            imu_hz = _rate(node.imu_t, window) if node.imu_total else 0.0
            quat_pct = 100.0 * node.imu_quat_ok / max(1, node.imu_total)
            bad = node.imu_total - node.imu_finite
            if node.imu_total == 0 or imu_hz < min_imu_hz:
                checks.append(("FAIL", "/nemesis/imu",
                               f"{imu_hz:.1f} Hz ({node.imu_total} msgs) — need >= {min_imu_hz:g} Hz "
                               "(check LoRa /dev/ttyACM0 & telemetry_receiver_ros.py, or pass --no-imu)"))
                failed = True
            elif bad > 0:
                checks.append(("FAIL", "/nemesis/imu",
                               f"{imu_hz:.1f} Hz | {bad}/{node.imu_total} packets had NaN/Inf values!"))
                failed = True
            else:
                gz_med = _median(node.imu_gz)
                az_med = _median(node.imu_az)
                notes = [f"{imu_hz:.1f} Hz", f"unit quat {quat_pct:.0f}%", f"gyro_z {gz_med:+.3f} rad/s"]
                if math.isfinite(az_med) and abs(az_med) > 0.1:
                    notes.append(f"accel_z {az_med:+.2f} m/s^2")
                if node.imu_quat_ok == 0 and settings.get("yaw_source", "orientation") == "orientation":
                    checks.append(("FAIL", "/nemesis/imu",
                                   " | ".join(notes) + " | NO valid unit quaternion (yaw_source=orientation)"))
                    failed = True
                elif math.isfinite(az_med) and az_med < -5.0:
                    checks.append(("WARN", "/nemesis/imu",
                                   " | ".join(notes) + " | accel_z < -5 (IMU may be upside down — check gyro_sign!)"))
                else:
                    checks.append(("PASS", "/nemesis/imu", " | ".join(notes)))
        else:
            checks.append(("WARN", "/nemesis/imu", "skipped (--no-imu mode)"))

        # Print diagnostic table
        bar = "=" * 78
        print(f"\n{bar}", flush=True)
        print(f"SIM2REAL PREFLIGHT CHECK ({window:.1f} s sample | floor {floor.width:g}x{floor.height:g} ft, margin {floor.margin:g} ft)", flush=True)
        print(bar, flush=True)
        for status, topic, detail in checks:
            print(f"  [{status:4s}] {topic:<18s} {detail}", flush=True)
        print(bar, flush=True)
        if failed:
            print("PREFLIGHT RESULT: FAIL — fix the FAILED items above before running the robot.", flush=True)
        else:
            print("PREFLIGHT RESULT: PASS — sensors live and ready.", flush=True)
        print("", flush=True)
        return not failed
    finally:
        if rclpy.ok():
            node.destroy_node()
            rclpy.shutdown()


def main():
    ap = argparse.ArgumentParser(description="SIM2REAL live ROS sensor preflight check.")
    ap.add_argument("--settings", help="a YAML whose lines replace those of settings.yaml")
    ap.add_argument("--floor", metavar="WxH", help="floor size override in feet (e.g. 20x16 or battlebox)")
    ap.add_argument("--margin", type=float, metavar="FT", help="override safety margin (ft)")
    ap.add_argument("--no-imu", action="store_true", help="skip /nemesis/imu check")
    ap.add_argument("--wait", type=float, default=5.0, metavar="S",
                    help="max seconds to wait for topics to come online before sampling (default 5)")
    ap.add_argument("--sample", type=float, default=2.5, metavar="S",
                    help="seconds to sample sensor rates (default 2.5)")
    ap.add_argument("--min-imu-hz", type=float, default=5.0, help="minimum /nemesis/imu rate (default 5 Hz)")
    ap.add_argument("--min-cam-hz", type=float, default=5.0, help="minimum live /nemesis/centroid rate (default 5 Hz)")
    args = ap.parse_args()

    def _on_term(_signum, _frame):
        raise KeyboardInterrupt()
    signal.signal(signal.SIGTERM, _on_term)

    settings = load_settings(args.settings, floor=args.floor, margin=args.margin)
    try:
        ok = run_preflight(settings, use_imu=not args.no_imu, wait_s=args.wait, sample_s=args.sample,
                           min_imu_hz=args.min_imu_hz, min_cam_hz=args.min_cam_hz)
    except KeyboardInterrupt:
        print("\n[preflight] interrupted.", flush=True)
        sys.exit(130)
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
