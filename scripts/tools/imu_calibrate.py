#!/usr/bin/env python3
"""Standalone IMU calibration & LoRa telemetry diagnostics tool.

Reads live IMU telemetry either directly from the USB serial LoRa receiver
(/dev/ttyACM* / /dev/ttyUSB* via pySerialTransfer) or from the ROS 2 topic
/nemesis/imu (--ros).

Capabilities:
  - Link health: packet rate (Hz), inter-packet jitter (p50/p95/max ms),
    packet drops, SerialTransfer CRC/payload/stop-byte errors, imu_ok/can_ok
    flags, and VESC motor CAN IDs / ERPM.
  - Stationary calibration (default 4s): gyro zero-rate bias (bx, by, bz),
    gyro RMS noise, quaternion norm & yaw drift health, linear accel bias/noise.
  - Interactive --turn-check mode: asks operator to rotate the robot ~90 deg
    counter-clockwise (left seen from above) and automatically determines
    `gyro_sign` (+1.0 or -1.0) and checks quaternion yaw vs integrated gyro
    consistency to recommend `yaw_source` ("orientation" vs "gyro").
  - Outputs a JSON diagnostic report and an exact `saw_policy.yaml` snippet.

Usage:
    .venv/bin/python scripts/tools/imu_calibrate.py
    .venv/bin/python scripts/tools/imu_calibrate.py --seconds 5 --turn-check
    .venv/bin/python scripts/tools/imu_calibrate.py --ros --seconds 4
    .venv/bin/python scripts/tools/imu_calibrate.py --port /dev/ttyACM0 --output logs/imu_calibration.json
"""

from __future__ import annotations

import argparse
import glob
import json
import math
import os
import select
import struct
import sys
import time
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Optional

import numpy as np

REPO_ROOT = os.path.normpath(os.path.join(os.path.dirname(os.path.realpath(__file__)), "..", ".."))
TELEMETRY_NODE_DIR = os.path.join(REPO_ROOT, "telemetry", "ros_node")
if TELEMETRY_NODE_DIR not in sys.path:
    sys.path.insert(0, TELEMETRY_NODE_DIR)
sys.path.insert(0, os.path.join(REPO_ROOT, "scripts"))
from test_exports import queue_files

try:
    from telemetry_packet import LEGACY_PACKET_SIZE, PACKET_SIZE, parse_packet as _base_parse_packet  # noqa: E402
except ImportError:
    _base_parse_packet = None
    LEGACY_PACKET_SIZE = struct.calcsize("<I10f")          # 44 bytes
    PACKET_SIZE = struct.calcsize("<BBHI10f4B4i")          # 68 bytes

PACKET_SIZE_ERPM = struct.calcsize("<I10ff")               # 48 bytes (Home telemetry_receiver_ros.py)


def parse_packet(data: bytes) -> Optional[dict]:
    """Decode 44-byte legacy, 48-byte ERPM (Home), or 68-byte v1 LoRa IMU packets."""
    if _base_parse_packet is not None:
        pkt = _base_parse_packet(data)
        if pkt is not None:
            return pkt
    n = len(data)
    if n in (LEGACY_PACKET_SIZE, PACKET_SIZE_ERPM):
        vals = struct.unpack("<I10f", data[:LEGACY_PACKET_SIZE])
        erpm = struct.unpack("<f", data[LEGACY_PACKET_SIZE:])[0] if n == PACKET_SIZE_ERPM else None
        motors = [{"id": 0, "erpm": int(round(erpm))}] if (erpm is not None and math.isfinite(erpm)) else []
        return {
            "protocol_version": 0,
            "timestamp_ms": vals[0],
            "status": {"imu_ok": None, "can_ok": None},
            "quaternion": {"w": vals[1], "x": vals[2], "y": vals[3], "z": vals[4]},
            "gyroscope": {"x": vals[5], "y": vals[6], "z": vals[7]},
            "accelerometer": {"x": vals[8], "y": vals[9], "z": vals[10]},
            "motors": motors,
        }
    if n == PACKET_SIZE:
        vals = struct.unpack("<BBHI10f4B4i", data)
        version, motor_count, flags, ts_ms = vals[:4]
        if version != 1 or motor_count > 4:
            return None
        imu_vals = vals[4:14]
        motors = [
            {"id": cid, "erpm": erpm}
            for cid, erpm in zip(vals[14:18], vals[18:22])
            if cid != 0xFF
        ]
        if len(motors) != motor_count:
            return None
        return {
            "protocol_version": version,
            "timestamp_ms": ts_ms,
            "status": {"imu_ok": bool(flags & 0x0001), "can_ok": bool(flags & 0x0002)},
            "quaternion": {"w": imu_vals[0], "x": imu_vals[1], "y": imu_vals[2], "z": imu_vals[3]},
            "gyroscope": {"x": imu_vals[4], "y": imu_vals[5], "z": imu_vals[6]},
            "accelerometer": {"x": imu_vals[7], "y": imu_vals[8], "z": imu_vals[9]},
            "motors": motors,
        }
    return None


def _wrap_rad(angle: float) -> float:
    return (angle + math.pi) % (2.0 * math.pi) - math.pi


def _quat_to_yaw_rad(w: float, x: float, y: float, z: float) -> float:
    siny_cosp = 2.0 * (w * z + x * y)
    cosy_cosp = 1.0 - 2.0 * (y * y + z * z)
    return math.atan2(siny_cosp, cosy_cosp)


def _find_serial_port() -> Optional[str]:
    env_port = os.environ.get("NEMESIS_IMU_PORT") or os.environ.get("TELEMETRY_PORT")
    if env_port:
        return env_port
    candidates = sorted(glob.glob("/dev/ttyACM*") + glob.glob("/dev/ttyUSB*"))
    return candidates[0] if candidates else None


@dataclass
class ImuSample:
    t_host: float
    t_dev_ms: Optional[float]
    qw: float
    qx: float
    qy: float
    qz: float
    gx: float
    gy: float
    gz: float
    ax: float
    ay: float
    az: float
    imu_ok: Optional[bool] = None
    can_ok: Optional[bool] = None
    protocol_version: Optional[int] = None
    motors: list[dict[str, int]] = field(default_factory=list)


@dataclass
class CaptureStats:
    samples: list[ImuSample] = field(default_factory=list)
    elapsed_s: float = 0.0
    crc_errors: int = 0
    payload_errors: int = 0
    stop_byte_errors: int = 0
    other_serial_errors: int = 0
    bad_sizes: dict[int, int] = field(default_factory=dict)
    non_finite_packets: int = 0

    @property
    def total_serial_errors(self) -> int:
        return (
            self.crc_errors
            + self.payload_errors
            + self.stop_byte_errors
            + self.other_serial_errors
        )


def _is_finite_sample(s: ImuSample) -> bool:
    return all(
        math.isfinite(v)
        for v in (s.qw, s.qx, s.qy, s.qz, s.gx, s.gy, s.gz, s.ax, s.ay, s.az)
    )


class SerialImuSource:
    """Live serial reader using pySerialTransfer and the shared telemetry decoder."""

    def __init__(self, port: str, baud: int = 115200, settle_s: float = 0.15):
        self.port = port
        self.baud = baud
        self.settle_s = settle_s
        self.link = None
        self._txfer = None

    def open(self) -> None:
        from pySerialTransfer import pySerialTransfer as txfer

        self._txfer = txfer
        self.link = txfer.SerialTransfer(
            self.port, baud=self.baud, restrict_ports=False, debug=False
        )
        if not self.link.open():
            raise RuntimeError(
                f"Could not open serial port {self.port} @ {self.baud} baud. "
                "Is another process (e.g. telemetry_receiver_ros.py) using it? "
                "If the ROS stack is running, pass --ros instead."
            )
        if self.settle_s > 0:
            time.sleep(self.settle_s)
        # Drain any stale buffered frames before starting timed capture
        t_drain = time.perf_counter()
        while time.perf_counter() - t_drain < 0.1:
            if not self.link.available():
                break

    def close(self) -> None:
        if self.link is not None:
            try:
                self.link.close()
            except Exception:
                pass
            self.link = None

    def capture(
        self,
        seconds: Optional[float] = None,
        stop_fn: Optional[Callable[[], bool]] = None,
        on_sample: Optional[Callable[[ImuSample, int], None]] = None,
    ) -> CaptureStats:
        assert self.link is not None and self._txfer is not None
        txfer = self._txfer
        stats = CaptureStats()
        t0 = time.perf_counter()
        try:
            while True:
                now = time.perf_counter()
                if seconds is not None and (now - t0) >= seconds:
                    break
                if stop_fn is not None and stop_fn():
                    break

                if not self.link.available():
                    st = self.link.status
                    if st.value < 0:
                        if st == txfer.Status.CRC_ERROR:
                            stats.crc_errors += 1
                        elif st == txfer.Status.PAYLOAD_ERROR:
                            stats.payload_errors += 1
                        elif st == txfer.Status.STOP_BYTE_ERROR:
                            stats.stop_byte_errors += 1
                        else:
                            stats.other_serial_errors += 1
                    time.sleep(0.0005)
                    continue

                sz = self.link.bytes_read
                payload = bytes(self.link.rx_buff[:sz])
                pkt = parse_packet(payload)
                if pkt is None:
                    if sz > 0:
                        stats.bad_sizes[sz] = stats.bad_sizes.get(sz, 0) + 1
                    continue

                q = pkt["quaternion"]
                g = pkt["gyroscope"]
                a = pkt["accelerometer"]
                st_flags = pkt["status"]
                sample = ImuSample(
                    t_host=time.perf_counter(),
                    t_dev_ms=float(pkt["timestamp_ms"]),
                    qw=float(q["w"]),
                    qx=float(q["x"]),
                    qy=float(q["y"]),
                    qz=float(q["z"]),
                    gx=float(g["x"]),
                    gy=float(g["y"]),
                    gz=float(g["z"]),
                    ax=float(a["x"]),
                    ay=float(a["y"]),
                    az=float(a["z"]),
                    imu_ok=None if st_flags["imu_ok"] is None else bool(st_flags["imu_ok"]),
                    can_ok=None if st_flags["can_ok"] is None else bool(st_flags["can_ok"]),
                    protocol_version=int(pkt["protocol_version"]),
                    motors=[{"id": int(m["id"]), "erpm": int(m["erpm"])} for m in pkt["motors"]],
                )
                if not _is_finite_sample(sample):
                    stats.non_finite_packets += 1
                    continue
                qnorm = math.sqrt(sample.qw ** 2 + sample.qx ** 2 + sample.qy ** 2 + sample.qz ** 2)
                if (
                    not (0.85 <= qnorm <= 1.15)
                    or max(abs(sample.gx), abs(sample.gy), abs(sample.gz)) > 40.0
                    or max(abs(sample.ax), abs(sample.ay), abs(sample.az)) > 250.0
                ):
                    stats.payload_errors += 1
                    continue
                stats.samples.append(sample)
                if on_sample is not None:
                    on_sample(sample, len(stats.samples))
        except KeyboardInterrupt:
            pass
        stats.elapsed_s = max(time.perf_counter() - t0, 1e-6)
        return stats


class RosImuSource:
    """Live ROS 2 subscriber reading /nemesis/imu and optional /nemesis/motor_erpm."""

    def __init__(self, topic: str = "/nemesis/imu", motor_topic: str = "/nemesis/motor_erpm"):
        self.topic = topic
        self.motor_topic = motor_topic
        self._rclpy = None
        self._node = None
        self._latest_motors: list[dict[str, int]] = []
        self._pending: list[ImuSample] = []
        self._non_finite = 0

    def open(self) -> None:
        try:
            import rclpy
            from rclpy.node import Node
            from sensor_msgs.msg import Imu
            from std_msgs.msg import Int32MultiArray
        except Exception as exc:
            raise RuntimeError(
                f"Could not import ROS 2 packages ({exc}). "
                "Source /opt/ros/jazzy/setup.bash or run via scripts/calibrate.sh."
            ) from exc

        self._rclpy = rclpy
        if not rclpy.ok():
            rclpy.init()
        node = Node("imu_calibrate_tool")

        def _on_motor(msg: Int32MultiArray) -> None:
            data = list(msg.data)
            motors = []
            for i in range(0, len(data) - 1, 2):
                motors.append({"id": int(data[i]), "erpm": int(data[i + 1])})
            self._latest_motors = motors

        def _on_imu(msg: Imu) -> None:
            stamp_ms = (msg.header.stamp.sec + 1e-9 * msg.header.stamp.nanosec) * 1000.0
            sample = ImuSample(
                t_host=time.perf_counter(),
                t_dev_ms=stamp_ms if stamp_ms > 0 else None,
                qw=float(msg.orientation.w),
                qx=float(msg.orientation.x),
                qy=float(msg.orientation.y),
                qz=float(msg.orientation.z),
                gx=float(msg.angular_velocity.x),
                gy=float(msg.angular_velocity.y),
                gz=float(msg.angular_velocity.z),
                ax=float(msg.linear_acceleration.x),
                ay=float(msg.linear_acceleration.y),
                az=float(msg.linear_acceleration.z),
                imu_ok=None,
                can_ok=None,
                protocol_version=None,
                motors=list(self._latest_motors),
            )
            if not _is_finite_sample(sample):
                self._non_finite += 1
                return
            self._pending.append(sample)

        node.create_subscription(Imu, self.topic, _on_imu, 50)
        node.create_subscription(Int32MultiArray, self.motor_topic, _on_motor, 20)
        self._node = node

    def close(self) -> None:
        if self._node is not None:
            try:
                self._node.destroy_node()
            except Exception:
                pass
            self._node = None
        if self._rclpy is not None and self._rclpy.ok():
            try:
                self._rclpy.shutdown()
            except Exception:
                pass

    def capture(
        self,
        seconds: Optional[float] = None,
        stop_fn: Optional[Callable[[], bool]] = None,
        on_sample: Optional[Callable[[ImuSample, int], None]] = None,
    ) -> CaptureStats:
        assert self._rclpy is not None and self._node is not None
        self._pending.clear()
        self._non_finite = 0
        stats = CaptureStats()
        t0 = time.perf_counter()
        try:
            while True:
                now = time.perf_counter()
                if seconds is not None and (now - t0) >= seconds:
                    break
                if stop_fn is not None and stop_fn():
                    break
                self._rclpy.spin_once(self._node, timeout_sec=0.01)
                if self._pending:
                    for sample in self._pending:
                        stats.samples.append(sample)
                        if on_sample is not None:
                            on_sample(sample, len(stats.samples))
                    self._pending.clear()
        except KeyboardInterrupt:
            pass
        stats.non_finite_packets = self._non_finite
        stats.elapsed_s = max(time.perf_counter() - t0, 1e-6)
        return stats


def analyze_stationary(stats: CaptureStats, min_hz: float) -> dict[str, Any]:
    """Compute link health, stationary gyro bias/noise, quat health, accel stats."""
    n = len(stats.samples)
    checks: list[dict[str, str]] = []

    if n == 0:
        return {
            "packet_count": 0,
            "elapsed_s": round(stats.elapsed_s, 3),
            "serial_errors": {
                "total": stats.total_serial_errors,
                "crc": stats.crc_errors,
                "payload": stats.payload_errors,
                "stop_byte": stats.stop_byte_errors,
                "other": stats.other_serial_errors,
                "bad_sizes": stats.bad_sizes,
                "non_finite": stats.non_finite_packets,
            },
            "checks": [
                {
                    "name": "packet_reception",
                    "status": "FAIL",
                    "detail": f"0 valid packets received in {stats.elapsed_s:.1f}s "
                    f"(serial_errors={stats.total_serial_errors}, bad_sizes={stats.bad_sizes})",
                }
            ],
        }

    t_host = np.array([s.t_host for s in stats.samples], dtype=np.float64)
    if n >= 2 and (t_host[-1] - t_host[0]) > 1e-6:
        dt_ms = np.diff(t_host) * 1000.0
        hz = float((n - 1) / (t_host[-1] - t_host[0]))
        dt_p50 = float(np.percentile(dt_ms, 50))
        dt_p95 = float(np.percentile(dt_ms, 95))
        dt_max = float(np.max(dt_ms))
        dt_min = float(np.min(dt_ms))
        dt_std = float(np.std(dt_ms))
        drop_thresh_ms = max(3.0 * dt_p50, 50.0)
        host_gap_drops = int(np.sum(dt_ms > drop_thresh_ms))
    else:
        hz = float(n / stats.elapsed_s)
        dt_p50 = dt_p95 = dt_max = dt_min = dt_std = 0.0
        host_gap_drops = 0

    # Device timestamp analysis
    dev_ts = [s.t_dev_ms for s in stats.samples if s.t_dev_ms is not None]
    ts_advancing = True
    ts_monotonic = True
    dev_dt_p50 = None
    dev_dt_max = None
    dev_est_drops = 0
    if len(dev_ts) >= 2:
        dev_arr = np.array(dev_ts, dtype=np.float64)
        dev_diffs = np.diff(dev_arr)
        ts_advancing = bool(dev_arr[-1] != dev_arr[0])
        ts_monotonic = bool(np.all(dev_diffs >= 0.0))
        pos_diffs = dev_diffs[dev_diffs > 0]
        if len(pos_diffs) > 0:
            dev_dt_p50 = float(np.percentile(pos_diffs, 50))
            dev_dt_max = float(np.max(pos_diffs))
            if dev_dt_p50 > 0:
                dev_est_drops = int(
                    np.sum(np.maximum(0, np.round(pos_diffs / dev_dt_p50).astype(int) - 1))
                )

    # Flags & motors
    imu_ok_vals = [s.imu_ok for s in stats.samples if s.imu_ok is not None]
    can_ok_vals = [s.can_ok for s in stats.samples if s.can_ok is not None]
    imu_ok_ratio = (sum(imu_ok_vals) / len(imu_ok_vals)) if imu_ok_vals else None
    can_ok_ratio = (sum(can_ok_vals) / len(can_ok_vals)) if can_ok_vals else None
    versions = sorted({s.protocol_version for s in stats.samples if s.protocol_version is not None})

    motor_erpm: dict[int, list[int]] = {}
    for s in stats.samples:
        for m in s.motors:
            motor_erpm.setdefault(m["id"], []).append(m["erpm"])
    motors_summary = {
        str(cid): {
            "samples": len(vals),
            "min_erpm": int(min(vals)),
            "mean_erpm": round(float(np.mean(vals)), 1),
            "max_erpm": int(max(vals)),
        }
        for cid, vals in sorted(motor_erpm.items())
    }

    # Gyro, quat, accel arrays
    gyro = np.array([[s.gx, s.gy, s.gz] for s in stats.samples], dtype=np.float64)
    accel = np.array([[s.ax, s.ay, s.az] for s in stats.samples], dtype=np.float64)
    quats = np.array([[s.qw, s.qx, s.qy, s.qz] for s in stats.samples], dtype=np.float64)

    gyro_bias = np.mean(gyro, axis=0)
    gyro_rms = np.std(gyro, axis=0)
    accel_mean = np.mean(accel, axis=0)
    accel_rms = np.std(accel, axis=0)
    accel_norms = np.linalg.norm(accel, axis=1)

    q_norms = np.linalg.norm(quats, axis=1)
    q_valid_mask = (q_norms > 0.9) & (q_norms < 1.1)
    q_valid_ratio = float(np.mean(q_valid_mask))

    yaws = np.array([_quat_to_yaw_rad(q[0], q[1], q[2], q[3]) for q in quats], dtype=np.float64)
    if n >= 2:
        unwrapped_yaw = np.zeros(n, dtype=np.float64)
        for i in range(1, n):
            unwrapped_yaw[i] = unwrapped_yaw[i - 1] + _wrap_rad(float(yaws[i] - yaws[i - 1]))
        yaw_excursion_deg = float(math.degrees(np.max(unwrapped_yaw) - np.min(unwrapped_yaw)))
        yaw_drift_deg = float(math.degrees(unwrapped_yaw[-1] - unwrapped_yaw[0]))
        span_s = max(float(t_host[-1] - t_host[0]), 1e-6)
        yaw_drift_deg_s = yaw_drift_deg / span_s
    else:
        yaw_excursion_deg = 0.0
        yaw_drift_deg = 0.0
        yaw_drift_deg_s = 0.0

    # --- Evaluation Checks ---
    # 1. Packet rate
    if hz >= min_hz:
        checks.append({"name": "packet_rate", "status": "PASS", "detail": f"{hz:.1f} Hz (>= {min_hz:.0f} Hz)"})
    elif hz >= min_hz * 0.5:
        checks.append({"name": "packet_rate", "status": "WARN", "detail": f"{hz:.1f} Hz (low; expected >= {min_hz:.0f} Hz)"})
    else:
        checks.append({"name": "packet_rate", "status": "FAIL", "detail": f"{hz:.1f} Hz (too slow; expected >= {min_hz:.0f} Hz)"})

    # 2. Jitter & drops
    if dt_max <= 150.0 and stats.total_serial_errors == 0 and host_gap_drops == 0:
        checks.append({
            "name": "link_jitter_drops",
            "status": "PASS",
            "detail": f"p50={dt_p50:.1f}ms p95={dt_p95:.1f}ms max={dt_max:.1f}ms, errors=0, gaps=0",
        })
    elif dt_max <= 400.0:
        checks.append({
            "name": "link_jitter_drops",
            "status": "WARN",
            "detail": f"p50={dt_p50:.1f}ms p95={dt_p95:.1f}ms max={dt_max:.1f}ms, "
            f"serial_errors={stats.total_serial_errors}, host_gaps={host_gap_drops}, dev_drops={dev_est_drops}",
        })
    else:
        checks.append({
            "name": "link_jitter_drops",
            "status": "FAIL",
            "detail": f"Severe gap max={dt_max:.1f}ms (p50={dt_p50:.1f}ms p95={dt_p95:.1f}ms), "
            f"serial_errors={stats.total_serial_errors}, host_gaps={host_gap_drops}",
        })

    # 3. Timestamp advancing
    if len(dev_ts) >= 2:
        if not ts_advancing:
            checks.append({"name": "timestamp_health", "status": "FAIL", "detail": "Packet timestamp did not advance (IMU transmitter frozen!)"})
        elif not ts_monotonic:
            checks.append({"name": "timestamp_health", "status": "WARN", "detail": "Non-monotonic packet timestamps observed (reset or wrap?)"})
        else:
            checks.append({"name": "timestamp_health", "status": "PASS", "detail": f"Advancing monotonically (dev dt p50={dev_dt_p50 or 0.0:.1f}ms)"})

    # 4. imu_ok / can_ok flags
    if imu_ok_ratio is not None:
        if imu_ok_ratio >= 0.99:
            checks.append({"name": "imu_ok_flag", "status": "PASS", "detail": f"imu_ok=True on {imu_ok_ratio * 100:.1f}% of packets"})
        elif imu_ok_ratio > 0.0:
            checks.append({"name": "imu_ok_flag", "status": "WARN", "detail": f"imu_ok intermittent ({imu_ok_ratio * 100:.1f}%)"})
        else:
            checks.append({"name": "imu_ok_flag", "status": "FAIL", "detail": "imu_ok=False on all packets (check IMU wiring on robot!)"})

    if can_ok_ratio is not None:
        if can_ok_ratio >= 0.99:
            checks.append({"name": "can_ok_flag", "status": "PASS", "detail": f"can_ok=True ({len(motors_summary)} VESC CAN ID(s) seen)"})
        else:
            checks.append({"name": "can_ok_flag", "status": "WARN", "detail": f"can_ok={can_ok_ratio * 100:.1f}% (normal if VESC power is off on bench)"})

    # 5. Quaternion norm health
    if q_valid_ratio >= 0.99:
        checks.append({
            "name": "quaternion_norm",
            "status": "PASS",
            "detail": f"|q| mean={float(np.mean(q_norms)):.4f} (min={float(np.min(q_norms)):.4f}, max={float(np.max(q_norms)):.4f}), "
            f"stationary yaw drift={yaw_drift_deg:+.2f} deg",
        })
    elif q_valid_ratio > 0.0:
        checks.append({
            "name": "quaternion_norm",
            "status": "WARN",
            "detail": f"Only {q_valid_ratio * 100:.1f}% of quaternions inside (0.9, 1.1); mean |q|={float(np.mean(q_norms)):.4f}",
        })
    else:
        checks.append({
            "name": "quaternion_norm",
            "status": "WARN",
            "detail": f"Quaternion norm invalid (mean |q|={float(np.mean(q_norms)):.4f}); must use yaw_source='gyro'",
        })

    # 6. Stationary gyro bias & noise
    bz = float(gyro_bias[2])
    sz = float(gyro_rms[2])
    if abs(bz) > 0.5:
        checks.append({
            "name": "gyro_stationary",
            "status": "FAIL",
            "detail": f"|bz|={abs(bz):.4f} rad/s is huge! Check if robot moved or if IMU outputs deg/s instead of rad/s.",
        })
    elif sz > 0.08 or yaw_excursion_deg > 5.0:
        checks.append({
            "name": "gyro_stationary",
            "status": "WARN",
            "detail": f"High motion/noise during stationary phase: bz={bz:+.5f} rad/s, rms_z={sz:.5f} rad/s, yaw_range={yaw_excursion_deg:.2f} deg",
        })
    elif abs(bz) > 0.05:
        checks.append({
            "name": "gyro_stationary",
            "status": "WARN",
            "detail": f"Elevated gyro Z bias: bz={bz:+.5f} rad/s ({math.degrees(bz):+.2f} deg/s), rms_z={sz:.5f} rad/s",
        })
    else:
        checks.append({
            "name": "gyro_stationary",
            "status": "PASS",
            "detail": f"bias=({gyro_bias[0]:+.5f}, {gyro_bias[1]:+.5f}, {gyro_bias[2]:+.5f}) rad/s, "
            f"rms=({gyro_rms[0]:.5f}, {gyro_rms[1]:.5f}, {gyro_rms[2]:.5f}) rad/s",
        })

    # 7. Accel sanity
    a_norm_mean = float(np.mean(accel_norms))
    if 8.5 <= a_norm_mean <= 11.2:
        accel_mode = "m/s^2 (includes gravity ~9.81)"
    elif 0.85 <= a_norm_mean <= 1.15:
        accel_mode = "g-units (~1.0 g)"
    elif a_norm_mean < 1.5:
        accel_mode = "gravity-removed linear accel (~0)"
    else:
        accel_mode = f"unexpected magnitude ({a_norm_mean:.2f})"
    checks.append({
        "name": "accelerometer",
        "status": "PASS" if "unexpected" not in accel_mode else "WARN",
        "detail": f"mean=({accel_mean[0]:+.3f}, {accel_mean[1]:+.3f}, {accel_mean[2]:+.3f}), "
        f"rms=({accel_rms[0]:.4f}, {accel_rms[1]:.4f}, {accel_rms[2]:.4f}), |a|={a_norm_mean:.3f} [{accel_mode}]",
    })

    # Warn if motors spinning during stationary calibration
    spinning = [cid for cid, info in motors_summary.items() if abs(info["max_erpm"]) > 200 or abs(info["min_erpm"]) > 200]
    if spinning:
        checks.append({
            "name": "motors_idle",
            "status": "WARN",
            "detail": f"Motors reported non-zero ERPM during stationary calibration: CAN IDs {spinning}",
        })

    return {
        "packet_count": n,
        "elapsed_s": round(stats.elapsed_s, 3),
        "protocol_versions": versions,
        "rate_hz": round(hz, 2),
        "inter_packet_ms": {
            "min": round(dt_min, 2),
            "p50": round(dt_p50, 2),
            "p95": round(dt_p95, 2),
            "max": round(dt_max, 2),
            "std": round(dt_std, 2),
        },
        "drops_and_errors": {
            "host_gap_drops": host_gap_drops,
            "dev_est_drops": dev_est_drops,
            "timestamp_advancing": ts_advancing,
            "timestamp_monotonic": ts_monotonic,
            "dev_dt_p50_ms": round(dev_dt_p50, 2) if dev_dt_p50 is not None else None,
            "dev_dt_max_ms": round(dev_dt_max, 2) if dev_dt_max is not None else None,
            "serial_errors_total": stats.total_serial_errors,
            "crc_errors": stats.crc_errors,
            "payload_errors": stats.payload_errors,
            "stop_byte_errors": stats.stop_byte_errors,
            "other_serial_errors": stats.other_serial_errors,
            "bad_sizes": stats.bad_sizes,
            "non_finite_packets": stats.non_finite_packets,
        },
        "status_flags": {
            "imu_ok_ratio": round(imu_ok_ratio, 4) if imu_ok_ratio is not None else None,
            "can_ok_ratio": round(can_ok_ratio, 4) if can_ok_ratio is not None else None,
        },
        "motors": motors_summary,
        "gyro_rad_s": {
            "bias": [round(float(v), 6) for v in gyro_bias],
            "bias_deg_s": [round(float(math.degrees(v)), 4) for v in gyro_bias],
            "rms_noise": [round(float(v), 6) for v in gyro_rms],
            "rms_noise_deg_s": [round(float(math.degrees(v)), 4) for v in gyro_rms],
        },
        "quaternion": {
            "norm_min": round(float(np.min(q_norms)), 5),
            "norm_mean": round(float(np.mean(q_norms)), 5),
            "norm_max": round(float(np.max(q_norms)), 5),
            "valid_ratio": round(q_valid_ratio, 4),
            "stationary_yaw_excursion_deg": round(yaw_excursion_deg, 3),
            "stationary_yaw_drift_deg": round(yaw_drift_deg, 3),
            "stationary_yaw_drift_deg_s": round(yaw_drift_deg_s, 4),
        },
        "accelerometer": {
            "mean": [round(float(v), 5) for v in accel_mean],
            "rms_noise": [round(float(v), 5) for v in accel_rms],
            "norm_mean": round(a_norm_mean, 4),
            "norm_std": round(float(np.std(accel_norms)), 4),
            "mode_guess": accel_mode,
        },
        "checks": checks,
    }


def run_turn_check(
    source: SerialImuSource | RosImuSource,
    gyro_bias_z: float,
    turn_seconds: float,
    quiet: bool = False,
) -> dict[str, Any]:
    """Interactive ~90 deg counter-clockwise turn check for gyro_sign & yaw_source."""
    if not quiet:
        print()
        print("=" * 68)
        print("INTERACTIVE 90-DEGREE TURN CHECK (CCW = LEFT SEEN FROM ABOVE)")
        print("=" * 68)
        print("1. Place the robot flat on the floor/bench pointing forward.")
        if turn_seconds > 0:
            print(f"2. Recording will run for {turn_seconds:.1f}s.")
            print("   Smoothly rotate the robot ~90 deg COUNTER-CLOCKWISE (LEFT from above).")
        else:
            print("2. Press ENTER to start recording, smoothly rotate the robot ~90 deg")
            print("   COUNTER-CLOCKWISE (LEFT seen from above), then press ENTER to stop.")

    is_tty = sys.stdin.isatty()
    if turn_seconds <= 0 and not is_tty:
        turn_seconds = 6.0
        if not quiet:
            print(f"(Non-interactive stdin detected: using fixed {turn_seconds:.1f}s window.)")

    if turn_seconds <= 0 and is_tty:
        try:
            input("Press ENTER to begin turn capture... ")
        except EOFError:
            turn_seconds = 6.0

    if not quiet:
        if turn_seconds > 0:
            print(f">>> Rotate robot ~90 deg COUNTER-CLOCKWISE now ({turn_seconds:.1f}s)...")
        else:
            print(">>> Recording! Rotate robot ~90 deg COUNTER-CLOCKWISE, then press ENTER...")

    def _enter_pressed() -> bool:
        if turn_seconds > 0 or not is_tty:
            return False
        ready, _, _ = select.select([sys.stdin], [], [], 0.0)
        if ready:
            sys.stdin.readline()
            return True
        return False

    last_print = [time.perf_counter()]
    yaw_acc = [0.0]
    prev_t = [None]
    prev_gz = [None]

    def _progress(s: ImuSample, count: int) -> None:
        if prev_t[0] is not None and prev_gz[0] is not None:
            dt = max(0.0, min(s.t_host - prev_t[0], 0.25))
            yaw_acc[0] += 0.5 * ((prev_gz[0] - gyro_bias_z) + (s.gz - gyro_bias_z)) * dt
        prev_t[0] = s.t_host
        prev_gz[0] = s.gz
        now = time.perf_counter()
        if not quiet and (now - last_print[0]) >= 0.25:
            last_print[0] = now
            q_yaw_deg = math.degrees(_quat_to_yaw_rad(s.qw, s.qx, s.qy, s.qz))
            print(
                f"\r  samples={count:4d}  gz={s.gz:+.3f} rad/s  "
                f"int_gyro={math.degrees(yaw_acc[0]):+6.1f} deg  quat_yaw={q_yaw_deg:+6.1f} deg   ",
                end="",
                flush=True,
            )

    stats = source.capture(
        seconds=turn_seconds if turn_seconds > 0 else 60.0,
        stop_fn=_enter_pressed,
        on_sample=_progress,
    )
    if not quiet:
        print()

    n = len(stats.samples)
    if n < 5:
        return {
            "status": "FAIL",
            "detail": f"Only {n} samples captured during turn check.",
            "packet_count": n,
        }

    # Integrate gyro z (trapezoidal, bias-subtracted and raw) and unwrap quaternion yaw
    dyaw_gyro = 0.0
    dyaw_gyro_raw = 0.0
    dyaw_quat = 0.0
    quat_valid_count = 0
    peak_gz = 0.0
    for i, s in enumerate(stats.samples):
        peak_gz = max(peak_gz, abs(s.gz))
        qn = math.sqrt(s.qw * s.qw + s.qx * s.qx + s.qy * s.qy + s.qz * s.qz)
        if 0.9 < qn < 1.1:
            quat_valid_count += 1
        if i == 0:
            prev_q_yaw = _quat_to_yaw_rad(s.qw, s.qx, s.qy, s.qz)
            continue
        prev = stats.samples[i - 1]
        dt = max(0.0, min(s.t_host - prev.t_host, 0.25))
        dyaw_gyro += 0.5 * ((prev.gz - gyro_bias_z) + (s.gz - gyro_bias_z)) * dt
        dyaw_gyro_raw += 0.5 * (prev.gz + s.gz) * dt
        cur_q_yaw = _quat_to_yaw_rad(s.qw, s.qx, s.qy, s.qz)
        dyaw_quat += _wrap_rad(cur_q_yaw - prev_q_yaw)
        prev_q_yaw = cur_q_yaw

    dyaw_gyro_deg = math.degrees(dyaw_gyro)
    dyaw_gyro_raw_deg = math.degrees(dyaw_gyro_raw)
    dyaw_quat_deg = math.degrees(dyaw_quat)
    quat_valid_ratio = quat_valid_count / n

    # Check for deg/s unit error (a 90 deg turn in deg/s treated as rad/s gives ~5157 deg!)
    units_suspect = abs(dyaw_gyro_deg) > 1000.0
    small_turn = abs(dyaw_gyro_deg) < 20.0

    gyro_sign: Optional[float] = None
    recommended_yaw_source: Optional[str] = None
    notes: list[str] = []
    status = "PASS"

    if units_suspect:
        status = "FAIL"
        notes.append(
            f"Integrated gyro is {dyaw_gyro_deg:+.1f} deg for a ~90 deg turn! "
            "Firmware is likely sending deg/s instead of rad/s (factor of 57.3x)."
        )
    elif small_turn:
        status = "WARN"
        notes.append(
            f"Integrated gyro rotation was only {dyaw_gyro_deg:+.1f} deg (< 20 deg). "
            "Rotate further (~90 deg CCW) to determine gyro_sign reliably."
        )
        if abs(dyaw_quat_deg) >= 20.0 and quat_valid_ratio >= 0.9:
            gyro_sign = 1.0 if dyaw_quat_deg > 0 else -1.0
            notes.append(f"Quaternion yaw moved {dyaw_quat_deg:+.1f} deg (suggests gyro_sign={gyro_sign}).")
    else:
        gyro_sign = 1.0 if dyaw_gyro_deg > 0 else -1.0
        notes.append(
            f"CCW rotation produced integrated gyro = {dyaw_gyro_deg:+.1f} deg -> gyro_sign: {gyro_sign:.1f}"
        )

    # Check quaternion vs gyro consistency (remember saw_policy.py applies gyro_sign to BOTH!)
    quat_agrees = False
    diff_deg = abs(dyaw_quat_deg - dyaw_gyro_deg)
    if quat_valid_ratio < 0.9:
        recommended_yaw_source = "gyro"
        notes.append("Quaternion norm invalid during turn -> recommend yaw_source: 'gyro'.")
        if status == "PASS":
            status = "WARN"
    elif not small_turn and not units_suspect:
        same_sign = (dyaw_quat_deg * dyaw_gyro_deg) > 0
        tol_deg = max(15.0, 0.25 * abs(dyaw_gyro_deg))
        if same_sign and diff_deg <= tol_deg:
            quat_agrees = True
            recommended_yaw_source = "orientation"
            notes.append(
                f"Quaternion yaw ({dyaw_quat_deg:+.1f} deg) matches integrated gyro ({dyaw_gyro_deg:+.1f} deg), "
                f"diff={diff_deg:.1f} deg -> recommend yaw_source: 'orientation'."
            )
        elif not same_sign and abs(dyaw_quat_deg) >= 20.0:
            recommended_yaw_source = "gyro"
            status = "WARN"
            notes.append(
                f"SIGN MISMATCH! Quaternion yaw ({dyaw_quat_deg:+.1f} deg) and gyro ({dyaw_gyro_deg:+.1f} deg) "
                "have OPPOSITE signs. saw_policy.py applies gyro_sign to BOTH; fix IMU frame or use yaw_source: 'gyro'."
            )
        else:
            recommended_yaw_source = "gyro"
            status = "WARN"
            notes.append(
                f"Quaternion yaw ({dyaw_quat_deg:+.1f} deg) disagrees with integrated gyro ({dyaw_gyro_deg:+.1f} deg), "
                f"diff={diff_deg:.1f} deg -> recommend yaw_source: 'gyro' until sensor fusion is verified."
            )

    return {
        "status": status,
        "packet_count": n,
        "elapsed_s": round(stats.elapsed_s, 2),
        "integrated_gyro_deg": round(dyaw_gyro_deg, 2),
        "integrated_gyro_raw_deg": round(dyaw_gyro_raw_deg, 2),
        "quaternion_dyaw_deg": round(dyaw_quat_deg, 2),
        "quat_vs_gyro_diff_deg": round(diff_deg, 2),
        "quat_agrees_with_gyro": quat_agrees,
        "peak_gyro_z_rad_s": round(peak_gz, 4),
        "determined_gyro_sign": gyro_sign,
        "recommended_yaw_source": recommended_yaw_source,
        "notes": notes,
    }


def build_recommendations(
    stationary: dict[str, Any], turn: Optional[dict[str, Any]]
) -> dict[str, Any]:
    """Derive exact saw_policy.yaml parameters from diagnostics."""
    # gyro_sign
    if turn and turn.get("determined_gyro_sign") is not None:
        gyro_sign = float(turn["determined_gyro_sign"])
        gyro_sign_source = "measured via --turn-check"
    else:
        gyro_sign = 1.0
        gyro_sign_source = "default (run with --turn-check to verify)"

    # yaw_source
    q_valid = stationary.get("quaternion", {}).get("valid_ratio", 0.0)
    if turn and turn.get("recommended_yaw_source"):
        yaw_source = str(turn["recommended_yaw_source"])
    elif q_valid >= 0.99:
        yaw_source = "orientation"
    else:
        yaw_source = "gyro"

    # stale_s: keep >= 0.5s and <= 1.5s, comfortably above 3x max observed gap & 10 packet periods
    hz = float(stationary.get("rate_hz") or 20.0)
    max_gap_s = float(stationary.get("inter_packet_ms", {}).get("max", 50.0)) / 1000.0
    raw_stale = max(0.5, 10.0 / max(hz, 1.0), 3.0 * max_gap_s)
    # Round up to nearest 0.1s and cap at 1.5s (default in saw_policy.yaml is 1.0s)
    stale_s = min(1.5, max(0.5, math.ceil(raw_stale * 10.0) / 10.0))
    if stale_s < 1.0 and max_gap_s < 0.25:
        stale_s = 1.0 if hz < 30.0 else 0.5

    yaml_snippet = (
        f'yaw_source: "{yaw_source}"   # orientation: fused quat yaw; gyro: integrate angular_velocity.z\n'
        f"gyro_sign: {gyro_sign:.1f}              # {gyro_sign_source}\n"
        f"stale_s: {stale_s:.1f}                # measured {hz:.1f} Hz, max gap {max_gap_s * 1000.0:.0f} ms"
    )
    return {
        "yaw_source": yaw_source,
        "gyro_sign": gyro_sign,
        "gyro_sign_verified": bool(turn and turn.get("determined_gyro_sign") is not None),
        "stale_s": stale_s,
        "saw_policy_yaml_snippet": yaml_snippet,
    }


def print_report(report: dict[str, Any]) -> None:
    src = report["source"]
    stat = report["stationary"]
    print()
    print("=" * 68)
    print(f"IMU CALIBRATION & TELEMETRY REPORT  ({src['mode']}: {src['target']})")
    print("=" * 68)

    if stat["packet_count"] == 0:
        for c in stat["checks"]:
            print(f"  [{c['status']:4s}] {c['name']}: {c['detail']}")
        return

    print(
        f"Packets : {stat['packet_count']} in {stat['elapsed_s']:.2f}s "
        f"({stat['rate_hz']:.1f} Hz)  |  protocol={stat['protocol_versions'] or 'ROS'}"
    )
    ip = stat["inter_packet_ms"]
    de = stat["drops_and_errors"]
    print(
        f"Timing  : p50={ip['p50']:.1f}ms  p95={ip['p95']:.1f}ms  max={ip['max']:.1f}ms  std={ip['std']:.1f}ms"
    )
    print(
        f"Errors  : serial={de['serial_errors_total']} (crc={de['crc_errors']} payload={de['payload_errors']} "
        f"stop={de['stop_byte_errors']})  bad_sizes={de['bad_sizes'] or 0}  "
        f"host_gaps={de['host_gap_drops']}  dev_drops={de['dev_est_drops']}"
    )
    sf = stat["status_flags"]
    if sf["imu_ok_ratio"] is not None:
        print(
            f"Flags   : imu_ok={sf['imu_ok_ratio']*100:.1f}%  can_ok={(sf['can_ok_ratio'] or 0.0)*100:.1f}%"
        )
    if stat["motors"]:
        m_str = ", ".join(
            f"ID{cid}: erpm=[{info['min_erpm']}..{info['max_erpm']}] (mean {info['mean_erpm']})"
            for cid, info in stat["motors"].items()
        )
        print(f"Motors  : {m_str}")
    else:
        print("Motors  : none reported")

    g = stat["gyro_rad_s"]
    print(
        f"Gyro    : bias=({g['bias'][0]:+.5f}, {g['bias'][1]:+.5f}, {g['bias'][2]:+.5f}) rad/s  "
        f"[bz={g['bias_deg_s'][2]:+.3f} deg/s]"
    )
    print(
        f"          rms =({g['rms_noise'][0]:.5f}, {g['rms_noise'][1]:.5f}, {g['rms_noise'][2]:.5f}) rad/s  "
        f"[sz={g['rms_noise_deg_s'][2]:.3f} deg/s]"
    )
    q = stat["quaternion"]
    print(
        f"Quat    : |q|={q['norm_mean']:.4f} [{q['norm_min']:.4f}..{q['norm_max']:.4f}]  "
        f"valid={q['valid_ratio']*100:.1f}%  drift={q['stationary_yaw_drift_deg']:+.2f} deg "
        f"({q['stationary_yaw_drift_deg_s']:+.3f} deg/s)"
    )
    a = stat["accelerometer"]
    print(
        f"Accel   : mean=({a['mean'][0]:+.3f}, {a['mean'][1]:+.3f}, {a['mean'][2]:+.3f})  "
        f"rms=({a['rms_noise'][0]:.4f}, {a['rms_noise'][1]:.4f}, {a['rms_noise'][2]:.4f})  "
        f"|a|={a['norm_mean']:.3f} ({a['mode_guess']})"
    )

    print("\nChecks:")
    for c in stat["checks"]:
        print(f"  [{c['status']:4s}] {c['name']:18s} {c['detail']}")

    turn = report.get("turn_check")
    if turn:
        print("\nTurn Check (90 deg CCW):")
        print(
            f"  [{turn['status']:4s}] gyro_int={turn.get('integrated_gyro_deg', 0):+.1f} deg  "
            f"quat_dyaw={turn.get('quaternion_dyaw_deg', 0):+.1f} deg  "
            f"diff={turn.get('quat_vs_gyro_diff_deg', 0):.1f} deg  "
            f"peak_gz={turn.get('peak_gyro_z_rad_s', 0):.2f} rad/s"
        )
        for note in turn.get("notes", []):
            print(f"         -> {note}")

    rec = report.get("recommendations")
    if rec:
        print("\nSuggested nemesis_policy_engine/config/saw_policy.yaml snippet:")
        print("  (Also mirror yaw_source and gyro_sign in SIM2REAL/settings.yaml)")
        for line in rec["saw_policy_yaml_snippet"].splitlines():
            print(f"    {line}")

    print("-" * 68)
    print(f"OVERALL: {report['overall_status']}")


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(
        description="Standalone IMU calibration, telemetry diagnostics & gyro_sign verification.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    ap.add_argument(
        "--port",
        default=None,
        help="USB serial device (default: $TELEMETRY_PORT or auto-detect /dev/ttyACM* / /dev/ttyUSB*)",
    )
    ap.add_argument("--baud", type=int, default=115200, help="Serial baud rate (default: 115200)")
    ap.add_argument(
        "--ros",
        action="store_true",
        help="Read from ROS 2 /nemesis/imu instead of opening USB serial directly",
    )
    ap.add_argument("--topic", default="/nemesis/imu", help="ROS IMU topic (default: /nemesis/imu)")
    ap.add_argument(
        "--motor-topic",
        default="/nemesis/motor_erpm",
        help="ROS motor ERPM topic (default: /nemesis/motor_erpm)",
    )
    ap.add_argument(
        "--seconds",
        type=float,
        default=4.0,
        help="Stationary calibration window in seconds (default: 4.0)",
    )
    ap.add_argument(
        "--turn-check",
        action="store_true",
        help="Run interactive ~90 deg CCW rotation check to verify gyro_sign and yaw_source",
    )
    ap.add_argument(
        "--turn-seconds",
        type=float,
        default=0.0,
        help="Fixed duration for --turn-check (0 = wait for Enter key)",
    )
    ap.add_argument(
        "--min-hz",
        type=float,
        default=15.0,
        help="Minimum acceptable IMU packet rate in Hz (default: 15.0)",
    )
    ap.add_argument("--json", action="store_true", help="Print full JSON report to stdout")
    ap.add_argument("--output", default=None, help="Write JSON report to this path")
    ap.add_argument("--strict", action="store_true", help="Exit non-zero on WARN as well as FAIL")
    return ap.parse_args()


def main() -> int:
    args = parse_args()
    quiet = args.json

    source: SerialImuSource | RosImuSource
    if args.ros:
        source_meta = {"mode": "ros", "target": args.topic}
        source = RosImuSource(topic=args.topic, motor_topic=args.motor_topic)
    else:
        port = args.port or _find_serial_port()
        if not port:
            msg = (
                "FAIL  No /dev/ttyACM* or /dev/ttyUSB* LoRa receiver found.\n"
                "      Plug in the USB LoRa telemetry receiver (or pass --port /dev/ttyACM0),\n"
                "      or pass --ros if telemetry_receiver_ros.py is already running."
            )
            if args.json:
                print(
                    json.dumps(
                        {
                            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
                            "overall_status": "FAIL",
                            "error": "No /dev/ttyACM* or /dev/ttyUSB* serial device found.",
                        },
                        indent=2,
                    )
                )
            else:
                print(msg)
            return 1
        source_meta = {"mode": "serial", "target": f"{port}@{args.baud}"}
        source = SerialImuSource(port=port, baud=args.baud)

    try:
        source.open()
    except Exception as exc:
        if args.json:
            print(
                json.dumps(
                    {
                        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
                        "source": source_meta,
                        "overall_status": "FAIL",
                        "error": str(exc),
                    },
                    indent=2,
                )
            )
        else:
            print(f"FAIL  {exc}")
        return 1

    try:
        if not quiet:
            print(
                f"[IMU] Stationary calibration ({args.seconds:.1f}s) on {source_meta['target']} "
                "— keep the robot completely STILL..."
            )
        last_dot = [time.perf_counter()]

        def _on_stat(s: ImuSample, count: int) -> None:
            now = time.perf_counter()
            if not quiet and (count == 1 or now - last_dot[0] >= 0.5):
                last_dot[0] = now
                yaw_deg = math.degrees(_quat_to_yaw_rad(s.qw, s.qx, s.qy, s.qz))
                print(
                    f"  pkt #{count:4d}  yaw={yaw_deg:+6.1f} deg  "
                    f"g=[{s.gx:+.3f}, {s.gy:+.3f}, {s.gz:+.3f}] rad/s  "
                    f"imu_ok={s.imu_ok}"
                )

        stat_capture = source.capture(seconds=args.seconds, on_sample=_on_stat)
        stationary = analyze_stationary(stat_capture, min_hz=args.min_hz)

        turn_result = None
        if args.turn_check and stationary["packet_count"] > 0:
            bz = float(stationary["gyro_rad_s"]["bias"][2])
            turn_result = run_turn_check(
                source, gyro_bias_z=bz, turn_seconds=args.turn_seconds, quiet=quiet
            )
    finally:
        source.close()

    recommendations = (
        build_recommendations(stationary, turn_result) if stationary["packet_count"] > 0 else None
    )

    statuses = [c["status"] for c in stationary["checks"]]
    if turn_result is not None:
        statuses.append(turn_result["status"])

    if "FAIL" in statuses:
        overall = "FAIL"
    elif "WARN" in statuses:
        overall = "WARN"
    else:
        overall = "PASS"

    report: dict[str, Any] = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "source": source_meta,
        "overall_status": overall,
        "stationary": stationary,
        "turn_check": turn_result,
        "recommendations": recommendations,
    }

    if args.output:
        out_path = Path(args.output)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(report, indent=2) + "\n")
        queue_files("diagnostics", out_path, [out_path])
        if not quiet:
            print(f"\nSaved JSON report -> {out_path}")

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
