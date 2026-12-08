#!/usr/bin/env python3
"""Non-blocking IMU logger + video frame synchronizer for camera recordings.

Automatically discovers the Nemesis LoRa IMU receiver:
  1. Direct USB serial (/dev/ttyACM*, /dev/ttyUSB*, or NEMESIS_IMU_PORT) via
     pySerialTransfer + telemetry_packet.parse_packet (supports 68B v1 and 44B/48B legacy).
  2. Automatic ROS 2 fallback (/nemesis/imu + /nemesis/motor_erpm) if the serial port
     is already owned by telemetry_receiver_ros.py (or when source="ros").

Writes:
  - <dir>/imu.csv            Raw timestamped IMU stream (same time.time() clock as frames.csv)
  - <dir>/synced_frames.csv  Per-frame video + interpolated IMU table generated on close()
  - <dir>/recording_meta.json Sync coverage & sensor summary

Can also sync an existing recording folder offline:
    python nemesis_dashboard/backend/imu_recorder.py --sync <recording_dir>
"""

from __future__ import annotations

import argparse
from collections import deque
import csv
import glob
import json
import logging
import math
import os
from pathlib import Path
import sys
import threading
import time
from typing import Any, Callable, Dict, List, Optional, Tuple

log = logging.getLogger("nemesis.imu_recorder")

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "scripts"))
from test_exports import queue_files
_TELEM_DIR = REPO_ROOT / "telemetry" / "ros_node"
if str(_TELEM_DIR) not in sys.path:
    sys.path.insert(0, str(_TELEM_DIR))

try:
    from telemetry_packet import parse_packet as _parse_telemetry_packet
except Exception:  # pragma: no cover
    _parse_telemetry_packet = None

IMU_CSV_HEADER = (
    "t,t_rx,dev_ts_ms,imu_ok,can_ok,qw,qx,qy,qz,yaw_deg,gx,gy,gz,ax,ay,az,motors\n"
)
SYNCED_CSV_HEADER = (
    "frame,t,t_rel_s,video_t_s,imu_dt_ms,imu_valid,qw,qx,qy,qz,yaw_deg,gx,gy,gz,ax,ay,az,motors\n"
)

# Lever-arm offset matching telemetry_receiver_ros.py (+x fwd, +y left, meters)
IMU_OFFSET_X_M = float(os.environ.get("NEMESIS_IMU_OFFSET_X_M", "0.0762"))
IMU_OFFSET_Y_M = float(os.environ.get("NEMESIS_IMU_OFFSET_Y_M", "-0.3302"))


def _wrap_rad(a: float) -> float:
    return (a + math.pi) % (2.0 * math.pi) - math.pi


def _quat_to_yaw_deg(qw: float, qx: float, qy: float, qz: float) -> float:
    n = math.sqrt(qw * qw + qx * qx + qy * qy + qz * qz)
    if n < 1e-6 or not math.isfinite(n):
        return float("nan")
    qw, qx, qy, qz = qw / n, qx / n, qy / n, qz / n
    yaw = math.atan2(2.0 * (qw * qz + qx * qy), 1.0 - 2.0 * (qy * qy + qz * qz))
    return math.degrees(yaw)


def _detect_serial_ports(explicit: Optional[str] = None) -> List[str]:
    if explicit:
        return [explicit]
    env_port = os.environ.get("NEMESIS_IMU_PORT") or os.environ.get("TELEMETRY_PORT")
    if env_port:
        return [env_port]
    return sorted(glob.glob("/dev/ttyACM*") + glob.glob("/dev/ttyUSB*"))


def _format_motors(motors: Any) -> str:
    if not motors:
        return ""
    parts = []
    for m in motors:
        try:
            parts.append(f"{int(m['id'])}:{int(m['erpm'])}")
        except Exception:
            continue
    return ";".join(parts)


class ImuRecorder:
    """Background IMU discovery & CSV logger synchronized to wall-clock time.time()."""

    def __init__(
        self,
        folder: str | Path,
        *,
        source: str = "auto",
        port: Optional[str] = None,
        reconnect_s: float = 1.0,
        max_sync_gap_s: float = 0.15,
        clock_anchor: Optional[Tuple[float, float]] = None,
    ) -> None:
        self.folder = Path(folder)
        self.folder.mkdir(parents=True, exist_ok=True)
        self.csv_path = self.folder / "imu.csv"
        self.synced_path = self.folder / "synced_frames.csv"
        self.meta_path = self.folder / "recording_meta.json"
        self.saved_files: list[Path] = []

        self.source_mode = source  # "auto" | "serial" | "ros"
        self.explicit_port = port
        self.reconnect_s = max(0.1, float(reconnect_s))
        self.max_sync_gap_s = max(0.01, float(max_sync_gap_s))

        # Shared monotonic clock anchor (t0_wall, t0_mono) so NTP wall-clock jumps
        # can NEVER desync video frames and IMU packets.
        if clock_anchor is not None:
            self.t0_wall, self.t0_mono = float(clock_anchor[0]), float(clock_anchor[1])
        else:
            self.t0_wall, self.t0_mono = time.time(), time.monotonic()

        self._stop = threading.Event()
        self._lock = threading.Lock()
        self._fh = open(self.csv_path, "w", buffering=1, encoding="utf-8")
        self._fh.write(IMU_CSV_HEADER)

        # Live telemetry status (for HUD overlay)
        self.active_source: str = "searching"
        self.packet_count: int = 0
        self.last_rx_mono: float = 0.0
        self.last_yaw_deg: float = float("nan")
        self.last_gz: float = 0.0
        self.last_imu_ok: bool = False
        self._rx_times: deque = deque(maxlen=40)

        # ESP32 dev_ts_ms -> PC monotonic clock offset tracker (eliminates USB jitter
        # while tracking slow crystal drift and resetting cleanly on ESP32 reboot)
        self._dev_offset_s: Optional[float] = None
        self._dev_offset_init_s: Optional[float] = None
        self._dev_t0_s: Optional[float] = None
        self._dev_last_s: Optional[float] = None

        # Lever-arm alpha_z state for direct serial path (ROS path already compensates)
        self._prev_gz: Optional[float] = None
        self._prev_ts_ms: Optional[int] = None
        self._alpha_z: float = 0.0

        self._thread = threading.Thread(target=self._run, name="imu-recorder", daemon=True)
        self._thread.start()

    def monotonic_wall_time(self, now_mono: Optional[float] = None) -> float:
        """Wall-clock seconds derived strictly from monotonic clock (immune to NTP jumps)."""
        m = time.monotonic() if now_mono is None else now_mono
        return self.t0_wall + (m - self.t0_mono)

    def _align_device_time(self, rx_mono: float, dev_ts_ms: int) -> float:
        """Map ESP32 millis() onto the shared PC monotonic clock, rejecting USB burst jitter
        and tracking crystal drift without ever drifting away from PC time."""
        rx_rel = rx_mono - self.t0_mono
        if dev_ts_ms <= 0:
            return self.t0_wall + rx_rel
        dev_s = float(dev_ts_ms) * 1e-3
        raw_off = rx_rel - dev_s

        # Reset tracker on first packet, ESP32 reboot (dev_s jumped backward), or long outage (>2s jump)
        if (
            self._dev_offset_s is None
            or self._dev_last_s is None
            or dev_s < self._dev_last_s - 0.005
            or abs(raw_off - self._dev_offset_s) > 2.0
        ):
            self._dev_offset_s = raw_off
            self._dev_offset_init_s = raw_off
            self._dev_t0_s = dev_s
            self._dev_last_s = dev_s
            return self.t0_wall + rx_rel

        self._dev_last_s = dev_s
        # Asymmetric minimum-delay envelope: pull down quickly when a lower-latency packet arrives,
        # relax gently upward to track positive ESP32-vs-PC crystal drift.
        alpha = 0.25 if raw_off < self._dev_offset_s else 0.02
        self._dev_offset_s = (1.0 - alpha) * self._dev_offset_s + alpha * raw_off

        est_rel = dev_s + self._dev_offset_s
        # Clamp within [-40 ms, +10 ms] of actual PC receive time so clock can never diverge
        est_rel = max(rx_rel - 0.040, min(rx_rel + 0.010, est_rel))
        return self.t0_wall + est_rel

    @property
    def hz(self) -> float:
        with self._lock:
            if len(self._rx_times) < 2:
                return 0.0
            span = self._rx_times[-1] - self._rx_times[0]
            return (len(self._rx_times) - 1) / span if span > 1e-3 else 0.0

    def status_snapshot(self) -> Dict[str, Any]:
        now = time.monotonic()
        with self._lock:
            live = self.last_rx_mono > 0.0 and (now - self.last_rx_mono) < 1.0
            hz = 0.0
            if live and len(self._rx_times) >= 2:
                span = self._rx_times[-1] - self._rx_times[0]
                if span > 1e-3:
                    hz = (len(self._rx_times) - 1) / span
            return {
                "live": live,
                "source": self.active_source,
                "hz": hz,
                "packets": self.packet_count,
                "yaw_deg": self.last_yaw_deg,
                "gz": self.last_gz,
                "imu_ok": self.last_imu_ok,
            }

    def record_sample(
        self,
        *,
        t_wall: float,
        t_rx: Optional[float] = None,
        dev_ts_ms: int,
        imu_ok: bool,
        can_ok: bool,
        qw: float,
        qx: float,
        qy: float,
        qz: float,
        gx: float,
        gy: float,
        gz: float,
        ax: float,
        ay: float,
        az: float,
        motors_str: str = "",
        source_label: str = "",
    ) -> None:
        vals = (qw, qx, qy, qz, gx, gy, gz, ax, ay, az)
        if not all(math.isfinite(v) for v in vals):
            return
        norm = math.sqrt(qw * qw + qx * qx + qy * qy + qz * qz)
        if norm > 0.1:
            qw, qx, qy, qz = qw / norm, qx / norm, qy / norm, qz / norm
        yaw_deg = _quat_to_yaw_deg(qw, qx, qy, qz)
        now_mono = time.monotonic()
        t_rx_val = t_wall if t_rx is None else float(t_rx)
        line = (
            f"{t_wall:.6f},{t_rx_val:.6f},{int(dev_ts_ms)},{1 if imu_ok else 0},{1 if can_ok else 0},"
            f"{qw:.6f},{qx:.6f},{qy:.6f},{qz:.6f},{yaw_deg:.3f},"
            f"{gx:.6f},{gy:.6f},{gz:.6f},{ax:.6f},{ay:.6f},{az:.6f},{motors_str}\n"
        )
        with self._lock:
            if self._fh is not None and not self._fh.closed:
                self._fh.write(line)
            self.packet_count += 1
            self.last_rx_mono = now_mono
            self.last_yaw_deg = yaw_deg
            self.last_gz = gz
            self.last_imu_ok = imu_ok
            self._rx_times.append(now_mono)
            if source_label:
                self.active_source = source_label

    def _compensate_lever_arm(self, ts_ms: int, gz: float, ax: float, ay: float) -> Tuple[float, float]:
        if self._prev_gz is not None and self._prev_ts_ms is not None:
            dt_s = (int(ts_ms) - int(self._prev_ts_ms)) * 1e-3
            if 0.002 <= dt_s <= 0.2:
                raw_alpha = (gz - self._prev_gz) / dt_s
                if math.isfinite(raw_alpha):
                    self._alpha_z = 0.7 * self._alpha_z + 0.3 * raw_alpha
            elif dt_s > 0.2 or dt_s < 0.0:
                self._alpha_z = 0.0
        self._prev_gz = gz
        self._prev_ts_ms = ts_ms
        ax_com = ax + (gz * gz) * IMU_OFFSET_X_M + self._alpha_z * IMU_OFFSET_Y_M
        ay_com = ay + (gz * gz) * IMU_OFFSET_Y_M - self._alpha_z * IMU_OFFSET_X_M
        return ax_com, ay_com

    def _try_serial_session(self) -> bool:
        """Try opening a USB LoRa receiver directly. Returns True if a session ran."""
        if _parse_telemetry_packet is None:
            return False
        ports = _detect_serial_ports(self.explicit_port)
        if not ports:
            return False
        try:
            from pySerialTransfer import pySerialTransfer as txfer
        except Exception:
            return False

        for port in ports:
            if self._stop.is_set():
                return False
            link = None
            try:
                link = txfer.SerialTransfer(port, restrict_ports=False, debug=False)
                if not link.open():
                    continue
                log.info("IMU recorder connected via USB serial: %s", port)
                with self._lock:
                    self.active_source = f"serial:{Path(port).name}"
                self._prev_gz = None
                self._prev_ts_ms = None
                self._alpha_z = 0.0
                self._dev_offset_s = None
                self._dev_last_s = None
                last_path_check = time.monotonic()

                while not self._stop.is_set():
                    if not link.available():
                        now = time.monotonic()
                        if now - last_path_check >= 0.5:
                            last_path_check = now
                            if port.startswith("/dev/") and not os.path.exists(port):
                                log.warning("IMU serial device unplugged: %s", port)
                                break
                        self._stop.wait(0.002)
                        continue

                    sz = link.bytes_read
                    rx_mono = time.monotonic()
                    pkt = _parse_telemetry_packet(bytes(link.rx_buff[:sz]))
                    if pkt is None:
                        continue
                    st = pkt.get("status") or {}
                    ver = int(pkt.get("protocol_version", 0))
                    imu_ok = bool(st.get("imu_ok", True)) if ver >= 1 else True
                    can_ok = bool(st.get("can_ok", False)) if ver >= 1 else False
                    q = pkt["quaternion"]
                    g = pkt["gyroscope"]
                    a = pkt["accelerometer"]
                    qw, qx, qy, qz = float(q["w"]), float(q["x"]), float(q["y"]), float(q["z"])
                    gx, gy, gz = float(g["x"]), float(g["y"]), float(g["z"])
                    ax, ay, az = float(a["x"]), float(a["y"]), float(a["z"])
                    # Physical sanity filter: reject single-byte SPI/EMI-corrupted frames
                    # BEFORE they can poison clock alignment or the _alpha_z lever-arm EMA!
                    vals = (qw, qx, qy, qz, gx, gy, gz, ax, ay, az)
                    if not all(math.isfinite(v) for v in vals):
                        continue
                    qnorm = math.sqrt(qw * qw + qx * qx + qy * qy + qz * qz)
                    if not (0.85 <= qnorm <= 1.15) or max(abs(gx), abs(gy), abs(gz)) > 40.0 or max(abs(ax), abs(ay), abs(az)) > 250.0:
                        continue
                    ts_ms = int(pkt.get("timestamp_ms", 0))
                    t_rx = self.monotonic_wall_time(rx_mono)
                    t_aligned = self._align_device_time(rx_mono, ts_ms)
                    ax_c, ay_c = self._compensate_lever_arm(ts_ms, gz, ax, ay)
                    self.record_sample(
                        t_wall=t_aligned,
                        t_rx=t_rx,
                        dev_ts_ms=ts_ms,
                        imu_ok=imu_ok,
                        can_ok=can_ok,
                        qw=qw,
                        qx=qx,
                        qy=qy,
                        qz=qz,
                        gx=gx,
                        gy=gy,
                        gz=gz,
                        ax=ax_c,
                        ay=ay_c,
                        az=az,
                        motors_str=_format_motors(pkt.get("motors")),
                        source_label=f"serial:{Path(port).name}",
                    )
                return True
            except Exception as exc:
                log.debug("Serial IMU attempt on %s failed: %s", port, exc)
            finally:
                if link is not None:
                    try:
                        link.close()
                    except Exception:
                        pass
        return False

    def _try_ros_session(self, probe_timeout_s: float = 2.0) -> bool:
        """Fallback: subscribe to /nemesis/imu (+ /nemesis/motor_erpm) via ROS 2."""
        try:
            import rclpy
            from rclpy.node import Node
            from sensor_msgs.msg import Imu
            from std_msgs.msg import Int32MultiArray
        except Exception:
            return False

        own_init = False
        node = None
        try:
            if not rclpy.ok():
                rclpy.init(args=None)
                own_init = True
            latest_motors: Dict[str, str] = {"s": ""}
            got_msg = {"v": False}

            node = Node("camera_imu_recorder")

            def _on_motors(msg: Int32MultiArray) -> None:
                data = list(msg.data)
                pairs = [f"{int(data[i])}:{int(data[i + 1])}" for i in range(0, len(data) - 1, 2)]
                latest_motors["s"] = ";".join(pairs)

            def _on_imu(msg: Imu) -> None:
                got_msg["v"] = True
                rx_mono = time.monotonic()
                t_rx = self.monotonic_wall_time(rx_mono)
                stamp = msg.header.stamp
                # Compute ROS publish-to-receive transport age cleanly without letting NTP jumps shift time
                transport_lag_s = 0.0
                if stamp.sec > 0 or stamp.nanosec > 0:
                    stamp_wall = float(stamp.sec) + 1e-9 * float(stamp.nanosec)
                    lag = time.time() - stamp_wall
                    if 0.0 <= lag <= 0.20:
                        transport_lag_s = lag
                t_aligned = t_rx - transport_lag_s
                self.record_sample(
                    t_wall=t_aligned,
                    t_rx=t_rx,
                    dev_ts_ms=int(((t_aligned - self.t0_wall) * 1000.0) % 86400000.0),
                    imu_ok=True,
                    can_ok=bool(latest_motors["s"]),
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
                    motors_str=latest_motors["s"],
                    source_label="ros:/nemesis/imu",
                )

            node.create_subscription(Imu, "/nemesis/imu", _on_imu, 50)
            node.create_subscription(Int32MultiArray, "/nemesis/motor_erpm", _on_motors, 20)

            t_probe_end = time.monotonic() + probe_timeout_s
            announced = False
            while not self._stop.is_set() and rclpy.ok():
                rclpy.spin_once(node, timeout_sec=0.05)
                if got_msg["v"] and not announced:
                    announced = True
                    log.info("IMU recorder connected via ROS 2 topic /nemesis/imu")
                if not got_msg["v"] and time.monotonic() >= t_probe_end:
                    # No ROS IMU traffic yet; break so auto mode can re-check USB serial hotplug
                    return False
            return got_msg["v"]
        except Exception as exc:
            log.debug("ROS IMU fallback unavailable: %s", exc)
            return False
        finally:
            if node is not None:
                try:
                    node.destroy_node()
                except Exception:
                    pass
            if own_init:
                try:
                    if rclpy.ok():
                        rclpy.shutdown()
                except Exception:
                    pass

    def _run(self) -> None:
        while not self._stop.is_set():
            with self._lock:
                if self.last_rx_mono == 0.0 or (time.monotonic() - self.last_rx_mono) > 1.0:
                    self.active_source = "searching"
            did_work = False
            if self.source_mode in ("auto", "serial"):
                did_work = self._try_serial_session()
            if not did_work and not self._stop.is_set() and self.source_mode in ("auto", "ros"):
                did_work = self._try_ros_session(probe_timeout_s=2.0 if self.source_mode == "auto" else 60.0)
            if not self._stop.is_set():
                self._stop.wait(self.reconnect_s)

    def close(self, camera_meta: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        """Stop IMU capture, flush imu.csv, and build synced_frames.csv + recording_meta.json."""
        self._stop.set()
        self._thread.join(timeout=3.0)
        with self._lock:
            if self._fh is not None and not self._fh.closed:
                self._fh.close()
                self.saved_files.append(self.csv_path)

        drift_ppm = None
        if (
            self._dev_offset_s is not None
            and self._dev_offset_init_s is not None
            and self._dev_last_s is not None
            and self._dev_t0_s is not None
            and (self._dev_last_s - self._dev_t0_s) >= 5.0
        ):
            drift_ppm = round(
                1e6 * (self._dev_offset_s - self._dev_offset_init_s) / (self._dev_last_s - self._dev_t0_s),
                1,
            )

        sync_stats = sync_frames_and_imu(
            self.folder,
            max_gap_s=self.max_sync_gap_s,
            camera_meta=camera_meta,
            imu_source=self.active_source,
            clock_drift_ppm=drift_ppm,
        )
        self.saved_files.extend((self.synced_path, self.meta_path))
        return sync_stats


def _read_frames_csv(path: Path) -> List[Tuple[int, float]]:
    if not path.is_file():
        return []
    out: List[Tuple[int, float]] = []
    with path.open("r", encoding="utf-8", newline="") as fh:
        reader = csv.DictReader(fh)
        for row in reader:
            try:
                out.append((int(row["frame"]), float(row["t"])))
            except Exception:
                continue
    return out


def _read_imu_csv(path: Path) -> List[Dict[str, Any]]:
    if not path.is_file():
        return []
    out: List[Dict[str, Any]] = []
    with path.open("r", encoding="utf-8", newline="") as fh:
        reader = csv.DictReader(fh)
        for row in reader:
            try:
                out.append({
                    "t": float(row["t"]),
                    "imu_ok": int(row.get("imu_ok", "1")) != 0,
                    "qw": float(row["qw"]),
                    "qx": float(row["qx"]),
                    "qy": float(row["qy"]),
                    "qz": float(row["qz"]),
                    "yaw_deg": float(row["yaw_deg"]),
                    "gx": float(row["gx"]),
                    "gy": float(row["gy"]),
                    "gz": float(row["gz"]),
                    "ax": float(row["ax"]),
                    "ay": float(row["ay"]),
                    "az": float(row["az"]),
                    "motors": row.get("motors", ""),
                })
            except Exception:
                continue
    out.sort(key=lambda r: r["t"])
    return out


def _nlerp_quat(a: Dict[str, Any], b: Dict[str, Any], alpha: float) -> Tuple[float, float, float, float]:
    bw, bx, by, bz = b["qw"], b["qx"], b["qy"], b["qz"]
    dot = a["qw"] * bw + a["qx"] * bx + a["qy"] * by + a["qz"] * bz
    if dot < 0.0:
        bw, bx, by, bz = -bw, -bx, -by, -bz
    qw = (1.0 - alpha) * a["qw"] + alpha * bw
    qx = (1.0 - alpha) * a["qx"] + alpha * bx
    qy = (1.0 - alpha) * a["qy"] + alpha * by
    qz = (1.0 - alpha) * a["qz"] + alpha * bz
    n = math.sqrt(qw * qw + qx * qx + qy * qy + qz * qz)
    if n > 1e-9:
        return qw / n, qx / n, qy / n, qz / n
    return a["qw"], a["qx"], a["qy"], a["qz"]


def sync_frames_and_imu(
    folder: str | Path,
    *,
    max_gap_s: float = 0.15,
    camera_meta: Optional[Dict[str, Any]] = None,
    imu_source: Optional[str] = None,
    clock_drift_ppm: Optional[float] = None,
) -> Dict[str, Any]:
    """Align frames.csv and imu.csv into synced_frames.csv using exact monotonic-anchored timestamps.

    For each video frame at timestamp `t`:
      - If bracketed by two valid IMU samples within `2 * max_gap_s`, performs shortest-arc
        quaternion NLERP + linear interpolation of gyro and acceleration.
      - Otherwise uses nearest valid IMU sample if within `max_gap_s`.
      - Records `t_rel_s` (real elapsed s from frame 0), `video_t_s` (frame / nominal_fps),
        `imu_dt_ms` (signed offset to nearest raw IMU packet), and `imu_valid` (0/1).
    """
    rec_dir = Path(folder)
    frames = _read_frames_csv(rec_dir / "frames.csv")
    imu_all = _read_imu_csv(rec_dir / "imu.csv")
    imu = [s for s in imu_all if s["imu_ok"]]

    synced_path = rec_dir / "synced_frames.csv"
    n_frames = len(frames)
    n_imu = len(imu)
    matched = 0
    abs_dts_ms: List[float] = []
    t_frame0 = frames[0][1] if frames else 0.0
    nom_fps = float(camera_meta.get("fps", 0.0)) if isinstance(camera_meta, dict) else 0.0
    if nom_fps <= 0.0 and n_frames >= 2:
        span_f = frames[-1][1] - frames[0][1]
        nom_fps = (n_frames - 1) / span_f if span_f > 1e-3 else 30.0
    elif nom_fps <= 0.0:
        nom_fps = 30.0
    max_video_wall_drift_ms = 0.0

    idx = 0
    with synced_path.open("w", encoding="utf-8", buffering=1) as fh:
        fh.write(SYNCED_CSV_HEADER)
        for fnum, tf in frames:
            t_rel_s = tf - t_frame0
            video_t_s = float(fnum) / nom_fps
            drift_ms = abs(t_rel_s - video_t_s) * 1000.0
            if drift_ms > max_video_wall_drift_ms:
                max_video_wall_drift_ms = drift_ms

            if n_imu == 0:
                fh.write(f"{fnum},{tf:.6f},{t_rel_s:.6f},{video_t_s:.6f},,0,,,,,,,,,,,\n")
                continue

            while idx < n_imu and imu[idx]["t"] < tf:
                idx += 1

            left = imu[idx - 1] if idx > 0 else None
            right = imu[idx] if idx < n_imu else None

            if left is not None and right is not None:
                dt_l = tf - left["t"]
                dt_r = right["t"] - tf
                nearest = left if dt_l <= dt_r else right
                nearest_dt = tf - nearest["t"]
                span = right["t"] - left["t"]
                if min(dt_l, dt_r) <= max_gap_s and 1e-6 < span <= 2.0 * max_gap_s:
                    alpha = dt_l / span
                    qw, qx, qy, qz = _nlerp_quat(left, right, alpha)
                    yaw_deg = _quat_to_yaw_deg(qw, qx, qy, qz)
                    lerp = lambda k: (1.0 - alpha) * left[k] + alpha * right[k]
                    gx, gy, gz = lerp("gx"), lerp("gy"), lerp("gz")
                    ax, ay, az = lerp("ax"), lerp("ay"), lerp("az")
                    motors = nearest["motors"]
                    valid = True
                elif abs(nearest_dt) <= max_gap_s:
                    qw, qx, qy, qz = nearest["qw"], nearest["qx"], nearest["qy"], nearest["qz"]
                    yaw_deg = nearest["yaw_deg"]
                    gx, gy, gz = nearest["gx"], nearest["gy"], nearest["gz"]
                    ax, ay, az = nearest["ax"], nearest["ay"], nearest["az"]
                    motors = nearest["motors"]
                    valid = True
                else:
                    valid = False
            else:
                nearest = left if left is not None else right
                assert nearest is not None
                nearest_dt = tf - nearest["t"]
                if abs(nearest_dt) <= max_gap_s:
                    qw, qx, qy, qz = nearest["qw"], nearest["qx"], nearest["qy"], nearest["qz"]
                    yaw_deg = nearest["yaw_deg"]
                    gx, gy, gz = nearest["gx"], nearest["gy"], nearest["gz"]
                    ax, ay, az = nearest["ax"], nearest["ay"], nearest["az"]
                    motors = nearest["motors"]
                    valid = True
                else:
                    valid = False

            if valid:
                matched += 1
                dt_ms = nearest_dt * 1000.0
                abs_dts_ms.append(abs(dt_ms))
                fh.write(
                    f"{fnum},{tf:.6f},{t_rel_s:.6f},{video_t_s:.6f},{dt_ms:.2f},1,"
                    f"{qw:.6f},{qx:.6f},{qy:.6f},{qz:.6f},{yaw_deg:.3f},"
                    f"{gx:.6f},{gy:.6f},{gz:.6f},{ax:.6f},{ay:.6f},{az:.6f},{motors}\n"
                )
            else:
                fh.write(f"{fnum},{tf:.6f},{t_rel_s:.6f},{video_t_s:.6f},,0,,,,,,,,,,,\n")

    imu_hz = 0.0
    if n_imu >= 2:
        span = imu[-1]["t"] - imu[0]["t"]
        if span > 1e-3:
            imu_hz = (n_imu - 1) / span

    actual_fps = 0.0
    if n_frames >= 2:
        span_f = frames[-1][1] - frames[0][1]
        if span_f > 1e-3:
            actual_fps = (n_frames - 1) / span_f

    med_dt_ms = None
    if abs_dts_ms:
        s_dt = sorted(abs_dts_ms)
        m = len(s_dt) // 2
        med_dt_ms = round(s_dt[m] if len(s_dt) % 2 else 0.5 * (s_dt[m - 1] + s_dt[m]), 2)

    stats: Dict[str, Any] = {
        "video_frames": n_frames,
        "actual_video_fps": round(actual_fps, 2),
        "nominal_video_fps": round(nom_fps, 2),
        "max_video_wall_drift_ms": round(max_video_wall_drift_ms, 1),
        "imu_packets_total": len(imu_all),
        "imu_packets_valid": n_imu,
        "imu_hz": round(imu_hz, 2),
        "imu_source": imu_source,
        "imu_clock_drift_ppm": clock_drift_ppm,
        "synced_frames": matched,
        "sync_coverage_pct": round(100.0 * matched / n_frames, 1) if n_frames else 0.0,
        "median_abs_sync_dt_ms": med_dt_ms,
        "max_sync_gap_s": max_gap_s,
        "lever_arm_m": {"x": IMU_OFFSET_X_M, "y": IMU_OFFSET_Y_M},
    }
    if camera_meta:
        stats["camera"] = camera_meta

    meta_path = rec_dir / "recording_meta.json"
    meta_path.write_text(json.dumps(stats, indent=2) + "\n", encoding="utf-8")
    return stats


def main() -> None:
    parser = argparse.ArgumentParser(description="Sync frames.csv and imu.csv in an existing recording folder.")
    parser.add_argument("--sync", type=Path, required=True, help="Recording folder containing frames.csv and imu.csv")
    parser.add_argument("--max-gap", type=float, default=0.15, help="Max sync gap in seconds (default 0.15)")
    args = parser.parse_args()
    stats = sync_frames_and_imu(args.sync, max_gap_s=args.max_gap)
    queue_files("camera", args.sync, [args.sync / "synced_frames.csv", args.sync / "recording_meta.json"])
    print(json.dumps(stats, indent=2))


if __name__ == "__main__":
    main()
