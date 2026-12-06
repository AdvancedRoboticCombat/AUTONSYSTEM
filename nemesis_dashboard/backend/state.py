"""What the threads share: the latest camera frame and the numbers on the page."""

from __future__ import annotations

import json
import math
import threading
from collections import deque
from typing import Dict, List, Optional, Tuple

import numpy as np

from .config import WATCHDOG_TIMEOUT

MOTOR_ALERT_KEYS = (
    "weapon_motor", "weapon_esc",
    "arm_motor", "arm_esc",
    "leftWheel_motor", "leftWheel_esc",
    "rightWheel_motor", "rightWheel_esc",
)

IMU_LIVE_S = 0.5
IMU_OFFLINE_S = 3.0
CONTROL_LIVE_S = 0.5
CONTROL_OFFLINE_S = 3.0
MOTORS_LIVE_S = 1.0
MOTORS_OFFLINE_S = 3.0
HZ_WINDOW_S = 1.5


def _safe_float(value: float, digits: int = 3, default: float = 0.0) -> float:
    try:
        v = float(value)
    except (TypeError, ValueError):
        return default
    if not math.isfinite(v):
        return default
    return round(v, digits)


def _compute_hz(timestamps: deque, now: float, cutoff: float) -> float:
    if not timestamps:
        return 0.0
    if now - timestamps[-1] > cutoff:
        return 0.0
    while len(timestamps) > 2 and now - timestamps[0] > HZ_WINDOW_S:
        timestamps.popleft()
    n = len(timestamps)
    if n < 2:
        return 0.0
    span = timestamps[-1] - timestamps[0]
    if span <= 1e-4:
        return 0.0
    return round((n - 1) / span, 1)


class FrameStore:
    """The newest frame. Readers sleep until a newer one arrives instead of polling."""

    def __init__(self):
        self._changed = threading.Condition()
        self._frame: Optional[np.ndarray] = None
        self._ts = 0.0
        self._seq = 0

    def put(self, frame: np.ndarray, ts: float):
        with self._changed:
            self._frame = frame
            self._ts = ts
            self._seq += 1
            self._changed.notify_all()

    def get(self) -> Tuple[Optional[np.ndarray], float, int]:
        with self._changed:
            return self._frame, self._ts, self._seq

    def wait_newer(self, seq: int, timeout: float) -> Tuple[Optional[np.ndarray], float, int]:
        """The frame after number seq, as soon as it exists. (None, 0.0, seq) if
        none came within timeout seconds."""
        with self._changed:
            if self._seq == seq:
                self._changed.wait(timeout)
            if self._seq == seq or self._frame is None:
                return None, 0.0, seq
            return self._frame, self._ts, self._seq


class DashboardState:
    """The numbers the page shows. Any thread may update them; the web server
    sends them on when something changed."""

    def __init__(self, override: bool):
        self._lock = threading.Lock()
        self._dirty = True
        # Last time each robot component was heard from on ROS (0 = never)
        self._last_heard = {key: 0.0 for key in MOTOR_ALERT_KEYS}
        self._last_imu_t = 0.0
        self._last_motors_t = 0.0
        self._last_control_t = 0.0
        self._imu_times: deque = deque(maxlen=60)
        self._motors_times: deque = deque(maxlen=60)
        self._control_times: deque = deque(maxlen=60)
        self._imu_packets = 0

        self._data = {
            "systemHealth": {
                "vision": {"fps": 0, "captureFps": 0, "latencyMs": 0, "nemConfidence": 0, "oppConfidence": 0, "track": "ok"},
                "path": {"validity": True},
            },
            "health": {
                "rosConnected": False,
                "visionMethod": "none",
                "cameraActive": False,
                "fightVideoActive": False,
                "homographyReady": False,
                "homographyClicks": 0,
                "homographyNeeded": 0,
                "calibrationMode": False,
                "swapActive": False,
                "arenaWidthFt": 48.0,
                "arenaHeightFt": 48.0,
                "arenaImageSize": None,
                "frameSize": None,
                "frameSizeMismatch": None,
                "keepOut": [],
                "keepOutCount": 0,
                "imuStatus": "offline",
                "motorsStatus": "offline",
                "controlStatus": "offline",
            },
            "imu": {
                "rotation": 0.0,
                "track": 0.0,
                "linSpeed": 0.0,
                "connected": False,
                "status": "offline",
                "yawDeg": None,
                "pitchDeg": None,
                "rollDeg": None,
                "gyroRad": None,
                "gyroDeg": None,
                "accel": None,
                "accelNorm": None,
                "hz": 0.0,
                "packetCount": 0,
                "timestamp": None,
                "ageSec": None,
            },
            "motors": {
                "connected": False,
                "status": "offline",
                "hz": 0.0,
                "timestamp": None,
                "ageSec": None,
                "items": [],
            },
            "control": {
                "connected": False,
                "status": "offline",
                "left": None,
                "right": None,
                "blade": None,
                "arm": None,
                "hz": 0.0,
                "timestamp": None,
                "ageSec": None,
                "source": "idle",
            },
            "telemetry": {
                "driveL": {"escVolt": 0, "escCurr": 0, "escTemp": 0, "motorRPM": 0},
                "driveR": {"escVolt": 0, "escCurr": 0, "escTemp": 0, "motorRPM": 0},
                "arm":    {"escVolt": 0, "escCurr": 0, "escTemp": 0, "motorRPM": 0},
                "weapon": {"escVolt": 0, "escCurr": 0, "escTemp": 0, "motorRPM": 0},
            },
            "controls": {"vision": [0, 0, 0], "path": [0, 0]},
            "machineCondition": {"motors": [], "wheels": []},
            "calculations": {
                "WheelSlip": {"odometrySpeed": 0, "absVelDiff": 0},
                "weapon": {"kineticEnergy": 0, "kineticETransfer": 0},
            },
            # True = that component has gone silent
            "motorAlerts": {key: False for key in MOTOR_ALERT_KEYS},
            # True = manual (driver) control, False = autonomous. Mirrors /nemesis/override.
            "override": override,
        }

    def update(self, *path: str, **values):
        """update("systemHealth", "vision", fps=60.0) sets fields of one section;
        update(override=True) sets top-level ones."""
        with self._lock:
            section = self._data
            for key in path:
                section = section[key]
            for key, value in values.items():
                if section.get(key) != value:
                    section[key] = value
                    self._dirty = True
            if path == ("systemHealth", "vision") and values.get("captureFps", 0) > 0:
                if not self._data["health"]["cameraActive"]:
                    self._data["health"]["cameraActive"] = True
                    self._dirty = True

    def record_imu(
        self,
        *,
        yaw_deg: float,
        pitch_deg: float,
        roll_deg: float,
        gyro_rad: Dict[str, float],
        gyro_deg: Dict[str, float],
        accel: Dict[str, float],
        accel_norm: float,
        stamp_sec: float,
        now: float,
    ):
        with self._lock:
            self._last_imu_t = now
            self._imu_times.append(now)
            self._imu_packets += 1
            hz = _compute_hz(self._imu_times, now, IMU_LIVE_S)
            yaw = _safe_float(yaw_deg, 2)
            pitch = _safe_float(pitch_deg, 2)
            roll = _safe_float(roll_deg, 2)
            g_rad = {k: _safe_float(gyro_rad.get(k, 0.0), 3) for k in ("x", "y", "z")}
            g_deg = {k: _safe_float(gyro_deg.get(k, 0.0), 1) for k in ("x", "y", "z")}
            acc = {k: _safe_float(accel.get(k, 0.0), 2) for k in ("x", "y", "z")}
            acc_n = _safe_float(accel_norm, 2)

            self._data["imu"] = {
                "rotation": yaw,
                "track": g_deg["z"],
                "linSpeed": acc_n,
                "connected": True,
                "status": "live",
                "yawDeg": yaw,
                "pitchDeg": pitch,
                "rollDeg": roll,
                "gyroRad": g_rad,
                "gyroDeg": g_deg,
                "accel": acc,
                "accelNorm": acc_n,
                "hz": hz,
                "packetCount": self._imu_packets,
                "timestamp": _safe_float(stamp_sec, 3, now),
                "ageSec": 0.0,
            }
            self._data["health"]["imuStatus"] = "live"
            self._dirty = True

    def record_motors(self, *, items: List[Dict[str, int]], now: float):
        with self._lock:
            self._last_motors_t = now
            self._motors_times.append(now)
            hz = _compute_hz(self._motors_times, now, MOTORS_LIVE_S)
            status = "live" if items else "no_can"
            self._data["motors"] = {
                "connected": True,
                "status": status,
                "hz": hz,
                "timestamp": round(now, 3),
                "ageSec": 0.0,
                "items": items,
            }
            self._data["health"]["motorsStatus"] = status
            self._dirty = True

    def record_control(
        self,
        *,
        left: float,
        right: float,
        blade: float,
        arm: float,
        override: bool,
        now: float,
    ):
        with self._lock:
            self._last_control_t = now
            self._control_times.append(now)
            hz = _compute_hz(self._control_times, now, CONTROL_LIVE_S)
            source = "manual" if override else "policy"
            self._data["control"] = {
                "connected": True,
                "status": "live",
                "left": _safe_float(left, 3),
                "right": _safe_float(right, 3),
                "blade": _safe_float(blade, 3),
                "arm": _safe_float(arm, 3),
                "hz": hz,
                "timestamp": round(now, 3),
                "ageSec": 0.0,
                "source": source,
            }
            self._data["health"]["controlStatus"] = "live"
            self._dirty = True

    def heard(self, component: str, now: float):
        """A ROS message from that component arrived at Unix time now."""
        with self._lock:
            self._last_heard[component] = now

    def _refresh_stream(
        self,
        section_key: str,
        health_key: str,
        last_t: float,
        times: deque,
        live_s: float,
        offline_s: float,
        now: float,
        *,
        empty_live_status: str = "live",
        is_empty: bool = False,
    ):
        if last_t <= 0.0:
            return
        age = max(0.0, now - last_t)
        if age <= live_s:
            status = empty_live_status if is_empty else "live"
        elif age <= offline_s:
            status = "stale"
        else:
            status = "offline"

        # Stop ticking ageSec once well past offline so idle tabs don't push updates forever
        age_out = round(age, 1) if age <= 10.0 else 10.0
        hz = _compute_hz(times, now, live_s)

        sec = self._data[section_key]
        changed = False
        if sec.get("status") != status:
            sec["status"] = status
            changed = True
        if sec.get("connected") != (status != "offline"):
            sec["connected"] = status != "offline"
            changed = True
        if sec.get("ageSec") != age_out:
            sec["ageSec"] = age_out
            changed = True
        if sec.get("hz") != hz:
            sec["hz"] = hz
            changed = True
        if section_key == "control" and status != "live" and sec.get("source") != "idle":
            sec["source"] = "idle"
            changed = True
        if self._data["health"].get(health_key) != status:
            self._data["health"][health_key] = status
            changed = True
        if changed:
            self._dirty = True

    def refresh_alerts(self, now: float):
        """Flag the components that have been silent for WATCHDOG_TIMEOUT seconds
        and update live telemetry staleness."""
        with self._lock:
            alerts = self._data["motorAlerts"]
            for key, last in self._last_heard.items():
                silent = (now - last) > WATCHDOG_TIMEOUT
                if alerts[key] != silent:
                    alerts[key] = silent
                    self._dirty = True

            self._refresh_stream(
                "imu", "imuStatus", self._last_imu_t, self._imu_times,
                IMU_LIVE_S, IMU_OFFLINE_S, now,
            )
            self._refresh_stream(
                "motors", "motorsStatus", self._last_motors_t, self._motors_times,
                MOTORS_LIVE_S, MOTORS_OFFLINE_S, now,
                empty_live_status="no_can",
                is_empty=len(self._data["motors"]["items"]) == 0,
            )
            self._refresh_stream(
                "control", "controlStatus", self._last_control_t, self._control_times,
                CONTROL_LIVE_S, CONTROL_OFFLINE_S, now,
            )

    def capture_fps(self) -> float:
        with self._lock:
            return self._data["systemHealth"]["vision"]["captureFps"]

    def to_json(self) -> str:
        """The whole state, as the message the page expects."""
        with self._lock:
            return json.dumps({"type": "state", "data": self._data}, allow_nan=False)

    def changed_json(self) -> Optional[str]:
        """to_json(), or None when nothing changed since the last call of this."""
        with self._lock:
            if not self._dirty:
                return None
            self._dirty = False
            return json.dumps({"type": "state", "data": self._data}, allow_nan=False)
