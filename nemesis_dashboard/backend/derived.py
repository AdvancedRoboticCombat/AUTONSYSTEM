"""Numbers derived from what the dashboard already receives, for the page.

CombatTracker  fed by the vision loop (arena positions): distance, closing
               speed, time to contact, bearing, speeds, wall clearance, fix age
RobotLink      fed by the ROS callbacks (IMU, weapon ERPM, drive commands,
               policy status): telemetry, silent parts, weapon energy, who is
               driving

Plain Python and numpy (no ROS, no OpenCV), so tests/test_derived.py runs
anywhere. Times are time.perf_counter() seconds. A value that is not known is
None: the page shows a dash, never a made-up zero.

Arena positions here are feet from a corner, with x and y along two walls. Which
way those axes point on the camera picture (view_axes) decides what is left,
right, west or north, so nothing depends on how HOMOG_DEST was ordered.
"""

from __future__ import annotations

import math
import threading
from collections import deque
from typing import Dict, Optional, Sequence, Tuple

import numpy as np

Point = Tuple[float, float]
Axes = Tuple[Tuple[int, int], Tuple[int, int]]  # picture direction of arena +x and +y (picture y is down)

ROBOTS = ("nemesis", "opponent")

# Geometry
VELOCITY_WINDOW_S = 0.4    # speeds are the straight-line fit over this much of the track
VELOCITY_MIN_SPAN_S = 0.1  # less track than this is too short to give a speed
FIX_STALE_S = 0.5          # a position older than this is not used
MIN_CLOSING_FT_S = 0.5     # slower than this there is no time to contact

# Robot and policy: how long a value stays good
IMU_STALE_S = 1.0     # the policy's stale_s
RPM_STALE_S = 1.0
COMMAND_STALE_S = 0.5  # control_listener.STALE_SEC: after this the PPM output goes neutral
POLICY_STALE_S = 1.0
RATE_WINDOW_S = 1.0

# A hit: the weapon's energy falling by this share AND this much, within this time.
# TODO: tune on recorded weapon ERPM from the robot.
HIT_WINDOW_S = 0.25
HIT_DROP_SHARE = 0.25
HIT_MIN_DROP_J = 400.0

# The robot components the page shows, and the ESC / motor pair of each telemetry group
PARTS = (
    "weapon_motor", "weapon_esc",
    "arm_motor", "arm_esc",
    "leftWheel_motor", "leftWheel_esc",
    "rightWheel_motor", "rightWheel_esc",
)
GROUPS = {
    "driveL": ("leftWheel_esc", "leftWheel_motor"),
    "driveR": ("rightWheel_esc", "rightWheel_motor"),
    "arm": ("arm_esc", "arm_motor"),
    "weapon": ("weapon_esc", "weapon_motor"),
}


def number(value, digits: int = 2) -> Optional[float]:
    """value rounded, as a plain float; None for None, NaN and infinity (JSON has neither)."""
    if value is None:
        return None
    value = float(value)
    return round(value, digits) if math.isfinite(value) else None


def real(value) -> Optional[float]:
    """value if it is a finite number, else None (for values from outside)."""
    if isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value):
        return value
    return None


def wrap_pi(angle: float) -> float:
    return (angle + math.pi) % (2 * math.pi) - math.pi


# ─── Geometry ─────────────────────────────────────────────────────────────

def to_feet(pos: Sequence[float], unit_ft: float, origin: str, width_ft: float, height_ft: float) -> Point:
    """A point in HOMOG_DEST units as feet from the arena corner."""
    x, y = pos[0] * unit_ft, pos[1] * unit_ft
    if origin == "center":
        x, y = x + width_ft / 2, y + height_ft / 2
    return x, y


def view_axes(arena_to_pixel: np.ndarray, centre: Sequence[float]) -> Axes:
    """Which way arena +x and +y point on the camera picture at ``centre`` (in
    HOMOG_DEST units), each snapped to right, left, down or up."""
    def pixel(x, y):
        v = np.asarray(arena_to_pixel, dtype=float) @ (x, y, 1.0)
        return v[:2] / v[2]

    here = pixel(centre[0], centre[1])
    dx = pixel(centre[0] + 1.0, centre[1]) - here
    dy = pixel(centre[0], centre[1] + 1.0) - here

    def sign(v):
        return -1 if v < 0 else 1

    if abs(dx[0]) >= abs(dx[1]):  # arena x runs across the picture
        return (sign(dx[0]), 0), (0, sign(dy[1]))
    return (0, sign(dx[1])), (sign(dy[0]), 0)


def left_is_positive(axes: Axes) -> bool:
    """True when a counter-clockwise angle in arena coordinates is also
    counter-clockwise (a left turn) seen from the camera. The picture's y runs
    down, so that is a negative determinant."""
    (ax, ay), (bx, by) = axes
    return ax * by - ay * bx < 0


def picture_side(direction: Sequence[float], axes: Axes) -> str:
    """The side of the picture an arena direction points to: W, E, N or S."""
    (ax, ay), (bx, by) = axes
    sx = ax * direction[0] + bx * direction[1]
    sy = ay * direction[0] + by * direction[1]
    if abs(sx) >= abs(sy):
        return "W" if sx < 0 else "E"
    return "N" if sy < 0 else "S"


def velocity(samples: Sequence[Tuple[float, float, float]]) -> Optional[Point]:
    """(vx, vy) of the straight-line fit through (t, x, y) samples."""
    if len(samples) < 3 or samples[-1][0] - samples[0][0] < VELOCITY_MIN_SPAN_S:
        return None
    data = np.asarray(samples, dtype=float)
    t = data[:, 0] - data[:, 0].mean()
    denom = float(t @ t)
    return float(t @ data[:, 1] / denom), float(t @ data[:, 2] / denom)


def closing_speed(own: Point, other: Point, own_v: Point, other_v: Point) -> Optional[float]:
    """How fast the gap is shrinking, ft/s (negative: opening)."""
    dx, dy = other[0] - own[0], other[1] - own[1]
    distance = math.hypot(dx, dy)
    if distance < 1e-6:
        return None
    return -((other_v[0] - own_v[0]) * dx + (other_v[1] - own_v[1]) * dy) / distance


def bearing(own: Point, other: Point, heading: float, left_positive: bool) -> Tuple[float, str]:
    """Where the other robot is off our nose: (degrees 0..180, "L" or "R").
    ``heading`` is atan2(dy, dx) in arena coordinates."""
    rel = wrap_pi(math.atan2(other[1] - own[1], other[0] - own[0]) - heading)
    return math.degrees(abs(rel)), "L" if (rel > 0) == left_positive else "R"


def wall_clearance(pos: Point, width_ft: float, height_ft: float) -> Tuple[float, Point]:
    """Distance from pos to the nearest edge of the arena square (the BattleBox's
    inward bulges are not known here), and the direction of that edge."""
    gaps = (
        (pos[0], (-1.0, 0.0)),
        (width_ft - pos[0], (1.0, 0.0)),
        (pos[1], (0.0, -1.0)),
        (height_ft - pos[1], (0.0, 1.0)),
    )
    gap, direction = min(gaps, key=lambda g: g[0])
    return max(0.0, gap), direction


# ─── Weapon energy ────────────────────────────────────────────────────────

def rotor_energy_j(rpm: float, moi_kgm2: float) -> float:
    return 0.5 * moi_kgm2 * (rpm * 2.0 * math.pi / 60.0) ** 2


class HitMeter:
    """Energy given away in the last hit: a sudden fall of the weapon's energy.
    A spin-up or a coast-down is not one: a fall has to be both a good share of
    the energy and a good amount of it. (Hard electric braking looks like a hit.)"""

    def __init__(self):
        self.last_hit_j: Optional[float] = None
        self._recent: deque = deque()          # (t, J) of the last HIT_WINDOW_S
        self._before: Optional[float] = None   # energy before the hit under way
        self._low = 0.0

    def add(self, t: float, energy: float):
        if self._before is not None:
            if energy < self._low:
                self._low = energy
                self.last_hit_j = self._before - energy
                return
            if energy <= self._low + 0.05 * self._before:
                return
            self._before = None  # spinning up again: that hit is over
            self._recent.clear()
        self._recent.append((t, energy))
        while t - self._recent[0][0] > HIT_WINDOW_S:
            self._recent.popleft()
        peak = max(e for _, e in self._recent)
        if peak - energy >= max(HIT_MIN_DROP_J, HIT_DROP_SHARE * peak):
            self._before, self._low = peak, energy
            self.last_hit_j = peak - energy


# ─── What the vision loop sees ────────────────────────────────────────────

class CombatTracker:
    """The two robots over time. The vision thread calls update() once per frame
    it has looked at; any thread may call snapshot()."""

    def __init__(self, width_ft: float, height_ft: float):
        self.width_ft = float(width_ft)
        self.height_ft = float(height_ft)
        self._lock = threading.Lock()
        self._axes: Optional[Axes] = None
        self._clear()

    def _clear(self):
        self._history = {r: deque() for r in ROBOTS}     # real fixes: (t, x, y)
        self._pos = {r: None for r in ROBOTS}            # newest position, coasted ones included
        self._detected = {r: False for r in ROBOTS}      # found in the newest frame
        self._seen_t = {r: None for r in ROBOTS}         # last time it was found
        self._vision_t: Optional[float] = None

    def reset(self):
        """Forget the tracks (fight video restarted, robots swapped, new floor mapping)."""
        with self._lock:
            self._clear()

    def set_view(self, axes: Optional[Axes]):
        """From view_axes(); None when there is no floor mapping."""
        with self._lock:
            self._axes = axes
            self._clear()

    def update(self, t: float, robots: Dict[str, Tuple[Optional[Point], bool]]):
        """robots: {"nemesis": (arena position in feet or None, found in this
        frame), "opponent": (...)}. t: when the frame was grabbed."""
        with self._lock:
            self._vision_t = t
            for name, (pos, detected) in robots.items():
                if pos is not None and not (math.isfinite(pos[0]) and math.isfinite(pos[1])):
                    pos = None
                self._pos[name] = pos
                self._detected[name] = detected
                history = self._history[name]
                if detected:
                    self._seen_t[name] = t
                    if pos is not None:
                        history.append((t, pos[0], pos[1]))
                while history and t - history[0][0] > VELOCITY_WINDOW_S:
                    history.popleft()

    def vision_age(self, now: float) -> Optional[float]:
        with self._lock:
            return None if self._vision_t is None else now - self._vision_t

    def _fix(self, name: str, now: float) -> dict:
        seen = self._seen_t[name]
        if seen is None:
            return {"ageMs": None, "state": "none"}
        if now - self._vision_t > FIX_STALE_S:
            state = "stale"  # no frames are being looked at
        elif self._detected[name]:
            state = "real"
        elif self._pos[name] is not None:
            state = "coasting"
        else:
            state = "lost"
        return {"ageMs": int(round(max(0.0, now - seen) * 1000)), "state": state}

    def snapshot(self, now: float, heading: Optional[float] = None) -> dict:
        """heading: our robot's, rad, atan2(dy, dx) in arena coordinates, if known."""
        with self._lock:
            axes = self._axes
            fixes = {name: self._fix(name, now) for name in ROBOTS}
            alive = self._vision_t is not None and now - self._vision_t <= FIX_STALE_S
            shown = {name: self._pos[name] if alive else None for name in ROBOTS}
            real, speed = {}, {}
            for name in ROBOTS:
                history = self._history[name]
                fresh = bool(history) and now - history[-1][0] <= FIX_STALE_S
                real[name] = (history[-1][1], history[-1][2]) if fresh else None
                speed[name] = velocity(history) if fresh else None

        own, other = real["nemesis"], real["opponent"]
        distance = closing = ttc = degrees = side = None
        if own and other:
            distance = math.hypot(other[0] - own[0], other[1] - own[1])
            if speed["nemesis"] and speed["opponent"]:
                closing = closing_speed(own, other, speed["nemesis"], speed["opponent"])
                if closing is not None and closing >= MIN_CLOSING_FT_S:
                    ttc = distance / closing
            if heading is not None and axes is not None:
                degrees, side = bearing(own, other, heading, left_is_positive(axes))

        wall = wall_side = None
        if own and axes is not None:
            wall, direction = wall_clearance(own, self.width_ft, self.height_ft)
            wall_side = picture_side(direction, axes)

        def point(pos):
            return None if pos is None else {"x": number(pos[0]), "y": number(pos[1])}

        return {
            "engagement": {
                "distanceFt": number(distance, 1),
                "closingFtS": number(closing, 1),
                "ttcS": number(ttc, 1),
                "bearingDeg": number(degrees, 0),
                "bearingSide": side,
            },
            "kinematics": {
                "nemSpeedFtS": number(math.hypot(*speed["nemesis"]), 1) if speed["nemesis"] else None,
                "oppSpeedFtS": number(math.hypot(*speed["opponent"]), 1) if speed["opponent"] else None,
                "wallFt": number(wall, 1),
                "wallSide": wall_side,
            },
            "fixes": fixes,
            "arena": {
                "widthFt": self.width_ft,
                "heightFt": self.height_ft,
                "nemesis": point(shown["nemesis"]),
                "opponent": point(shown["opponent"]),
                "headingRad": number(heading, 3),
                "axes": None if axes is None else {"x": list(axes[0]), "y": list(axes[1])},
            },
        }


# ─── What arrives from the robot and the policy ───────────────────────────

class RobotLink:
    """The newest of everything the ROS side receives. Any thread may call it."""

    def __init__(self, watchdog_s: float, pole_pairs: float, reduction: float, moi_kgm2: float):
        self.watchdog_s = watchdog_s
        self.pole_pairs = pole_pairs
        self.reduction = reduction
        self.moi_kgm2 = moi_kgm2
        self.hits = HitMeter()
        self._lock = threading.Lock()
        self._heard: Dict[str, float] = {}
        self._times = {"imu": deque(), "commands": deque()}
        self._imu = None        # (t, yaw deg or None, yaw rate deg/s)
        self._rpm = None        # (t, weapon motor rpm)
        self._commands = None   # (t, [left, right, blade, arm])
        self._status = None     # (t, the policy's status dict)

    def _tick_rate(self, name: str, now: float):
        times = self._times[name]
        times.append(now)
        while times and now - times[0] >= RATE_WINDOW_S:
            times.popleft()

    def _rate(self, name: str, now: float) -> int:
        return sum(1 for t in self._times[name] if now - t < RATE_WINDOW_S)

    # ---------- inputs ----------

    def heard(self, part: str, now: float):
        with self._lock:
            self._heard[part] = now

    def on_imu(self, now: float, yaw_deg: Optional[float], yaw_rate_rad_s: float):
        """yaw_deg: counter-clockwise positive from the IMU's own zero; None if
        the message carries no orientation."""
        with self._lock:
            self._tick_rate("imu", now)
            yaw = number(yaw_deg, 1)
            rate = number(math.degrees(yaw_rate_rad_s), 0)
            self._imu = (now, None if yaw is None else round(yaw % 360.0, 1) % 360.0, rate)

    def on_weapon_erpm(self, now: float, erpm: float):
        """ERPM from the weapon's speed controller (/nemesis/weapon/erpm)."""
        if not math.isfinite(erpm):
            return
        self.heard("weapon_esc", now)
        self.on_weapon_rpm(now, abs(erpm) / self.pole_pairs)

    def on_weapon_rpm(self, now: float, rpm: float):
        """Weapon motor speed in RPM (the simulator publishes it directly)."""
        if not math.isfinite(rpm):
            return
        with self._lock:
            self._heard["weapon_motor"] = now
            self._rpm = (now, abs(rpm))
            self.hits.add(now, rotor_energy_j(abs(rpm) / self.reduction, self.moi_kgm2))

    def on_commands(self, now: float, values: Sequence[float]):
        """/control/channels: [left, right, blade, arm], each -1..1."""
        if len(values) < 2:
            return
        channels = [values[0], values[1],
                    values[2] if len(values) > 2 else -1.0,
                    values[3] if len(values) > 3 else 0.0]
        clean = [None if number(v) is None else max(-1.0, min(1.0, number(v))) for v in channels]
        with self._lock:
            self._tick_rate("commands", now)
            self._commands = (now, clean)

    def on_policy_status(self, now: float, status: dict):
        """/nemesis/policy/status, already decoded (see saw_policy.py)."""
        if isinstance(status, dict) and isinstance(status.get("state"), str):
            with self._lock:
                self._status = (now, status)

    # ---------- outputs ----------

    def _fresh_status(self, now: float) -> Optional[dict]:
        if self._status is None or now - self._status[0] > POLICY_STALE_S:
            return None
        return self._status[1]

    def heading(self, now: float) -> Optional[float]:
        """The policy's estimate of our heading, rad in arena coordinates."""
        with self._lock:
            status = self._fresh_status(now)
        value = real(status.get("headingRad")) if status else None
        return None if value is None else float(value)

    def authority(self, now: float, override: bool, use_ros: bool) -> Tuple[str, str]:
        """Who has the robot: ("autonomous" | "manual" | "waiting" | "silent", why)."""
        if override:
            return "manual", "driver has the robot"
        if not use_ros:
            return "waiting", "ROS is off"
        with self._lock:
            commanding = self._commands is not None and now - self._commands[0] <= COMMAND_STALE_S
            status = self._fresh_status(now)
            ever = self._commands is not None or self._status is not None
        if commanding:
            return "autonomous", "policy has the robot"
        if status:
            detail = str(status.get("detail") or "")[:80]
            if status["state"] == "driving":
                return "autonomous", "policy has the robot"
            if status["state"] == "waiting":
                return "waiting", detail or "policy waiting for positions and IMU"
            if status["state"] == "stale":
                return "silent", detail or "policy stopped: stale sensors"
            if status["state"] == "bell":
                return "silent", "policy stopped at the bell"
            return "waiting", "policy has not seen the release yet"
        if ever:
            return "silent", "nothing from the policy"
        return "waiting", "no policy status"

    def snapshot(self, now: float) -> dict:
        with self._lock:
            parts = {}
            for part in PARTS:
                last = self._heard.get(part)
                parts[part] = "none" if last is None else "ok" if now - last <= self.watchdog_s else "silent"

            rpm = self._rpm[1] if self._rpm and now - self._rpm[0] <= RPM_STALE_S else None
            telemetry = {}
            for group, members in GROUPS.items():
                silent = None
                for part, what in zip(members, ("ESC", "motor")):
                    if parts[part] == "silent":
                        silent = {"what": what, "s": number(now - self._heard[part], 1)}
                        break
                telemetry[group] = {
                    "volt": None, "curr": None, "temp": None,  # the robot's firmware sends none of these yet
                    "rpm": number(rpm, 0) if group == "weapon" else None,
                    "silent": silent,
                    "heard": any(parts[p] != "none" for p in members),
                }

            imu = {"yawDeg": None, "yawRateDegS": None, "hz": self._rate("imu", now), "ageS": None}
            if self._imu:
                age = now - self._imu[0]
                imu["ageS"] = number(age, 1)
                if age <= IMU_STALE_S:
                    imu["yawDeg"], imu["yawRateDegS"] = self._imu[1], self._imu[2]

            fresh = self._commands is not None and now - self._commands[0] <= COMMAND_STALE_S
            values = self._commands[1] if fresh else [None] * 4
            commands = dict(zip(("left", "right", "blade", "arm"), values), hz=self._rate("commands", now))

            energy = None
            if rpm is not None:
                energy = rotor_energy_j(rpm / self.reduction, self.moi_kgm2)
            weapon = {"energyJ": number(energy, 0), "transferJ": number(self.hits.last_hit_j, 0)}

            status = self._fresh_status(now) or {}
            band = status.get("bandDir")
            if not (isinstance(band, list) and len(band) == 2 and all(real(v) is not None for v in band)):
                band = None
            enabled = status.get("weaponEnabled")
            fight = {
                "clockS": number(real(status.get("timeLeftS")), 0),
                "swingsLeft": real(status.get("swingsLeft")),
                "swingsTotal": real(status.get("swings")),
                "weaponEnabled": enabled if isinstance(enabled, bool) else None,
                "bandDir": band,
            }

        return {"telemetry": telemetry, "parts": parts, "imu": imu, "commands": commands,
                "weapon": weapon, "fight": fight}
