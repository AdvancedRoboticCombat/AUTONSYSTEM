"""
Deterministic SafetyShield for Nemesis autonomous driving.

Sits between SawPilot and /policy/channels. Pure Python / math (zero ROS
dependency) so every rule is fast, deterministic, and unit-testable:

  1. Sensor & sanity gate (check_sensors):
       - Rejects NaN/Inf or out-of-arena coordinates ([-2, W+2] x [-2, H+2]).
       - Active stop [0, 0, -1, 0] if own position (> 0.5 s), IMU (> 0.3 s), or
         opponent (> 1.5 s) is stale, or IMU packet is frozen while moving.
       - Alarms HEADING_MISMATCH when IMU-vs-vision mismatch_streak >= 2 and
         caps speed to 0.3 (or stops if stop_on_heading_mismatch is True).
  2. Wall, BattleBox bulge, and keep-out geofence (filter_command):
       - Uses saw_walls.py (BAND_FT, BULGE_BOXES, ARENA_FT) for BattleBox, or
         plain rectangle for custom floor + optional keep_out AABBs.
       - Soft margin (4.0 ft): linearly damps inward thrust toward 0 while
         keeping full turn and outward/parallel thrust authority.
       - Hard margin (1.5 ft past robot radius): clamps inward throttle to 0.0
         (or brief -0.25 brake if closing speed v_in > 4.0 ft/s).
  3. Staged speed & turn caps (max_throttle, max_turn).
  4. Stuck / pinned escape macro:
       - If |thr_cmd| > 0.4 for > 1.5 s while displacement < 0.4 ft and
         |gyro| < 0.3 rad/s -> 0.35 s reverse (-0.45) + turn away from nearest
         wall (+/-0.6), max 2 consecutive tries with 3.0 s cooldown.
  5. Tread mixing + slew-rate limiter (max_dcmd_per_s), bypassed on immediate
     safety_stop().
  6. Hard weapon-off interlock: unconditionally outputs blade=-1.0, arm=0.0.
"""
from dataclasses import dataclass, field
import math
from typing import Iterable, Optional, Sequence, Tuple

try:
    import saw_walls as _saw_walls
    _DEFAULT_ARENA_FT = float(_saw_walls.ARENA_FT)
    _DEFAULT_BAND_FT = float(_saw_walls.BAND_FT)
    _DEFAULT_BULGE_BOXES = tuple(tuple(float(v) for v in b) for b in _saw_walls.BULGE_BOXES)
except Exception:
    # Exact saw_walls.py constants when imported standalone without auton_training on sys.path
    _DEFAULT_ARENA_FT = 48.0
    _DEFAULT_BAND_FT = 4.0
    _DEFAULT_BULGE_BOXES = (
        (0.0, 2.5, 11.0, 38.0),
        (45.0, 48.0, 11.0, 38.0),
        (12.0, 42.0, 4.0, 6.0),
    )

NEUTRAL_CHANNELS = (0.0, 0.0, -1.0, 0.0)


def _clamp(v: float, lo: float, hi: float) -> float:
    return lo if v < lo else (hi if v > hi else v)


def parse_keep_out(raw) -> Tuple[Tuple[float, float, float, float], ...]:
    """Parse keep_out boxes from YAML / ROS parameters into ((x0, x1, y0, y1), ...).

    Accepts:
      - None or [] -> ()
      - sequence of 4-tuples/lists: [[x0, x1, y0, y1], ...]
      - flat numeric list of length 4*k: [x0, x1, y0, y1, ...]
      - list of CSV strings: ["x0,x1,y0,y1", ...]
    """
    if not raw:
        return ()
    boxes = []
    if isinstance(raw, (list, tuple)):
        if all(isinstance(v, (int, float)) for v in raw):
            if len(raw) % 4 != 0:
                raise ValueError(f"flat keep_out list must have length divisible by 4, got {len(raw)}")
            for i in range(0, len(raw), 4):
                x0, x1, y0, y1 = (float(raw[i + j]) for j in range(4))
                boxes.append((min(x0, x1), max(x0, x1), min(y0, y1), max(y0, y1)))
            return tuple(boxes)
        for item in raw:
            if isinstance(item, str):
                parts = [float(p.strip()) for p in item.split(",") if p.strip()]
            else:
                parts = [float(p) for p in item]
            if len(parts) != 4:
                raise ValueError(f"each keep_out box must have 4 floats (x0, x1, y0, y1), got {item!r}")
            x0, x1, y0, y1 = parts
            boxes.append((min(x0, x1), max(x0, x1), min(y0, y1), max(y0, y1)))
    return tuple(boxes)


@dataclass
class ShieldConfig:
    # Sensor freshness, tiered degradation & fault thresholds
    own_warn_s: float = 0.25
    own_stale_s: float = 0.75
    imu_warn_s: float = 0.25
    imu_stale_s: float = 0.85
    opp_warn_s: float = 0.50
    opp_stale_s: float = 1.5
    imu_frozen_s: float = 0.90
    imu_frozen_cmd_thresh: float = 0.25
    stop_on_heading_mismatch: bool = False
    heading_mismatch_streak_limit: int = 2
    heading_mismatch_speed_cap: float = 0.3
    heading_mismatch_turn_cap: float = 0.35

    # Wall & bulge geofence
    soft_margin_ft: float = 2.5
    hard_margin_ft: float = 0.8
    hard_brake_speed_ft_s: float = 4.0
    hard_brake_cmd: float = -0.25
    robot_radius_ft: float = 1.917

    # Staged bring-up caps & slew rate
    max_throttle: float = 0.4
    max_turn: float = 0.6
    max_dcmd_per_s: float = 5.0
    tread_k: float = 1.48 * 7.5 / (6.9 * 3.28084)

    # Stuck / pinned escape macro
    stuck_thr_thresh: float = 0.4
    stuck_duration_s: float = 1.5
    stuck_disp_ft: float = 0.4
    stuck_gyro_rps: float = 0.3
    escape_duration_s: float = 0.35
    escape_rev_thr: float = -0.45
    escape_turn: float = 0.6
    escape_max_tries: int = 2
    escape_cooldown_s: float = 3.0

    # Extra keep-out AABBs in simulator feet: ((x0, x1, y0, y1), ...)
    keep_out: Tuple[Tuple[float, float, float, float], ...] = field(default_factory=tuple)


@dataclass
class SensorCheckResult:
    ok: bool
    reason: str = ""
    warning: str = ""
    speed_cap: float = 1.0
    turn_cap: float = 1.0
    degraded: bool = False


@dataclass
class ShieldCommand:
    left: float
    right: float
    blade: float = -1.0
    arm: float = 0.0
    throttle_eff: float = 0.0
    turn_eff: float = 0.0
    clearance_ft: float = 99.0
    geofence_active: bool = False
    escape_active: bool = False
    stop_bypass: bool = False

    def as_channels(self) -> list:
        return [float(self.left), float(self.right), -1.0, 0.0]


def _aabb_clearance(x: float, y: float, box: Tuple[float, float, float, float], radius: float):
    """Signed clearance (ft past robot radius) and outward normal (pointing from box into safe floor)."""
    x0, x1, y0, y1 = box
    cx = _clamp(x, x0, x1)
    cy = _clamp(y, y0, y1)
    dx = x - cx
    dy = y - cy
    if dx != 0.0 or dy != 0.0:
        d = math.hypot(dx, dy)
        return d - radius, dx / d, dy / d
    # Point is inside the box: push out through the nearest face
    d_left = x - x0
    d_right = x1 - x
    d_bot = y - y0
    d_top = y1 - y
    best = min(
        (d_left, -1.0, 0.0),
        (d_right, 1.0, 0.0),
        (d_bot, 0.0, -1.0),
        (d_top, 0.0, 1.0),
        key=lambda t: t[0],
    )
    return -best[0] - radius, best[1], best[2]


def nearest_wall(
    x: float,
    y: float,
    arena=None,
    keep_out: Optional[Iterable[Tuple[float, float, float, float]]] = None,
    robot_radius_ft: float = 1.917,
) -> Tuple[float, float, float]:
    """Return (signed_clearance_ft, nx, ny) to the nearest wall, BattleBox bulge,
    or keep-out box.

    (nx, ny) is a unit outward wall normal pointing FROM the wall/obstacle INTO
    the safe arena floor. signed_clearance_ft is distance past robot_radius_ft
    (negative if overlapping).
    """
    plain = bool(getattr(arena, "plain", False)) if arena is not None else False
    if plain:
        ox = float(getattr(arena, "off_x", 0.0))
        oy = float(getattr(arena, "off_y", 0.0))
        w = float(getattr(arena, "width", _DEFAULT_ARENA_FT))
        h = float(getattr(arena, "height", _DEFAULT_ARENA_FT))
        candidates = [
            ((x - ox) - robot_radius_ft, 1.0, 0.0),
            (((ox + w) - x) - robot_radius_ft, -1.0, 0.0),
            ((y - oy) - robot_radius_ft, 0.0, 1.0),
            (((oy + h) - y) - robot_radius_ft, 0.0, -1.0),
        ]
    else:
        candidates = [
            (x - robot_radius_ft, 1.0, 0.0),
            ((_DEFAULT_ARENA_FT - x) - robot_radius_ft, -1.0, 0.0),
            ((y - _DEFAULT_BAND_FT) - robot_radius_ft, 0.0, 1.0),
            ((_DEFAULT_ARENA_FT - y) - robot_radius_ft, 0.0, -1.0),
        ]
        for box in _DEFAULT_BULGE_BOXES:
            candidates.append(_aabb_clearance(x, y, box, robot_radius_ft))

    if keep_out:
        for box in keep_out:
            candidates.append(_aabb_clearance(x, y, box, robot_radius_ft))

    return min(candidates, key=lambda t: t[0])


class SafetyShield:
    """Stateful deterministic safety filter for drive-only autonomous operation."""

    def __init__(self, cfg: Optional[ShieldConfig] = None):
        self.cfg = cfg or ShieldConfig()
        self.reset()

    def reset(self):
        self._prev_left = 0.0
        self._prev_right = 0.0
        self._stuck_t = 0.0
        self._stuck_anchor = None
        self._escape_t = 0.0
        self._escape_dir = 1.0
        self._escape_tries = 0
        self._escape_cooldown_t = 0.0

    def safety_stop(self) -> ShieldCommand:
        """Immediate active stop [0, 0, -1, 0], bypassing the slew-rate limiter."""
        self._prev_left = 0.0
        self._prev_right = 0.0
        self._stuck_t = 0.0
        self._stuck_anchor = None
        self._escape_t = 0.0
        return ShieldCommand(
            left=0.0, right=0.0, blade=-1.0, arm=0.0,
            throttle_eff=0.0, turn_eff=0.0, stop_bypass=True,
        )

    def check_sensors(
        self,
        own: Optional[Sequence[float]],
        opp: Optional[Sequence[float]],
        own_age: float,
        opp_age: float,
        imu_age: float,
        imu_frozen: bool,
        arena_w: float,
        arena_h: float,
        heading_mismatch_streak: int = 0,
        arena_off_x: float = 0.0,
        arena_off_y: float = 0.0,
    ) -> SensorCheckResult:
        """Validate sensor finiteness, bounds, freshness, frozen-IMU, and heading match."""
        cfg = self.cfg
        if own is None or opp is None:
            return SensorCheckResult(ok=False, reason="MISSING_POSE")
        ox, oy = own[0], own[1]
        ex, ey = opp[0], opp[1]
        vals = (ox, oy, ex, ey, own_age, opp_age, imu_age, arena_w, arena_h, arena_off_x, arena_off_y)
        if not all(isinstance(v, (int, float)) and math.isfinite(v) for v in vals):
            return SensorCheckResult(ok=False, reason="NON_FINITE_SENSOR")

        lo_x, hi_x = arena_off_x - 2.0, arena_off_x + arena_w + 2.0
        lo_y, hi_y = arena_off_y - 2.0, arena_off_y + arena_h + 2.0
        if not (lo_x <= ox <= hi_x and lo_y <= oy <= hi_y):
            return SensorCheckResult(ok=False, reason=f"OWN_OUT_OF_ARENA ({ox:.1f}, {oy:.1f})")
        if not (lo_x <= ex <= hi_x and lo_y <= ey <= hi_y):
            return SensorCheckResult(ok=False, reason=f"OPP_OUT_OF_ARENA ({ex:.1f}, {ey:.1f})")

        if own_age > cfg.own_stale_s:
            return SensorCheckResult(ok=False, reason=f"OWN_STALE ({own_age:.2f}s > {cfg.own_stale_s:.2f}s)")
        if imu_age > cfg.imu_stale_s:
            return SensorCheckResult(ok=False, reason=f"IMU_STALE ({imu_age:.2f}s > {cfg.imu_stale_s:.2f}s)")
        if opp_age > cfg.opp_stale_s:
            return SensorCheckResult(ok=False, reason=f"OPP_STALE ({opp_age:.2f}s > {cfg.opp_stale_s:.2f}s)")
        if imu_frozen:
            return SensorCheckResult(ok=False, reason="IMU_FROZEN")

        speed_cap = 1.0
        turn_cap = 1.0
        warnings = []
        degraded = False

        # Tiered graceful degradation during brief RF / spark-cloud dropouts
        if cfg.imu_warn_s > 0.0 and cfg.imu_stale_s > cfg.imu_warn_s and imu_age > cfg.imu_warn_s:
            frac = _clamp((imu_age - cfg.imu_warn_s) / (cfg.imu_stale_s - cfg.imu_warn_s), 0.0, 1.0)
            # Strongly limit blind turning when IMU is aging so the robot cannot spin out
            speed_cap = min(speed_cap, 0.35 - 0.17 * frac)
            turn_cap = min(turn_cap, 0.30 - 0.18 * frac)
            warnings.append(f"IMU_DEGRADED({imu_age:.2f}s)")
            degraded = True

        if cfg.own_warn_s > 0.0 and cfg.own_stale_s > cfg.own_warn_s and own_age > cfg.own_warn_s:
            frac = _clamp((own_age - cfg.own_warn_s) / (cfg.own_stale_s - cfg.own_warn_s), 0.0, 1.0)
            speed_cap = min(speed_cap, 0.30 - 0.15 * frac)
            turn_cap = min(turn_cap, 0.35 - 0.20 * frac)
            warnings.append(f"OWN_DEGRADED({own_age:.2f}s)")
            degraded = True

        if cfg.opp_warn_s > 0.0 and cfg.opp_stale_s > cfg.opp_warn_s and opp_age > cfg.opp_warn_s:
            frac = _clamp((opp_age - cfg.opp_warn_s) / (cfg.opp_stale_s - cfg.opp_warn_s), 0.0, 1.0)
            speed_cap = min(speed_cap, 0.40 - 0.20 * frac)
            warnings.append(f"OPP_DEGRADED({opp_age:.2f}s)")
            degraded = True

        if int(heading_mismatch_streak) >= cfg.heading_mismatch_streak_limit:
            if cfg.stop_on_heading_mismatch:
                return SensorCheckResult(
                    ok=False,
                    reason=f"HEADING_MISMATCH (streak={heading_mismatch_streak})",
                    warning="HEADING_MISMATCH",
                    speed_cap=0.0,
                    turn_cap=0.0,
                    degraded=True,
                )
            speed_cap = min(speed_cap, cfg.heading_mismatch_speed_cap)
            turn_cap = min(turn_cap, cfg.heading_mismatch_turn_cap)
            warnings.append("HEADING_MISMATCH")
            degraded = True

        return SensorCheckResult(
            ok=True,
            warning="+".join(warnings),
            speed_cap=speed_cap,
            turn_cap=turn_cap,
            degraded=degraded,
        )

    def filter_command(
        self,
        thr: float,
        turn: float,
        x: float,
        y: float,
        vx: float,
        vy: float,
        heading: float,
        gyro: float,
        dt: float,
        arena=None,
        keep_out: Optional[Iterable[Tuple[float, float, float, float]]] = None,
        speed_cap: float = 1.0,
        turn_cap: float = 1.0,
        sensor_degraded: bool = False,
    ) -> ShieldCommand:
        """Apply stuck-escape, speed/turn caps, wall/bulge geofence, tread mixing,
        slew-rate limiting, and hard weapon-off interlock."""
        cfg = self.cfg
        inputs = (thr, turn, x, y, vx, vy, heading, gyro, dt, speed_cap, turn_cap)
        if not all(isinstance(v, (int, float)) and math.isfinite(v) for v in inputs):
            return self.safety_stop()

        dt = max(float(dt), 1e-4)
        raw_thr = _clamp(float(thr), -1.0, 1.0)
        raw_turn = _clamp(float(turn), -1.0, 1.0)

        all_keep_out = tuple(cfg.keep_out) + (tuple(keep_out) if keep_out else ())
        c, nx, ny = nearest_wall(x, y, arena=arena, keep_out=all_keep_out, robot_radius_ft=cfg.robot_radius_ft)

        # ── Stuck / pinned escape state machine ───────────────────────────
        if self._escape_cooldown_t > 0.0:
            self._escape_cooldown_t = max(0.0, self._escape_cooldown_t - dt)
            if self._escape_cooldown_t == 0.0:
                self._escape_tries = 0

        escape_active = False
        if self._escape_t > 0.0:
            if sensor_degraded:
                # Abort blind open-loop escape if sensors degrade mid-maneuver
                self._escape_t = 0.0
            else:
                self._escape_t = max(0.0, self._escape_t - dt)
                escape_active = True
                if self._escape_t == 0.0 and self._escape_tries >= cfg.escape_max_tries:
                    self._escape_cooldown_t = cfg.escape_cooldown_s
        elif not sensor_degraded:
            if abs(raw_thr) > cfg.stuck_thr_thresh and abs(gyro) < cfg.stuck_gyro_rps:
                if self._stuck_anchor is None:
                    self._stuck_anchor = (x, y)
                    self._stuck_t = dt
                else:
                    disp = math.hypot(x - self._stuck_anchor[0], y - self._stuck_anchor[1])
                    if disp < cfg.stuck_disp_ft:
                        self._stuck_t += dt
                    else:
                        self._stuck_anchor = (x, y)
                        self._stuck_t = 0.0
                        self._escape_tries = 0
                if (self._stuck_t > cfg.stuck_duration_s
                        and self._escape_cooldown_t <= 0.0
                        and self._escape_tries < cfg.escape_max_tries):
                    # Turn away from the nearest wall (outward normal points into safe floor)
                    cross = math.cos(heading) * ny - math.sin(heading) * nx
                    self._escape_dir = 1.0 if cross >= 0.0 else -1.0
                    self._escape_t = max(0.0, cfg.escape_duration_s - dt)
                    self._escape_tries += 1
                    self._stuck_t = 0.0
                    self._stuck_anchor = None
                    escape_active = True
                    if self._escape_t == 0.0 and self._escape_tries >= cfg.escape_max_tries:
                        self._escape_cooldown_t = cfg.escape_cooldown_s
            else:
                if self._stuck_anchor is not None:
                    disp = math.hypot(x - self._stuck_anchor[0], y - self._stuck_anchor[1])
                    if disp >= cfg.stuck_disp_ft:
                        self._escape_tries = 0
                self._stuck_t = 0.0
                self._stuck_anchor = None

        # ── Staged speed & turn caps ──────────────────────────────────────
        cap_s = max(0.0, float(speed_cap))
        cap_t = max(0.0, float(turn_cap))
        if escape_active:
            esc_mag = min(abs(cfg.escape_rev_thr), cap_s) if cap_s < abs(cfg.escape_rev_thr) else abs(cfg.escape_rev_thr)
            cmd_thr = -esc_mag
            cmd_turn = self._escape_dir * min(cfg.escape_turn, cap_t)
        else:
            max_thr = min(cfg.max_throttle, cap_s)
            max_trn = min(cfg.max_turn, cap_t)
            cmd_thr = _clamp(raw_thr, -max_thr, max_thr)
            cmd_turn = _clamp(raw_turn, -max_trn, max_trn)

        # ── Wall & bulge geofence ─────────────────────────────────────────
        cos_h, sin_h = math.cos(heading), math.sin(heading)
        v_in = vx * (-nx) + vy * (-ny)
        geofence_active = False

        if abs(cmd_thr) > 1e-6:
            sgn = 1.0 if cmd_thr > 0.0 else -1.0
            inward_dot = (sgn * cos_h) * (-nx) + (sgn * sin_h) * (-ny)
        else:
            inward_dot = 0.0

        if c < cfg.hard_margin_ft:
            if v_in > cfg.hard_brake_speed_ft_s:
                nose_in = cos_h * (-nx) + sin_h * (-ny)
                if abs(nose_in) > 0.25:
                    cmd_thr = -math.copysign(abs(cfg.hard_brake_cmd), nose_in)
                    geofence_active = True
                elif inward_dot > 0.0:
                    cmd_thr = 0.0
                    geofence_active = True
            elif inward_dot > 0.0:
                cmd_thr = 0.0
                geofence_active = True
        elif c < cfg.soft_margin_ft and inward_dot > 0.0:
            span = max(cfg.soft_margin_ft - cfg.hard_margin_ft, 1e-6)
            alpha = _clamp((c - cfg.hard_margin_ft) / span, 0.0, 1.0)
            scale = 1.0 - inward_dot * (1.0 - alpha)
            cmd_thr = cmd_thr * scale
            geofence_active = True

        # ── Tread mixing + slew-rate limiter ──────────────────────────────
        over = max(1.0, abs(cmd_thr) + cfg.tread_k * abs(cmd_turn))
        thr_m, turn_m = cmd_thr / over, cmd_turn / over
        left = _clamp(thr_m - cfg.tread_k * turn_m, -1.0, 1.0)
        right = _clamp(thr_m + cfg.tread_k * turn_m, -1.0, 1.0)

        max_step = cfg.max_dcmd_per_s * dt
        left = self._prev_left + _clamp(left - self._prev_left, -max_step, max_step)
        right = self._prev_right + _clamp(right - self._prev_right, -max_step, max_step)
        self._prev_left, self._prev_right = left, right

        # Hard weapon-off interlock: blade = -1.0, arm = 0.0 unconditionally
        return ShieldCommand(
            left=left,
            right=right,
            blade=-1.0,
            arm=0.0,
            throttle_eff=cmd_thr,
            turn_eff=cmd_turn,
            clearance_ft=c,
            geofence_active=geofence_active,
            escape_active=escape_active,
            stop_bypass=False,
        )
