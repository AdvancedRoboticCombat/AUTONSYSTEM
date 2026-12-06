"""Hardened 2-slot damped-velocity tracker in arena (homography) coordinates.

Strictly tracks at most two robots — Nemesis (``nem``) and Opponent (``opp``) —
with:
  - Pixel/bbox IoU + arena-space (>= 1.8 ft) mutual exclusion so Nemesis is
    never marked as both Nemesis and opponent
  - Velocity-aware kinematic gating with coasting penalty and clean re-acquisition
  - Solo class-flicker guard (a solo Nemesis flickering to class ``robot`` never
    spawns a phantom opponent on top of Nemesis)
  - Closed-form continuous-time exponentially damped coasting (frame-rate
    invariant, bounded drift) + optional arena wall clamping
  - Optional N-frame spawn confirmation hysteresis and atomic ``swap_tracks()``
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import NamedTuple, Optional, Sequence, Tuple

import numpy as np

# =========================
# Tracker config (arena-coordinate feet & seconds)
# =========================
FT_TO_M = 0.3048
VELOCITY_DECAY = 0.9            # legacy constant (closed-form exp(-dt / COAST_VEL_TAU_S) is used)
COAST_VEL_TAU_S = 0.35          # exponential velocity damping time constant during coasting (s)
VEL_ALPHA = 0.3                 # alpha-beta velocity smoothing weight on new measurement
VELOCITY_SMOOTHING = VEL_ALPHA

ASSOC_MAX_DIST = 8.0            # base arena-ft gating radius
ASSOC_MAX_GATE = 14.0           # hard ceiling on velocity-expanded gate (arena ft)
MAX_ROBOT_SPEED = 25.0          # ft/s upper bound for velocity clamping & dt gate expansion
MAX_VEL_FPS = MAX_ROBOT_SPEED

MIN_ROBOT_SEPARATION = 1.8      # strict minimum center separation (ft) between nem & opp (Nemesis is ~1.8 x 3.8 ft)
MIN_ROBOT_SEP_FT = MIN_ROBOT_SEPARATION
MAX_PAIR_IOU = 0.45             # strict maximum bbox IoU between nem & opp assignments

GATE_BASE_FT = ASSOC_MAX_DIST
GATE_SPEED_FPS = MAX_ROBOT_SPEED
GATE_MAX_FT = ASSOC_MAX_GATE

TRACK_TIMEOUT = 2.0             # seconds without a matched detection before dropping a track
REACQUIRE_TIMEOUT = 1.0         # seconds of coasting before a track may re-acquire outside the gate
NEMESIS_EXCLUSION_COAST_S = 0.5 # block opponent detections inside Nemesis's zone during brief Nemesis coast
COASTING_PENALTY_PER_S = 10.0   # assignment cost penalty per second coasted
FRESH_GRACE_S = 0.05            # normal inter-frame gap with zero coasting penalty

CONFIRM_FRAMES = 2              # consecutive frames when confirmation hysteresis is requested
CONFIRM_MAX_DIST_FT = 3.0       # max distance (ft) between consecutive confirmation frames
CONFIRM_TIMEOUT_S = 0.5         # max gap (s) between consecutive confirmation frames

CLASS_MISMATCH_COST = 1.5       # penalty when an active track matches a disagreeing class
CONF_WEIGHT = 0.25              # confidence reward weight in assignment cost
UNMATCHED_ACTIVE_COST = 3.0     # cost of coasting an active track instead of matching
UNMATCHED_SPAWN_COST = 2.0      # cost of leaving an uninitialized slot unassigned


def _is_finite_pos(pos) -> bool:
    return math.isfinite(float(pos[0])) and math.isfinite(float(pos[1]))


def _dist(a, b) -> float:
    return float(math.hypot(float(a[0]) - float(b[0]), float(a[1]) - float(b[1])))


def _unit_scale(units: str) -> float:
    if str(units).strip().lower() in ("m", "meter", "meters", "metre", "metres"):
        return FT_TO_M
    return 1.0


def _normalize_arena_bounds(
    bounds: Optional[Sequence[float]],
) -> Optional[Tuple[float, float, float, float]]:
    """Validate optional (min_x, max_x, min_y, max_y) arena bounds."""
    if bounds is None:
        return None
    if len(bounds) != 4:
        raise ValueError(f"arena_bounds must be (min_x, max_x, min_y, max_y), got {bounds!r}")
    min_x, max_x, min_y, max_y = (float(v) for v in bounds)
    if not all(math.isfinite(v) for v in (min_x, max_x, min_y, max_y)):
        return None
    if min_x > max_x:
        min_x, max_x = max_x, min_x
    if min_y > max_y:
        min_y, max_y = max_y, min_y
    if max_x <= min_x or max_y <= min_y:
        return None
    return (min_x, max_x, min_y, max_y)


class TrackDetection(NamedTuple):
    """One geofenced detection in arena coordinates passed into ``DualTracker.step_joint``."""

    arena_pos: Tuple[float, float]
    bbox: Optional[Tuple[float, float, float, float]]
    conf: float
    cls_id: Optional[int]
    orig_idx: int


@dataclass
class _PendingTrack:
    pos: np.ndarray
    t: float
    count: int


def bbox_iou(
    b1: Optional[Tuple[float, float, float, float]],
    b2: Optional[Tuple[float, float, float, float]],
) -> float:
    """Intersection-over-Union of two ``(x1, y1, x2, y2)`` boxes (0.0 if either is None)."""
    if b1 is None or b2 is None:
        return 0.0
    x1 = max(float(b1[0]), float(b2[0]))
    y1 = max(float(b1[1]), float(b2[1]))
    x2 = min(float(b1[2]), float(b2[2]))
    y2 = min(float(b1[3]), float(b2[3]))
    iw = max(0.0, x2 - x1)
    ih = max(0.0, y2 - y1)
    inter = iw * ih
    if inter <= 0.0:
        return 0.0
    a1 = max(0.0, float(b1[2]) - float(b1[0])) * max(0.0, float(b1[3]) - float(b1[1]))
    a2 = max(0.0, float(b2[2]) - float(b2[0])) * max(0.0, float(b2[3]) - float(b2[1]))
    union = a1 + a2 - inter
    return inter / union if union > 0.0 else 0.0


class RobotTrack:
    """Single-robot damped-velocity track in arena (homography) coordinates."""

    def __init__(
        self,
        pos,
        t: float,
        *,
        max_speed: float = MAX_ROBOT_SPEED,
        track_timeout: float = TRACK_TIMEOUT,
        coast_vel_tau_s: float = COAST_VEL_TAU_S,
        arena_bounds: Optional[Sequence[float]] = None,
    ):
        self.pos = np.array(pos, dtype=np.float64)
        self.last_det_pos = self.pos.copy()
        self.vel = np.zeros(2, dtype=np.float64)
        self.t = float(t)
        self.last_det_t = float(t)
        self.max_speed = float(max_speed)
        self.track_timeout = float(track_timeout)
        self.coast_vel_tau_s = float(coast_vel_tau_s)
        self.arena_bounds = _normalize_arena_bounds(arena_bounds)
        self._has_vel = False

    def _damped_step(self, dt: float) -> Tuple[np.ndarray, np.ndarray]:
        """Exact closed-form integration under exponential velocity damping:
            v(t) = v0 * exp(-t / tau)
            dx   = v0 * tau * (1 - exp(-t / tau))
        Frame-rate invariant and bounded to |v0| * tau, with optional arena wall clamping.
        """
        dt_clamped = min(max(0.0, float(dt)), self.track_timeout)
        vel = self.vel if np.all(np.isfinite(self.vel)) else np.zeros(2, dtype=np.float64)
        if dt_clamped <= 0.0:
            return self.pos.copy(), vel.copy()

        tau = self.coast_vel_tau_s
        if tau > 1e-6:
            decay = math.exp(-dt_clamped / tau)
            disp = vel * (tau * (1.0 - decay))
            new_vel = vel * decay
        else:
            disp = np.zeros(2, dtype=np.float64)
            new_vel = np.zeros(2, dtype=np.float64)

        new_pos = self.pos + disp
        if self.arena_bounds is not None:
            min_x, max_x, min_y, max_y = self.arena_bounds
            if new_pos[0] < min_x:
                new_pos[0] = min_x
                if new_vel[0] < 0.0:
                    new_vel[0] = 0.0
            elif new_pos[0] > max_x:
                new_pos[0] = max_x
                if new_vel[0] > 0.0:
                    new_vel[0] = 0.0
            if new_pos[1] < min_y:
                new_pos[1] = min_y
                if new_vel[1] < 0.0:
                    new_vel[1] = 0.0
            elif new_pos[1] > max_y:
                new_pos[1] = max_y
                if new_vel[1] > 0.0:
                    new_vel[1] = 0.0
        return new_pos, new_vel

    def predict(self, t_now: float) -> np.ndarray:
        dt = float(t_now) - self.t
        if dt <= 0.0:
            return self.pos.copy()
        new_pos, _ = self._damped_step(dt)
        return new_pos

    def update_with_detection(self, measurement, t_now: float):
        meas = np.array(measurement, dtype=np.float64)
        t_now = float(t_now)
        # When returning from a coasting gap, derive velocity from the last real detection
        # so damped coasting drift does not induce a single-frame velocity spike.
        was_coasting = self.t > self.last_det_t + 1e-4
        ref_pos = self.last_det_pos if was_coasting else self.pos
        ref_t = self.last_det_t if was_coasting else self.t
        dt = t_now - ref_t
        if dt > 1e-4:
            raw_vel = (meas - ref_pos) / dt
            raw_speed = float(np.linalg.norm(raw_vel))
            if not math.isfinite(raw_speed):
                raw_vel = np.zeros(2, dtype=np.float64)
            elif raw_speed > self.max_speed > 0.0:
                raw_vel = raw_vel * (self.max_speed / raw_speed)
            if self._has_vel and not was_coasting:
                self.vel = (1.0 - VEL_ALPHA) * self.vel + VEL_ALPHA * raw_vel
            else:
                self.vel = raw_vel
                self._has_vel = True
            speed = float(np.linalg.norm(self.vel))
            if not math.isfinite(speed):
                self.vel = np.zeros(2, dtype=np.float64)
            elif speed > self.max_speed > 0.0:
                self.vel = self.vel * (self.max_speed / speed)
        self.pos = meas
        self.last_det_pos = meas.copy()
        self.t = t_now
        self.last_det_t = t_now

    def coast(self, t_now: float):
        t_now = float(t_now)
        dt = t_now - self.t
        if dt > 0.0:
            new_pos, new_vel = self._damped_step(dt)
            self.pos = new_pos
            self.vel = new_vel
        self.t = t_now

    def coast_age(self, t_now: float) -> float:
        return max(0.0, float(t_now) - self.last_det_t)

    def is_expired(self, t_now: float) -> bool:
        return (float(t_now) - self.last_det_t) > self.track_timeout


class DualTracker:
    """Unified 2-slot tracker for Nemesis and Opponent in arena coordinates."""

    def __init__(
        self,
        confirm_frames: int = 1,
        *,
        units: str = "ft",
        assoc_max_dist: Optional[float] = None,
        assoc_max_gate: Optional[float] = None,
        max_robot_speed: Optional[float] = None,
        min_robot_separation: Optional[float] = None,
        track_timeout: float = TRACK_TIMEOUT,
        reacquire_timeout: float = REACQUIRE_TIMEOUT,
        coast_vel_tau_s: float = COAST_VEL_TAU_S,
        arena_bounds: Optional[Sequence[float]] = None,
    ):
        scale = _unit_scale(units)
        self.confirm_frames = max(1, int(confirm_frames))
        self.unit_scale = scale
        self.assoc_max_dist = float(ASSOC_MAX_DIST * scale if assoc_max_dist is None else assoc_max_dist)
        default_gate = float(ASSOC_MAX_GATE * scale if assoc_max_gate is None else assoc_max_gate)
        self.assoc_max_gate = max(self.assoc_max_dist, default_gate)
        self.max_robot_speed = float(MAX_ROBOT_SPEED * scale if max_robot_speed is None else max_robot_speed)
        self.min_robot_separation = float(
            MIN_ROBOT_SEPARATION * scale if min_robot_separation is None else min_robot_separation
        )
        self.confirm_max_dist = float(CONFIRM_MAX_DIST_FT * scale)
        self.track_timeout = float(track_timeout)
        self.reacquire_timeout = float(reacquire_timeout)
        self.coast_vel_tau_s = float(coast_vel_tau_s)
        self.arena_bounds = _normalize_arena_bounds(arena_bounds)
        self.nem: Optional[RobotTrack] = None
        self.opp: Optional[RobotTrack] = None
        self._pending_nem: Optional[_PendingTrack] = None
        self._pending_opp: Optional[_PendingTrack] = None

    def set_arena_bounds(self, arena_bounds: Optional[Sequence[float]]):
        """Update optional (min_x, max_x, min_y, max_y) bounds for coasted-position clamping."""
        self.arena_bounds = _normalize_arena_bounds(arena_bounds)
        if self.nem is not None:
            self.nem.arena_bounds = self.arena_bounds
        if self.opp is not None:
            self.opp.arena_bounds = self.arena_bounds

    def reset(self):
        """Clear all active tracks and pending spawn candidates."""
        self.nem = None
        self.opp = None
        self._pending_nem = None
        self._pending_opp = None

    def swap_tracks(self):
        """Atomically swap Nemesis and Opponent track state (active + pending)."""
        self.nem, self.opp = self.opp, self.nem
        self._pending_nem, self._pending_opp = self._pending_opp, self._pending_nem

    def _new_track(self, pos, t_now: float) -> RobotTrack:
        return RobotTrack(
            pos,
            t_now,
            max_speed=self.max_robot_speed,
            track_timeout=self.track_timeout,
            coast_vel_tau_s=self.coast_vel_tau_s,
            arena_bounds=self.arena_bounds,
        )

    def _gate_radius(self, track: RobotTrack, t_now: float) -> float:
        """Velocity-aware gating radius expanded gently with time since last detection."""
        dt = track.coast_age(t_now)
        return min(self.assoc_max_gate, self.assoc_max_dist + 0.5 * self.max_robot_speed * dt)

    def _coasting_penalty(self, track: RobotTrack, t_now: float) -> float:
        age = max(0.0, track.coast_age(t_now) - FRESH_GRACE_S)
        return age * COASTING_PENALTY_PER_S * self.unit_scale

    def _drop_expired(self, t_now: float):
        if self.nem is not None and self.nem.is_expired(t_now):
            self.nem = None
        if self.opp is not None and self.opp.is_expired(t_now):
            self.opp = None
        if self._pending_nem is not None and (t_now - self._pending_nem.t) > CONFIRM_TIMEOUT_S:
            self._pending_nem = None
        if self._pending_opp is not None and (t_now - self._pending_opp.t) > CONFIRM_TIMEOUT_S:
            self._pending_opp = None

    def step_joint(
        self,
        detections: Sequence,
        t_now: float,
        nemesis_class: Optional[int] = None,
    ):
        """Jointly assign up to 2 mutually-exclusive detections to ``nem`` and ``opp``.

        Args:
            detections: sequence of ``TrackDetection`` or 5-tuples
                ``(arena_pos, bbox, conf, cls_id, orig_idx)``.
            t_now: monotonic frame timestamp in seconds.
            nemesis_class: class id corresponding to Nemesis, or ``None`` for
                single-class detectors.

        Returns:
            ``(nem_info, opp_info)`` where each entry is ``(arena_pos_tuple, orig_idx)``
            for a matched active track, ``(arena_pos_tuple, None)`` for a coasting
            active track, or ``None`` when no confirmed track exists.
        """
        t_now = float(t_now)
        self._drop_expired(t_now)

        norm_dets = []
        for d in detections:
            td = d if isinstance(d, TrackDetection) else TrackDetection(*d)
            if _is_finite_pos(td.arena_pos):
                norm_dets.append(td)

        # Defensive cap if called directly with an unbounded list (YOLO already caps max_det=8)
        if len(norm_dets) > 16:
            norm_dets = sorted(norm_dets, key=lambda d: d.conf, reverse=True)[:16]

        n = len(norm_dets)
        pos_arr = [np.array(d.arena_pos, dtype=np.float64) for d in norm_dets]

        nem_pred = self.nem.predict(t_now) if self.nem is not None else None
        opp_pred = self.opp.predict(t_now) if self.opp is not None else None
        nem_gate = self._gate_radius(self.nem, t_now) if self.nem is not None else 0.0
        opp_gate = self._gate_radius(self.opp, t_now) if self.opp is not None else 0.0
        nem_reacquire_ready = self.nem is not None and self.nem.coast_age(t_now) >= self.reacquire_timeout
        opp_reacquire_ready = self.opp is not None and self.opp.coast_age(t_now) >= self.reacquire_timeout

        # Precompute strict pairwise mutual-exclusion matrix (arena >= 1.8 ft AND bbox IoU)
        conflict = [[False] * n for _ in range(n)]
        for i in range(n):
            conflict[i][i] = True
            for j in range(i + 1, n):
                sep = float(np.linalg.norm(pos_arr[i] - pos_arr[j]))
                iou = bbox_iou(norm_dets[i].bbox, norm_dets[j].bbox)
                if sep < self.min_robot_separation or iou > MAX_PAIR_IOU:
                    conflict[i][j] = True
                    conflict[j][i] = True

        reacquire_slots = {"nem": set(), "opp": set()}

        def slot_cost(slot: str, idx: Optional[int]) -> Optional[float]:
            track = self.nem if slot == "nem" else self.opp
            pending = self._pending_nem if slot == "nem" else self._pending_opp
            pred = nem_pred if slot == "nem" else opp_pred
            gate = nem_gate if slot == "nem" else opp_gate
            can_reacquire = nem_reacquire_ready if slot == "nem" else opp_reacquire_ready

            if idx is None:
                return UNMATCHED_ACTIVE_COST if track is not None else UNMATCHED_SPAWN_COST

            det = norm_dets[idx]
            if nemesis_class is None:
                class_ok = True
            elif slot == "nem":
                class_ok = det.cls_id == nemesis_class
            else:
                class_ok = det.cls_id != nemesis_class

            if track is not None:
                dist = float(np.linalg.norm(pos_arr[idx] - pred))
                coast_pen = self._coasting_penalty(track, t_now) / max(gate, 1e-6)
                if dist <= gate:
                    mismatch = 0.0 if class_ok else CLASS_MISMATCH_COST
                    return (dist / max(gate, 1e-6)) + coast_pen + mismatch - CONF_WEIGHT * float(det.conf)
                if can_reacquire and class_ok:
                    reacquire_slots[slot].add(idx)
                    return 1.25 - CONF_WEIGHT * float(det.conf)
                return None

            # Uninitialized / expired slot: require matching class when known
            if not class_ok:
                return None

            if pending is not None:
                pdist = float(np.linalg.norm(pos_arr[idx] - pending.pos))
                if pdist <= self.confirm_max_dist:
                    cost = (pdist / max(self.confirm_max_dist, 1e-6)) * 0.5 - CONF_WEIGHT * float(det.conf)
                else:
                    cost = 1.0 - CONF_WEIGHT * float(det.conf)
            else:
                cost = 1.0 - CONF_WEIGHT * float(det.conf)

            # Deterministic leftmost=nem tie-break when detector is single-class
            if nemesis_class is None:
                cost += (1e-4 if slot == "nem" else -1e-4) * float(pos_arr[idx][0])
            return cost

        candidates = [None, *range(n)]
        nem_costs = {i: slot_cost("nem", i) for i in candidates}
        opp_costs = {i: slot_cost("opp", i) for i in candidates}

        best_pair: Tuple[Optional[int], Optional[int]] = (None, None)
        best_total = float("inf")

        nem_enforce_zone = self.nem is not None and (
            self.opp is None or self.nem.coast_age(t_now) <= NEMESIS_EXCLUSION_COAST_S
        )

        for i_nem in candidates:
            c_nem = nem_costs[i_nem]
            if c_nem is None:
                continue
            for i_opp in candidates:
                c_opp = opp_costs[i_opp]
                if c_opp is None:
                    continue
                # Strict mutual exclusion between two detections assigned in the same frame
                if i_nem is not None and i_opp is not None and conflict[i_nem][i_opp]:
                    continue
                # Never spawn an uninitialized Nemesis right on top of an active opponent
                if self.nem is None and i_nem is not None and self.opp is not None and i_opp is None:
                    if float(np.linalg.norm(pos_arr[i_nem] - opp_pred)) < self.min_robot_separation:
                        continue
                # Never let opponent spawn on or steal a detection inside a fresh/solo Nemesis's zone
                if i_opp is not None and i_nem is None and nem_enforce_zone:
                    if float(np.linalg.norm(pos_arr[i_opp] - nem_pred)) < self.min_robot_separation:
                        continue
                # One-class solo guard: never hallucinate an opponent when solo Nemesis missed its gate
                if nemesis_class is None and self.opp is None and self.nem is not None and i_nem is None and i_opp is not None:
                    continue

                total = c_nem + c_opp
                if total < best_total:
                    best_total = total
                    best_pair = (i_nem, i_opp)

        best_nem, best_opp = best_pair
        nem_reacq = best_nem is not None and best_nem in reacquire_slots["nem"]
        opp_reacq = best_opp is not None and best_opp in reacquire_slots["opp"]
        nem_info = self._apply_slot("nem", best_nem, norm_dets, pos_arr, t_now, reacquired=nem_reacq)
        opp_info = self._apply_slot("opp", best_opp, norm_dets, pos_arr, t_now, reacquired=opp_reacq)
        return (nem_info, opp_info)

    def _apply_slot(
        self,
        slot: str,
        idx: Optional[int],
        norm_dets: Sequence[TrackDetection],
        pos_arr: Sequence[np.ndarray],
        t_now: float,
        *,
        reacquired: bool = False,
    ):
        track = self.nem if slot == "nem" else self.opp
        pending = self._pending_nem if slot == "nem" else self._pending_opp
        info = None

        if track is not None:
            pending = None
            if idx is not None:
                if reacquired:
                    track = self._new_track(pos_arr[idx], t_now)
                else:
                    track.update_with_detection(pos_arr[idx], t_now)
                info = (tuple(track.pos), norm_dets[idx].orig_idx)
            else:
                track.coast(t_now)
                info = (tuple(track.pos), None)
        else:
            if idx is None:
                pending = None
            else:
                pos = pos_arr[idx]
                if pending is not None and float(np.linalg.norm(pos - pending.pos)) <= self.confirm_max_dist:
                    new_count = pending.count + 1
                    if new_count >= self.confirm_frames:
                        track = self._new_track(pending.pos, pending.t)
                        track.update_with_detection(pos, t_now)
                        pending = None
                        info = (tuple(track.pos), norm_dets[idx].orig_idx)
                    else:
                        pending = _PendingTrack(pos=pos.copy(), t=t_now, count=new_count)
                elif self.confirm_frames <= 1:
                    track = self._new_track(pos, t_now)
                    pending = None
                    info = (tuple(track.pos), norm_dets[idx].orig_idx)
                else:
                    pending = _PendingTrack(pos=pos.copy(), t=t_now, count=1)

        if slot == "nem":
            self.nem = track
            self._pending_nem = pending
        else:
            self.opp = track
            self._pending_opp = pending
        return info

    # ---------- Direct one-class and two-class step APIs ----------

    def step(self, arena_positions, t_now: float):
        """One-class tracker step (detector cannot distinguish Nemesis from opponent).

        arena_positions: list of (x, y) arena-coord positions for each detection.

        Returns (nem_info, opp_info) where each is:
            (arena_pos_tuple, det_index) if track exists, else None.
            det_index is int if matched to a detection, None if coasting.
        """
        t_now = float(t_now)
        self._drop_expired(t_now)

        valid_indices = [i for i, p in enumerate(arena_positions) if _is_finite_pos(p)]

        # No tracks yet — initialise from detections (leftmost = nemesis)
        if self.nem is None and self.opp is None:
            if not valid_indices:
                return (None, None)
            ordered = sorted(valid_indices, key=lambda i: arena_positions[i][0])
            nem_di = ordered[0]
            self.nem = self._new_track(arena_positions[nem_di], t_now)
            nem_info = (tuple(self.nem.pos), nem_di)

            opp_info = None
            for di in ordered[1:]:
                if _dist(arena_positions[di], self.nem.pos) >= self.min_robot_separation:
                    self.opp = self._new_track(arena_positions[di], t_now)
                    opp_info = (tuple(self.opp.pos), di)
                    break
            return (nem_info, opp_info)

        nem_pred = self.nem.predict(t_now) if self.nem else None
        opp_pred = self.opp.predict(t_now) if self.opp else None
        nem_gate = self._gate_radius(self.nem, t_now) if self.nem else 0.0
        opp_gate = self._gate_radius(self.opp, t_now) if self.opp else 0.0
        nem_pen = self._coasting_penalty(self.nem, t_now) if self.nem else 0.0
        opp_pen = self._coasting_penalty(self.opp, t_now) if self.opp else 0.0

        # Exact minimum-cost assignment for <= 2 tracks with gating and mutual exclusion
        assignments = {}  # 'nem' | 'opp' -> det_index
        if valid_indices:
            if self.nem is not None and self.opp is not None:
                best_pair = None
                best_cost = math.inf
                for dn in valid_indices:
                    d_nem = _dist(nem_pred, arena_positions[dn])
                    if d_nem > nem_gate:
                        continue
                    for do in valid_indices:
                        if do == dn:
                            continue
                        d_opp = _dist(opp_pred, arena_positions[do])
                        if d_opp > opp_gate:
                            continue
                        if _dist(arena_positions[dn], arena_positions[do]) < self.min_robot_separation:
                            continue
                        cost = (d_nem + nem_pen) + (d_opp + opp_pen)
                        if cost < best_cost:
                            best_cost = cost
                            best_pair = (dn, do)

                if best_pair is not None:
                    assignments["nem"] = best_pair[0]
                    assignments["opp"] = best_pair[1]
                else:
                    # Fall back to single-track match; prioritize fresh Nemesis over coasting opponent
                    best_single = None
                    best_single_key = (math.inf, 1)
                    nem_fresh = self.nem.coast_age(t_now) <= NEMESIS_EXCLUSION_COAST_S
                    for di in valid_indices:
                        d_nem = _dist(nem_pred, arena_positions[di])
                        if d_nem <= nem_gate:
                            key = (d_nem + nem_pen, 0)
                            if key < best_single_key:
                                best_single_key = key
                                best_single = ("nem", di)

                        d_opp = _dist(opp_pred, arena_positions[di])
                        if d_opp <= opp_gate:
                            # Do not let opponent steal a detection sitting right on a fresh Nemesis
                            if nem_fresh and _dist(arena_positions[di], nem_pred) < self.min_robot_separation:
                                continue
                            key = (d_opp + opp_pen, 1)
                            if key < best_single_key:
                                best_single_key = key
                                best_single = ("opp", di)

                    if best_single is not None:
                        assignments[best_single[0]] = best_single[1]
            elif self.nem is not None:
                best_di = min(
                    (di for di in valid_indices if _dist(nem_pred, arena_positions[di]) <= nem_gate),
                    key=lambda di: _dist(nem_pred, arena_positions[di]),
                    default=None,
                )
                if best_di is not None:
                    assignments["nem"] = best_di
            elif self.opp is not None:
                best_di = min(
                    (di for di in valid_indices if _dist(opp_pred, arena_positions[di]) <= opp_gate),
                    key=lambda di: _dist(opp_pred, arena_positions[di]),
                    default=None,
                )
                if best_di is not None:
                    assignments["opp"] = best_di

        # Update matched tracks / coast unmatched
        nem_info = None
        opp_info = None

        if self.nem is not None:
            if "nem" in assignments:
                di = assignments["nem"]
                self.nem.update_with_detection(arena_positions[di], t_now)
                nem_info = (tuple(self.nem.pos), di)
            else:
                self.nem.coast(t_now)
                nem_info = (tuple(self.nem.pos), None)

        if self.opp is not None:
            if "opp" in assignments:
                di = assignments["opp"]
                self.opp.update_with_detection(arena_positions[di], t_now)
                opp_info = (tuple(self.opp.pos), di)
            else:
                self.opp.coast(t_now)
                opp_info = (tuple(self.opp.pos), None)

        assigned_dets = set(assignments.values())
        unassigned = [di for di in valid_indices if di not in assigned_dets]

        # Solo Nemesis re-acquisition after prolonged loss (never hallucinate an opponent)
        if (
            self.nem is not None
            and "nem" not in assignments
            and self.opp is None
            and unassigned
            and self.nem.coast_age(t_now) >= self.reacquire_timeout
        ):
            best_di = min(unassigned, key=lambda di: _dist(self.nem.pos, arena_positions[di]))
            self.nem = self._new_track(arena_positions[best_di], t_now)
            nem_info = (tuple(self.nem.pos), best_di)
            assigned_dets.add(best_di)
            unassigned = [di for di in unassigned if di != best_di]

        # Spawn missing Nemesis track from an unassigned detection away from opponent
        if self.nem is None and unassigned:
            for di in unassigned:
                if self.opp is not None and _dist(arena_positions[di], self.opp.pos) < self.min_robot_separation:
                    continue
                self.nem = self._new_track(arena_positions[di], t_now)
                nem_info = (tuple(self.nem.pos), di)
                assigned_dets.add(di)
                unassigned = [idx for idx in unassigned if idx != di]
                break

        # Spawn missing opponent track ONLY when Nemesis itself is matched this frame
        # and a distinct second detection exists outside Nemesis's physical footprint.
        if self.opp is None and self.nem is not None and nem_info is not None and nem_info[1] is not None and unassigned:
            for di in unassigned:
                if _dist(arena_positions[di], self.nem.pos) < self.min_robot_separation:
                    continue
                self.opp = self._new_track(arena_positions[di], t_now)
                opp_info = (tuple(self.opp.pos), di)
                break

        return (nem_info, opp_info)

    def step_two_class(
        self,
        arena_positions,
        nem_candidates: Sequence[int],
        opp_candidates: Sequence[int],
        t_now: float,
        confidences: Optional[Sequence[float]] = None,
    ):
        """Two-class tracker step with track consistency, gating, and Nemesis exclusion.

        Prefers detections consistent with existing tracks (so a distant background
        false positive cannot hijack the opponent track), enforces strict index and
        arena-space separation from Nemesis, and cleanly acquires/re-acquires when
        no prior track exists or after ``reacquire_timeout``.
        """
        t_now = float(t_now)
        self._drop_expired(t_now)
        n_pos = len(arena_positions)

        def conf(i: int) -> float:
            if confidences is not None and 0 <= i < len(confidences):
                return float(confidences[i])
            return 1.0

        valid_nem = [i for i in nem_candidates if 0 <= i < n_pos and _is_finite_pos(arena_positions[i])]
        valid_opp_raw = [i for i in opp_candidates if 0 <= i < n_pos and _is_finite_pos(arena_positions[i])]

        # ── 1. Select & update Nemesis ───────────────────────────────────
        nem_idx: Optional[int] = None
        nem_reacquired = False
        if valid_nem:
            if self.nem is None:
                nem_idx = max(valid_nem, key=conf)
            else:
                nem_pred = self.nem.predict(t_now)
                nem_gate = self._gate_radius(self.nem, t_now)
                in_gate = [i for i in valid_nem if _dist(arena_positions[i], nem_pred) <= nem_gate]
                if in_gate:
                    nem_idx = min(in_gate, key=lambda i: (_dist(arena_positions[i], nem_pred), -conf(i)))
                elif self.nem.coast_age(t_now) >= self.reacquire_timeout:
                    nem_idx = max(valid_nem, key=conf)
                    nem_reacquired = True

        nem_info = None
        if nem_idx is not None:
            if self.nem is None or nem_reacquired:
                self.nem = self._new_track(arena_positions[nem_idx], t_now)
            else:
                self.nem.update_with_detection(arena_positions[nem_idx], t_now)
            nem_info = (tuple(self.nem.pos), nem_idx)
        elif self.nem is not None:
            self.nem.coast(t_now)
            nem_info = (tuple(self.nem.pos), None)

        # ── 2. Filter opponent candidates against Nemesis (index + arena) ──
        enforce_nem_zone = self.nem is not None and (
            nem_idx is not None
            or self.opp is None
            or self.nem.coast_age(t_now) <= NEMESIS_EXCLUSION_COAST_S
        )
        valid_opp = []
        for i in valid_opp_raw:
            if i == nem_idx:
                continue
            if enforce_nem_zone and _dist(arena_positions[i], self.nem.pos) < self.min_robot_separation:
                continue
            valid_opp.append(i)

        # ── 3. Select & update opponent (track-consistent, gated) ────────
        opp_idx: Optional[int] = None
        opp_reacquired = False
        if valid_opp:
            if self.opp is None:
                opp_idx = max(valid_opp, key=conf)
            else:
                opp_pred = self.opp.predict(t_now)
                opp_gate = self._gate_radius(self.opp, t_now)
                in_gate = [i for i in valid_opp if _dist(arena_positions[i], opp_pred) <= opp_gate]
                if in_gate:
                    opp_idx = min(in_gate, key=lambda i: (_dist(arena_positions[i], opp_pred), -conf(i)))
                elif self.opp.coast_age(t_now) >= self.reacquire_timeout:
                    opp_idx = max(valid_opp, key=conf)
                    opp_reacquired = True

        opp_info = None
        if opp_idx is not None:
            if self.opp is None or opp_reacquired:
                self.opp = self._new_track(arena_positions[opp_idx], t_now)
            else:
                self.opp.update_with_detection(arena_positions[opp_idx], t_now)
            opp_info = (tuple(self.opp.pos), opp_idx)
        elif self.opp is not None:
            self.opp.coast(t_now)
            opp_info = (tuple(self.opp.pos), None)

        return (nem_info, opp_info)

    def step_known(self, arena_positions, nem_idx, opp_idx, t_now: float):
        """Two-class wrapper taking pre-selected detection indices."""
        nem_cands = [nem_idx] if nem_idx is not None else []
        opp_cands = [opp_idx] if opp_idx is not None else []
        return self.step_two_class(arena_positions, nem_cands, opp_cands, t_now)
