"""
saw_policy_node: flies a drive-only (DRIVE_*) or hammer-saw (SAW_*) RL policy
trained in auton_training on Nemesis, wrapped by the deterministic SafetyShield.

Human operates all weapon controls; this node outputs drive commands only
(blade=-1.0, arm=0.0 unconditionally via SafetyShield's hard weapon-off
interlock) to /policy/channels, where channel_mux is the sole arbiter.

In
    /nemesis/centroid, /opponent/centroid   geometry_msgs/PointStamped, arena coordinates from the
                                            dashboard backend (point.z = 1 marks a coasted position)
    /nemesis/imu                            sensor_msgs/Imu: yaw rate and orientation (required)
    /nemesis/override                       std_msgs/Bool: true = manual (default), false = auton.
                                            Must arrive at > 4 Hz (0.25 s heartbeat watchdog).
    /nemesis/policy/reset                   std_msgs/Empty: the next release of override starts a new fight
    /nemesis/weapon/erpm                    std_msgs/Float64: blade speed, used only if blade_full_erpm is set
Out
    /nemesis/policy/status                  std_msgs/String, JSON, 10 Hz, for the dashboard only:
                                            state (waiting, manual, stale, bell or driving), detail,
                                            fightOn, timeLeftS, swingsLeft, swings, headingRad (in the
                                            camera's arena coordinates), weaponEnabled, bandDir (the
                                            arena direction of the BattleBox's band wall)
    /policy/channels                        std_msgs/Float32MultiArray [left, right, blade, arm]
                                            left, right  tread speed, -1..1 (filtered by SafetyShield)
                                            blade        -1.0 always (human controls weapon)
                                            arm           0.0 always (human controls weapon)

Parameters are documented in config/saw_policy.yaml.
"""
import json
import math
import os
import sys
from pathlib import Path

import rclpy
from geometry_msgs.msg import PointStamped
from rcl_interfaces.msg import ParameterDescriptor
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from rclpy.time import Time
from sensor_msgs.msg import Imu
from std_msgs.msg import Bool, Empty, Float32MultiArray, Float64, String

from nemesis_policy_engine.safety_shield import (
    NEUTRAL_CHANNELS,
    SafetyShield,
    ShieldConfig,
    parse_keep_out,
)


def _wrap(a):
    return (a + math.pi) % (2 * math.pi) - math.pi


def validate_checkpoint_state_dict(state_dict, checkpoint: str = ""):
    """Raise RuntimeError if any tensor in a policy state_dict contains NaN or Inf."""
    import torch

    bad_tensors = [
        name
        for name, tensor in state_dict.items()
        if isinstance(tensor, torch.Tensor) and not torch.isfinite(tensor).all()
    ]
    if bad_tensors:
        label = checkpoint or "<checkpoint>"
        raise RuntimeError(
            f"Checkpoint {label} contains {len(bad_tensors)} NaN/Inf tensor(s) "
            f"(e.g. {bad_tensors[:3]}); refusing to fly a corrupted policy."
        )


def _find_auton_dir(given=""):
    """auton_training/, from the parameter, NEMESIS_ROOT, or this file's place in the repository."""
    tried = []
    for base in (given, os.path.join(os.environ.get("NEMESIS_ROOT", ""), "auton_training") if os.environ.get("NEMESIS_ROOT") else "",
                 str(Path(os.path.realpath(__file__)).parents[2] / "auton_training")):
        if base:
            tried.append(base)
            if (Path(base) / "deploy.py").is_file():
                return str(Path(base).resolve())
    raise FileNotFoundError("auton_training/deploy.py not found (looked in " + ", ".join(tried)
                            + "). Set the auton_dir parameter or NEMESIS_ROOT.")


class SawPolicyNode(Node):
    def __init__(self):
        super().__init__("saw_policy_node")
        P = lambda name, default: self.declare_parameter(name, default).value

        # The simulator's code is plain scripts, not a package: put its folder on the path.
        # It runs on the GPU when there is one (DODGE_DEVICE=cpu forces the CPU).
        auton = _find_auton_dir(str(P("auton_dir", "")))
        if auton not in sys.path:
            sys.path.insert(0, auton)
        import torch
        torch.set_num_threads(2)
        from config import CTRL_DT
        from deploy import Arena, HeadingEstimator, PilotConfig, SawPilot

        # checkpoint_override is the launch file's `checkpoint:=` argument; empty leaves the settings file's choice
        checkpoint = (str(P("checkpoint_override", "")) or str(P("checkpoint", ""))
                      or os.path.join(auton, "ppo_models", "saw_v11_run1", "SAW_latest.pt"))
        if not os.path.isabs(checkpoint):
            checkpoint = os.path.join(auton, checkpoint)

        # Where the camera's arena coordinates sit in the policy's frame
        units = str(P("units", "ft"))
        if units not in ("ft", "m"):
            raise ValueError(f"units must be ft or m, not {units!r}")
        width, height = float(P("arena_width_ft", 0.0)), float(P("arena_height_ft", 0.0))
        self.arena = Arena(width or None, height or None, units_ft=1.0 if units == "ft" else 1.0 / 0.3048,
                           origin=str(P("origin", "corner")), y_down=bool(P("y_down", False)))

        cfg = PilotConfig(
            half_len=float(P("half_len_ft", 0.9)), half_wid=float(P("half_wid_ft", 1.8)),
            half_track=float(P("half_track_ft", 1.48)),
            reach=float(P("reach_ft", 0.8)), tip=float(P("tip_ft", 0.6)),
            latency=float(P("latency_s", 0.15)), cmd_lat=float(P("cmd_latency_s", 0.07)),
            fire_s=float(P("fire_s", 0.35)), retract_s=float(P("retract_s", 0.50)),
            arm_drive_s=float(P("arm_drive_s", 0.0)) or None, arm_return_s=float(P("arm_return_s", 0.0)) or None,
            swings=int(P("swings", 10)), fight_s=float(P("fight_seconds", 180.0)),
            opp_kind=str(P("opponent_kind", "horizontal")),
            opp_half_len=float(P("opponent_half_len_ft", 2.5)), opp_half_wid=float(P("opponent_half_wid_ft", 1.0)),
            opp_fore=float(P("opponent_weapon_fore_ft", 2.5)), opp_rad=float(P("opponent_weapon_rad_ft", 1.5)),
            opp_wide=float(P("opponent_weapon_wide_ft", 0.0)))

        # Drive-only operation: human controls all weapon functions.
        self.weapon_enabled = bool(P("weapon_enabled", False))
        self.pilot = SawPilot(checkpoint, cfg, self.arena, drive_only_spoof=not self.weapon_enabled)
        validate_checkpoint_state_dict(self.pilot.agent.state_dict(), checkpoint)
        self.heading = HeadingEstimator(lag_s=max(0.0, cfg.latency - cfg.cmd_lat))

        self.stop_at_bell = bool(P("stop_at_bell", False))
        self.override_timeout_s = float(P("override_timeout_s", 0.25))
        self.opp_weapon_stale_s = max(0.0, float(P("opp_weapon_stale_s", 0.25)))
        self.gyro_sign = float(P("gyro_sign", 1.0))
        self.yaw_source = str(P("yaw_source", "orientation"))
        self.use_flow_yaw = bool(P("use_flow_yaw", True))
        if self.yaw_source not in ("orientation", "gyro"):
            raise ValueError(f"yaw_source must be orientation or gyro, not {self.yaw_source!r}")
        raw_hdg = self.declare_parameter(
            "initial_heading", "opponent",
            descriptor=ParameterDescriptor(dynamic_typing=True),
        ).value
        self.initial_heading = str(raw_hdg).strip()
        if self.initial_heading != "opponent":
            hdg_val = float(self.initial_heading)           # degrees; fail now, not at the bell
            if not math.isfinite(hdg_val):
                raise ValueError(f"initial_heading must be finite degrees or 'opponent', not {raw_hdg!r}")
        self.blade_full_erpm = float(P("blade_full_erpm", 0.0))

        # SafetyShield parameters
        keep_out_raw = self.declare_parameter(
            "keep_out", [], descriptor=ParameterDescriptor(dynamic_typing=True)
        ).value
        keep_out_sim = []
        for x0, x1, y0, y1 in parse_keep_out(keep_out_raw):
            sx0, sy0 = self.arena.to_sim(x0, y0)
            sx1, sy1 = self.arena.to_sim(x1, y1)
            keep_out_sim.append((min(sx0, sx1), max(sx0, sx1), min(sy0, sy1), max(sy0, sy1)))
        shield_cfg = ShieldConfig(
            own_warn_s=float(P("own_warn_s", 0.25)),
            own_stale_s=float(P("own_stale_s", 0.75)),
            imu_warn_s=float(P("imu_warn_s", 0.25)),
            imu_stale_s=float(P("imu_stale_s", 0.85)),
            opp_warn_s=float(P("opp_warn_s", 0.50)),
            opp_stale_s=float(P("opp_stale_s", 1.5)),
            imu_frozen_s=float(P("imu_frozen_s", 0.90)),
            stop_on_heading_mismatch=bool(P("stop_on_heading_mismatch", False)),
            soft_margin_ft=float(P("soft_margin_ft", 2.5)),
            hard_margin_ft=float(P("hard_margin_ft", 0.8)),
            robot_radius_ft=max(cfg.half_len, cfg.half_wid),
            max_throttle=float(P("max_throttle", 0.4)),
            max_turn=float(P("max_turn", 0.6)),
            max_dcmd_per_s=float(P("max_dcmd_per_s", 5.0)),
            tread_k=self.pilot.tread_k,
            keep_out=tuple(keep_out_sim),
        )
        self.shield = SafetyShield(shield_cfg)
        self.recovery_ramp_s = max(0.0, float(P("recovery_ramp_s", 0.40)))

        # Latest sensor values
        self._own = self._opp = None          # (x, y) simulator feet, last real detection
        self._own_t = self._opp_t = None      # rclpy Time of last real detection (never refreshed by coasting)
        self._own_coasting = False
        self._opp_coasting = False
        self._own_prev = None                 # previous fresh own fix for velocity estimate
        self._own_prev_t = None
        self._own_vel = (0.0, 0.0)            # estimated world velocity (vx, vy) ft/s
        self._own_new = False                 # a new own fix since the last control step
        self._gyro = 0.0
        self._imu_t = None
        self._imu_stamp = None                # header time of the last IMU message, s
        self._imu_last_sig = None             # (stamp, gz, qw, qx, qy, qz) for frozen-IMU detection
        self._imu_change_t = None             # last time IMU packet content changed
        self._imu_moving_since = None         # time we started commanding motion without stopping
        self._yaw_last = None                 # IMU orientation yaw at the last message
        self._dyaw = 0.0                      # yaw turned through since the last control step
        self._flow_dyaw_since_imu = 0.0       # optical-flow dyaw applied since last IMU anchor (prevents double-count)
        self._flow_omega = 0.0                # latest optical-flow yaw rate (rad/s) for inter-IMU backup
        self._flow_t = None                   # rclpy Time of latest valid optical-flow dyaw
        self._erpm = None

        # Signal-loss & clean-recovery tracking
        self._stale_reason = None
        self._stale_since = None
        self._imu_was_lost = False
        self._own_was_lost = False
        self._recovered_at = None             # rclpy Time when autonomous control resumed after dropout/manual

        # Auton is NEVER on by default: start in MANUAL until fresh override=False heartbeat arrives
        self._override = True
        self._override_t = None
        self._fight_on = False                # the policy has had the robot in this fight
        self._paused_at = None                # when the policy stopped driving in this fight (None: it is driving)
        self._tracking = False                # the heading estimate is running
        self._throttle = 0.0
        self._last_lr = (0.0, 0.0)
        self._bell_said = False
        self._state, self._detail = "waiting", ""   # what the control loop last did, for the status

        self.create_subscription(PointStamped, "/nemesis/centroid", self._on_own, 10)
        self.create_subscription(PointStamped, "/opponent/centroid", self._on_opp, 10)
        self.create_subscription(Imu, "/nemesis/imu", self._on_imu, 50)
        self.create_subscription(Float32MultiArray, "/nemesis/flow_dyaw", self._on_flow_dyaw, 20)
        self.create_subscription(Bool, "/nemesis/override", self._on_override, 10)
        self.create_subscription(Empty, "/nemesis/policy/reset", self._on_reset, 10)
        self.create_subscription(Float64, "/nemesis/weapon/erpm", self._on_erpm, 10)
        self.pub = self.create_publisher(Float32MultiArray, "/policy/channels", 10)
        self.status_pub = self.create_publisher(String, "/nemesis/policy/status", 10)
        self.dt = CTRL_DT
        self.create_timer(CTRL_DT, self._tick)
        self.create_timer(0.1, self._publish_status)

        meta = self.pilot.meta
        mode_str = "drive-only (2-act)" if self.pilot.drive_only else (
            "saw (4-act, drive-only spoof)" if self.pilot.drive_only_spoof else "saw (4-act)"
        )
        self.get_logger().info(
            f"Policy {os.path.relpath(checkpoint, auton)} [{mode_str}, update {meta.get('update')}, "
            f"{self.pilot.agent.obs_dim} inputs]. "
            f"Arena {self.arena.width:.0f} x {self.arena.height:.0f} ft"
            f"{' (BattleBox walls)' if self.arena.wall is not None else ' (plain)'}, "
            f"IMU yaw_source={self.yaw_source} gyro_sign={self.gyro_sign:+.1f}. "
            f"Shield caps: thr<={shield_cfg.max_throttle:.2f}, turn<={shield_cfg.max_turn:.2f}, "
            f"slew<={shield_cfg.max_dcmd_per_s:.1f}/s, soft={shield_cfg.soft_margin_ft:.1f}ft, "
            f"hard={shield_cfg.hard_margin_ft:.1f}ft. Default MANUAL; publishing /policy/channels (weapon locked off).")

    # ── Sensors ───────────────────────────────────────────────────────────

    def _msg_time(self, msg):
        stamp = msg.header.stamp
        if stamp.sec == 0 and stamp.nanosec == 0:
            return self.get_clock().now()
        return Time.from_msg(stamp, clock_type=self.get_clock().clock_type)

    def _on_own(self, msg):
        if not (math.isfinite(msg.point.x) and math.isfinite(msg.point.y) and math.isfinite(msg.point.z)):
            self.get_logger().warn("Ignoring non-finite /nemesis/centroid.", throttle_duration_sec=2)
            return
        pos = self.arena.to_sim(msg.point.x, msg.point.y)
        if not (math.isfinite(pos[0]) and math.isfinite(pos[1])):
            self.get_logger().warn("Ignoring non-finite transformed /nemesis/centroid.", throttle_duration_sec=2)
            return
        if msg.point.z > 0.5:                 # the tracker is coasting: not a fix, keep the last real one
            self._own_coasting = True
            return
        t = self._msg_time(msg)
        if self._own_prev is not None and self._own_prev_t is not None:
            dt = (t - self._own_prev_t).nanoseconds / 1e9
            if 0.005 <= dt <= 0.5:
                vx = (pos[0] - self._own_prev[0]) / dt
                vy = (pos[1] - self._own_prev[1]) / dt
                if math.isfinite(vx) and math.isfinite(vy):
                    self._own_vel = (0.5 * self._own_vel[0] + 0.5 * vx, 0.5 * self._own_vel[1] + 0.5 * vy)
        self._own_prev = pos
        self._own_prev_t = t
        self._own = pos
        self._own_t = t
        self._own_new = True
        self._own_coasting = False

    def _on_opp(self, msg):
        if not (math.isfinite(msg.point.x) and math.isfinite(msg.point.y) and math.isfinite(msg.point.z)):
            self.get_logger().warn("Ignoring non-finite /opponent/centroid.", throttle_duration_sec=2)
            return
        pos = self.arena.to_sim(msg.point.x, msg.point.y)
        if not (math.isfinite(pos[0]) and math.isfinite(pos[1])):
            self.get_logger().warn("Ignoring non-finite transformed /opponent/centroid.", throttle_duration_sec=2)
            return
        if msg.point.z > 0.5:
            # Opponent is coasting: keep weapon disarmed and do not refresh _opp_t
            self._opp_coasting = True
            return
        self._opp = pos
        self._opp_t = self._msg_time(msg)
        self._opp_coasting = False

    def _on_imu(self, msg):
        q = msg.orientation
        g = msg.angular_velocity
        acc = msg.linear_acceleration
        vals = (
            float(q.w), float(q.x), float(q.y), float(q.z),
            float(g.x), float(g.y), float(g.z),
            float(acc.x), float(acc.y), float(acc.z),
        )
        if not all(math.isfinite(v) for v in vals):
            self.get_logger().warn("Ignoring non-finite /nemesis/imu packet.", throttle_duration_sec=2)
            return
        stamp = msg.header.stamp.sec + 1e-9 * msg.header.stamp.nanosec
        if not math.isfinite(stamp):
            self.get_logger().warn("Ignoring /nemesis/imu packet with non-finite stamp.", throttle_duration_sec=2)
            return

        qw, qx, qy, qz = vals[:4]
        gx_raw, gy_raw, gz_raw = vals[4:7]
        ax_raw, ay_raw, az_raw = vals[7:10]
        if max(abs(gx_raw), abs(gy_raw), abs(gz_raw)) > 40.0 or max(abs(ax_raw), abs(ay_raw), abs(az_raw)) > 250.0:
            self.get_logger().warn("Ignoring physically corrupt /nemesis/imu packet (gyro/accel spike).", throttle_duration_sec=2)
            return
        norm = math.sqrt(qw * qw + qx * qx + qy * qy + qz * qz)
        if self.yaw_source == "orientation":
            if not (0.5 <= norm <= 2.5):
                self.get_logger().warn(
                    f"Ignoring /nemesis/imu packet with invalid quaternion norm={norm:.3f}.",
                    throttle_duration_sec=2,
                )
                return
            qw, qx, qy, qz = qw / norm, qx / norm, qy / norm, qz / norm
            yaw = self.gyro_sign * math.atan2(2.0 * (qw * qz + qx * qy), 1.0 - 2.0 * (qy * qy + qz * qz))
            if not math.isfinite(yaw):
                self.get_logger().warn("Ignoring /nemesis/imu packet with non-finite yaw.", throttle_duration_sec=2)
                return
            if self._yaw_last is not None:
                imu_dyaw = _wrap(yaw - self._yaw_last)
                # Subtract optical-flow dyaw already applied since the previous IMU packet so
                # heading snaps cleanly to exact BNO08x quaternion with ZERO double-counting or drift.
                flow_acc = float(getattr(self, "_flow_dyaw_since_imu", 0.0))
                self._dyaw += _wrap(imu_dyaw - flow_acc)
            self._flow_dyaw_since_imu = 0.0
            self._yaw_last = yaw
        elif self._imu_stamp is not None:
            dt = stamp - self._imu_stamp
            if math.isfinite(dt):
                imu_dyaw = (self.gyro_sign * gz_raw) * min(max(dt, 0.0), 0.2)
                flow_acc = float(getattr(self, "_flow_dyaw_since_imu", 0.0))
                self._dyaw += _wrap(imu_dyaw - flow_acc)
            self._flow_dyaw_since_imu = 0.0

        now = self.get_clock().now()
        # Exclude header stamp (PC arrival time) so retransmitted frozen sensor data trips imu_frozen_s
        sig = (gz_raw, float(q.w), float(q.x), float(q.y), float(q.z), vals[7], vals[8], vals[9])
        if sig != self._imu_last_sig:
            self._imu_last_sig = sig
            self._imu_change_t = now
        self._gyro = self.gyro_sign * gz_raw
        self._imu_stamp = stamp
        self._imu_t = now

    def _on_flow_dyaw(self, msg):
        """Inter-IMU optical-flow rotation [dyaw_rad, omega_rps, dt_s, inliers] in arena coords."""
        if not bool(getattr(self, "use_flow_yaw", True)):
            return
        data = msg.data
        if len(data) < 2:
            return
        dyaw_arena = float(data[0])
        omega_arena = float(data[1])
        if not (math.isfinite(dyaw_arena) and math.isfinite(omega_arena)):
            return
        if abs(dyaw_arena) > 0.65 or abs(omega_arena) > 16.0:
            return
        # Mirror sign if arena.y_down is True (matches arena.heading_to_sim)
        dyaw_sim = -dyaw_arena if getattr(self.arena, "y_down", False) else dyaw_arena
        omega_sim = -omega_arena if getattr(self.arena, "y_down", False) else omega_arena
        # Only bridge between IMU packets once IMU has initialized
        if self._yaw_last is not None or self._imu_stamp is not None:
            self._dyaw += dyaw_sim
            self._flow_dyaw_since_imu = float(getattr(self, "_flow_dyaw_since_imu", 0.0)) + dyaw_sim
            self._flow_omega = omega_sim
            self._flow_t = self.get_clock().now()

    def _on_erpm(self, msg):
        if math.isfinite(msg.data):
            self._erpm = float(msg.data)

    def _on_override(self, msg):
        self._override = bool(msg.data)
        self._override_t = self.get_clock().now()

    def _reset_imu_deltas(self):
        """Clear IMU delta & frozen-packet state so recovery starts cleanly without a yaw jump."""
        self._dyaw = 0.0
        self._flow_dyaw_since_imu = 0.0
        self._flow_omega = 0.0
        self._flow_t = None
        self._gyro = 0.0
        self._yaw_last = None
        self._imu_stamp = None
        self._imu_last_sig = None
        self._imu_change_t = None
        self._imu_moving_since = None

    def _on_reset(self, _msg):
        self._fight_on = False
        self._paused_at = None
        self._bell_said = False
        self._stale_reason = None
        self._stale_since = None
        self._imu_was_lost = False
        self._own_was_lost = False
        self._own_vel = (0.0, 0.0)
        self._own_prev = None
        self._own_prev_t = None
        self._reset_imu_deltas()
        self.shield.reset()
        self.get_logger().info("Reset: the next time the policy has the robot starts a new fight.")

    # ── Control step ──────────────────────────────────────────────────────

    def _age(self, t):
        return (self.get_clock().now() - t).nanoseconds / 1e9

    def _publish_neutral(self):
        """Actively publish neutral [0.0, 0.0, -1.0, 0.0] on /policy/channels (bypasses slew limiter)."""
        stop_cmd = self.shield.safety_stop()
        self._last_lr = (0.0, 0.0)
        self._imu_moving_since = None
        msg = Float32MultiArray()
        msg.data = list(NEUTRAL_CHANNELS)
        self.pub.publish(msg)
        return stop_cmd

    def _tick(self):
        log = self.get_logger()
        now = self.get_clock().now()
        dyaw, self._dyaw = self._dyaw, 0.0
        fresh, self._own_new = self._own_new, False

        # Override heartbeat watchdog: if override hasn't arrived in > 0.25 s, treat as MANUAL
        override_stale = (self._override_t is None) or (self._age(self._override_t) > self.override_timeout_s)
        in_manual = self._override or override_stale

        if self._own is None or self._opp is None or self._imu_t is None:
            missing = [(name, topic) for name, topic, have in (
                ("our position", "/nemesis/centroid", self._own is not None),
                ("their position", "/opponent/centroid", self._opp is not None),
                ("the IMU", "/nemesis/imu", self._imu_t is not None)) if not have]
            self._state, self._detail = "waiting", "waiting for " + ", ".join(name for name, _ in missing)
            self._publish_neutral()
            self._pause()
            log.info("Waiting for " + ", ".join(f"{name} ({topic})" for name, topic in missing) + ".",
                     throttle_duration_sec=5)
            return

        x, y = self._own
        ex, ey = self._opp
        dist = math.hypot(ex - x, ey - y)

        own_age = self._age(self._own_t)
        opp_age = self._age(self._opp_t)
        imu_age = self._age(self._imu_t)

        if in_manual:
            if imu_age > self.shield.cfg.imu_stale_s:
                self._reset_imu_deltas()
                self._imu_was_lost = True
            elif math.isfinite(x) and math.isfinite(y) and math.isfinite(ex) and math.isfinite(ey) and math.isfinite(dyaw):
                if not self._tracking:
                    self.heading.reset(self._first_heading(x, y, ex, ey))
                    self._tracking = True
                self.heading.update(x, y, fresh, self._gyro, dyaw, 0.0, dist)
            if override_stale and not self._override:
                log.warn(f"Override heartbeat stale (> {self.override_timeout_s:.2f} s): holding MANUAL neutral.",
                         throttle_duration_sec=2)
            self._state, self._detail = "manual", ""
            self._publish_neutral()
            self._pause()
            return

        # Detect frozen IMU packets while commanding motion
        moving = max(abs(self._last_lr[0]), abs(self._last_lr[1])) > self.shield.cfg.imu_frozen_cmd_thresh
        if moving:
            if self._imu_moving_since is None:
                self._imu_moving_since = now
            frozen_for = min(
                self._age(self._imu_change_t) if self._imu_change_t is not None else 0.0,
                self._age(self._imu_moving_since),
            )
            imu_frozen = frozen_for > self.shield.cfg.imu_frozen_s
        else:
            self._imu_moving_since = None
            imu_frozen = False

        sensor_res = self.shield.check_sensors(
            self._own, self._opp, own_age, opp_age, imu_age, imu_frozen,
            self.arena.width, self.arena.height,
            self.heading.mismatch_streak,
            arena_off_x=self.arena.off_x, arena_off_y=self.arena.off_y,
        )
        if sensor_res.warning:
            log.warn(
                f"{sensor_res.warning}: streak={self.heading.mismatch_streak}, "
                f"innov={math.degrees(self.heading.last_innovation_rad):+.0f} deg, "
                f"yaw_source={self.yaw_source}, gyro_sign={self.gyro_sign:+.1f} "
                f"(speed_cap={sensor_res.speed_cap:.2f}).",
                throttle_duration_sec=1,
            )
        if not sensor_res.ok:
            if imu_age > self.shield.cfg.imu_stale_s or imu_frozen:
                self._imu_was_lost = True
                self._reset_imu_deltas()
            if own_age > self.shield.cfg.own_stale_s or "OWN_OUT_OF_ARENA" in sensor_res.reason:
                self._own_was_lost = True
                self._own_vel = (0.0, 0.0)
                self._own_prev = None
                self._own_prev_t = None
            if self._stale_reason is None:
                self._stale_reason = sensor_res.reason
                self._stale_since = now
                log.warn(f"SafetyShield STOP: {sensor_res.reason} — halting safely.")
            else:
                log.warn(f"SafetyShield STOP: {sensor_res.reason}.", throttle_duration_sec=1)
            self._state, self._detail = "stale", sensor_res.reason
            self._publish_neutral()
            self._pause()
            return

        # Clean recovery after IMU or camera dropout: reset heading/shield state to avoid jumps
        if self._stale_reason is not None or self._imu_was_lost or self._own_was_lost:
            outage_s = self._age(self._stale_since) if self._stale_since is not None else 0.0
            if self._imu_was_lost or self._own_was_lost:
                base_hdg = (
                    self.heading.heading
                    if (self._tracking and math.isfinite(self.heading.heading))
                    else self._first_heading(x, y, ex, ey)
                )
                self.heading.reset(base_hdg)
                self._tracking = True
                self.shield.reset()
                dyaw = 0.0
            if self._stale_reason is not None:
                log.info(
                    f"Signal recovered after {outage_s:.1f}s ({self._stale_reason} restored); ramping control smoothly."
                )
            self._stale_reason = None
            self._stale_since = None
            self._imu_was_lost = False
            self._own_was_lost = False
            self._recovered_at = now

        # Decay stale gyro smoothly during brief LoRa gaps (> 0.15 s); if fresh masked optical-flow
        # yaw rate is available (< 0.08 s old), blend it in as a live inter-IMU yaw-rate backup!
        gyro_eff = self._gyro * math.exp(-(imu_age - 0.15) / 0.20) if imu_age > 0.15 else self._gyro
        flow_t = getattr(self, "_flow_t", None)
        if bool(getattr(self, "use_flow_yaw", True)) and imu_age > 0.10 and flow_t is not None:
            flow_age = self._age(flow_t)
            if 0.0 <= flow_age <= 0.08 and math.isfinite(getattr(self, "_flow_omega", 0.0)):
                w_flow = min(1.0, (imu_age - 0.10) / 0.15)
                gyro_eff = (1.0 - w_flow) * gyro_eff + w_flow * float(self._flow_omega)

        # Keep the heading estimate running with healthy data
        if not self._tracking and math.isfinite(x) and math.isfinite(y) and math.isfinite(ex) and math.isfinite(ey):
            self.heading.reset(self._first_heading(x, y, ex, ey))
            self._tracking = True
        a = self.heading.update(x, y, fresh, gyro_eff, dyaw, self._throttle, dist) if self._tracking else 0.0

        if not self._fight_on:
            # The bell: both robots in their squares. The heading starts from where the robot was set down.
            self.pilot.reset()
            self.shield.reset()
            self.heading.reset(self._first_heading(x, y, ex, ey))
            a = self.heading.heading
            self._fight_on, self._paused_at = True, None
            self._recovered_at = now
            log.info(f"Fight started: {self.pilot.cfg.fight_s:.0f} s, "
                     f"heading {math.degrees(a):+.0f} deg, opponent {dist:.1f} ft away.")
        elif self._paused_at is not None:
            self.pilot.resume(self._age(self._paused_at))    # the fight clock kept running
            self._paused_at = None
            self._recovered_at = now

        if self.stop_at_bell and self.pilot.time_left <= 0.0:
            self._state, self._detail = "bell", ""
            if not self._bell_said:
                log.info("The fight clock has run out: the policy has stopped. "
                         "Publish std_msgs/Empty on /nemesis/policy/reset for another fight.")
                self._bell_said = True
            self._publish_neutral()
            return

        # Weapon disarm on opponent coasting/loss (and hard weapon-off interlock via SafetyShield)
        opp_unconfirmed = self._opp_coasting or (
            self.opp_weapon_stale_s > 0.0 and opp_age > self.opp_weapon_stale_s
        )
        weapon_allowed = self.weapon_enabled and not opp_unconfirmed and not self._own_coasting
        if self.weapon_enabled and not weapon_allowed:
            log.warn("Weapon disarmed (blade=-1.0, arm=0.0): opponent or own fix coasting/unconfirmed.",
                     throttle_duration_sec=1)

        self._state, self._detail = "driving", (sensor_res.warning or "")
        blade_read = -1.0
        if weapon_allowed and self.blade_full_erpm > 0.0 and self._erpm is not None and math.isfinite(self._erpm):
            blade_read = min(1.0, abs(self._erpm) / self.blade_full_erpm)

        # NaN/Inf guard on all inputs before RL policy inference
        if not all(math.isfinite(v) for v in (x, y, ex, ey, a, gyro_eff, dist, blade_read)):
            log.error("Non-finite policy input detected; commanding neutral stop and resetting pilot.",
                      throttle_duration_sec=1)
            self._publish_neutral()
            self._tracking = False
            self._throttle = 0.0
            self.pilot.reset()
            self.shield.reset()
            self._fight_on = False
            self._paused_at = None
            return

        cmd = self.pilot.step(x, y, ex, ey, a, gyro_eff, blade_read=blade_read)

        # NaN/Inf guard on RL policy outputs before SafetyShield / publishing
        if not all(
            math.isfinite(float(v))
            for v in (cmd.throttle, cmd.turn, cmd.left, cmd.right, cmd.blade, cmd.arm_motor)
        ):
            log.error(
                f"Non-finite policy command (thr={cmd.throttle}, turn={cmd.turn}, L={cmd.left}, R={cmd.right}); "
                "publishing neutral stop [0, 0, -1, 0] and resetting pilot.",
                throttle_duration_sec=1,
            )
            self._publish_neutral()
            self._throttle = 0.0
            self.pilot.reset()
            self.shield.reset()
            self._fight_on = False
            self._paused_at = None
            return

        # Smooth post-recovery authority ramp (prevents sudden lurch after dropout or manual->auton)
        eff_speed_cap = sensor_res.speed_cap
        eff_turn_cap = sensor_res.turn_cap
        ramp_s = float(getattr(self, "recovery_ramp_s", 0.0))
        rec_at = getattr(self, "_recovered_at", None)
        if ramp_s > 0.0 and rec_at is not None:
            since_rec = self._age(rec_at)
            if 0.0 <= since_rec < ramp_s:
                ramp = 0.30 + 0.70 * (since_rec / ramp_s)
                eff_speed_cap = min(eff_speed_cap, ramp)
                eff_turn_cap = min(eff_turn_cap, ramp)

        vx, vy = self._own_vel if (own_age < 0.25 and math.isfinite(self._own_vel[0]) and math.isfinite(self._own_vel[1])) else (0.0, 0.0)
        scmd = self.shield.filter_command(
            cmd.throttle, cmd.turn, x, y, vx, vy, a, gyro_eff,
            self.dt, self.arena,
            speed_cap=eff_speed_cap,
            turn_cap=eff_turn_cap,
            sensor_degraded=sensor_res.degraded,
        )
        channels = scmd.as_channels()         # [left, right, -1.0, 0.0] unconditionally
        if not weapon_allowed:
            channels[2] = -1.0
            channels[3] = 0.0
        if not all(math.isfinite(v) for v in channels):
            log.error("Non-finite SafetyShield output; publishing neutral stop [0, 0, -1, 0].",
                      throttle_duration_sec=1)
            self._publish_neutral()
            self._throttle = 0.0
            return

        channels = [max(-1.0, min(1.0, float(v))) for v in channels]
        self._throttle = max(-1.0, min(1.0, float(scmd.throttle_eff))) if math.isfinite(scmd.throttle_eff) else 0.0
        self._last_lr = (channels[0], channels[1])

        msg = Float32MultiArray()
        msg.data = channels
        self.pub.publish(msg)

        flags = []
        if scmd.geofence_active:
            flags.append(f"WALL({scmd.clearance_ft:.1f}ft)")
        if scmd.escape_active:
            flags.append("ESCAPE")
        if cmd.gate_open:
            flags.append("FLANK_WIN")
        if opp_unconfirmed:
            flags.append("OPP_COAST")
        if sensor_res.degraded and sensor_res.warning:
            flags.append(sensor_res.warning)
        flag_str = ("  [" + " ".join(flags) + "]") if flags else ""
        log.info(
            f"t-{cmd.time_left:5.1f}s  hdg {math.degrees(a):+4.0f}deg (inn {math.degrees(self.heading.last_innovation_rad):+3.0f}deg)  "
            f"L {channels[0]:+.2f} R {channels[1]:+.2f}  clr {scmd.clearance_ft:4.1f}ft  opp {dist:4.1f}ft{flag_str}",
            throttle_duration_sec=1,
        )

    def _publish_status(self):
        """What the dashboard shows about the fight. Reads only, and a fault here
        must never stop the control loop."""
        try:
            time_left, swings_left = float(self.pilot.cfg.fight_s), int(self.pilot.cfg.swings)  # before the fight
            if self._fight_on:
                time_left = float(self.pilot.time_left)
                if self._paused_at is not None:             # the fight clock keeps running while paused
                    time_left = max(0.0, time_left - self._age(self._paused_at))
                swings_left = int(self.pilot.gate.swings_left()[0])
            heading = None
            if self._tracking:                              # back into the camera's arena coordinates
                a = self.heading.heading
                heading = _wrap(-a if self.arena.y_down else a)
            band = None
            if self.arena.wall is not None:                 # BattleBox: the band is on the policy's y = 0 wall
                band = [0, 1] if self.arena.y_down else [0, -1]
            status = {"state": self._state, "detail": self._detail, "fightOn": self._fight_on,
                      "timeLeftS": round(time_left, 1), "swingsLeft": swings_left,
                      "swings": int(self.pilot.cfg.swings),
                      "headingRad": None if heading is None or not math.isfinite(heading) else round(heading, 4),
                      "weaponEnabled": self.weapon_enabled, "bandDir": band}
            self.status_pub.publish(String(data=json.dumps(status, allow_nan=False)))
        except Exception as error:
            self.get_logger().warn(f"Status not published: {error!r}", throttle_duration_sec=10)

    def _pause(self):
        """The policy is not driving this step (the driver has the robot, or a sensor is lost)."""
        self._throttle = 0.0
        if self._fight_on and self._paused_at is None:
            self._paused_at = self.get_clock().now()

    def _first_heading(self, x, y, ex, ey):
        if self.initial_heading == "opponent":
            return math.atan2(ey - y, ex - x)
        return self.arena.heading_to_sim(math.radians(float(self.initial_heading)))


def main(args=None):
    rclpy.init(args=args)
    node = SawPolicyNode()
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    finally:
        # On Ctrl-C under `ros2 launch` the context is already shut down.
        if rclpy.ok():
            node.destroy_node()
            rclpy.shutdown()


if __name__ == "__main__":
    main()
