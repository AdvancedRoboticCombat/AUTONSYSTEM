#!/usr/bin/env python3
"""Comprehensive verification suite for SIM2REAL/self_calibrate.py and SIM2REAL/analyze.py.

Verifies:
  1. 20/20 randomized end-to-end synthetic self-calibration runs (10 Tank + 10 Arcade):
       - All motor polarities, channel swaps, and pre-existing tread_calibration.json mixers
       - Realistic 60-70 Hz YOLO centroid + 100 Hz IMU message stamps & sensor noise
       - Data age strictly < 50 ms (via message-stamp freshness + full queue draining)
       - 20/20 (100%) exact basis, forward polarity (--facing), and CCW turn-sign recovery
       - Identity-clean composed mixer verified directly through nemesis_control/src/sim2real.py
       - saw_policy.yaml is NEVER modified (latency_s untouched)
       - Prominent PPM restart warning printed on save
  2. Data-path hardening:
       - _spin_drain empties queued bursts in one pass so lag never accumulates
       - stamp_to_sec handles valid, zero/unset, and out-of-order stamps cleanly
       - _wait_for_standstill waits for real physical standstill (centroid + gyro)
  3. Detection & pre-save safety checks:
       - Orthogonal probe-pair selection separates Tank vs Arcade reliably
       - Refuses to save on thin basis margin or weak straight distance
       - Refuses to save when rotate-then-step or IMU rotation is < 20 deg
       - --facing parser & polarity flipping (degrees, N/E/S/W, +x/-x/+y/-y, top/bottom/left/right)
       - Pre-existing tread_calibration.json composition + --assume-raw override
  4. Patrol safety:
       - Speed-dependent stop distance grows monotonically with speed
       - Floor size (width_ft, height_ft) loaded from arena_homography.json (fallback 48x48)
       - Single-publisher guard on /policy/channels refuses when >1 publisher exists
  5. analyze.py hardening regression checks:
       - Zero dead keys in saw_policy_patch.yaml (every key declared in saw_policy.py)
       - Swapped treads NEVER emits gyro_sign or y_down flips in saw_policy_patch.yaml
       - No crashes on reverse-only, still-only, noiseless, inverted-IMU, inverted-y_down, no-IMU

Run with:
    .venv/bin/python scripts/tools/test_self_calibrate.py
"""

from __future__ import annotations

from collections import deque
import contextlib
import io
import json
import math
from pathlib import Path
import random
import shutil
import sys
import tempfile
import time
from types import SimpleNamespace
import unittest
from unittest import mock

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
SIM2REAL_DIR = REPO_ROOT / "SIM2REAL"
CONTROL_DIR = REPO_ROOT / "nemesis_control" / "src"
POLICY_DIR = REPO_ROOT / "nemesis_policy_engine"
DASHBOARD_DIR = REPO_ROOT / "nemesis_dashboard"

for _p in (SIM2REAL_DIR, CONTROL_DIR, POLICY_DIR, DASHBOARD_DIR):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import self_calibrate as sc  # noqa: E402
import sim2real  # noqa: E402
import analyze  # noqa: E402


def _make_stamp(t_s: float):
    sec = int(math.floor(t_s))
    nsec = int(round((t_s - sec) * 1e9))
    if nsec >= 1_000_000_000:
        sec += 1
        nsec -= 1_000_000_000
    return SimpleNamespace(sec=sec, nanosec=nsec)


def _make_point_msg(x: float, y: float, t_s: float, coasting: float = 0.0):
    return SimpleNamespace(
        header=SimpleNamespace(stamp=_make_stamp(t_s)),
        point=SimpleNamespace(x=float(x), y=float(y), z=float(coasting)),
    )


def _make_imu_msg(yaw: float, gz: float, ax: float, ay: float, az: float, t_s: float):
    half = 0.5 * yaw
    return SimpleNamespace(
        header=SimpleNamespace(stamp=_make_stamp(t_s)),
        orientation=SimpleNamespace(w=math.cos(half), x=0.0, y=0.0, z=math.sin(half)),
        angular_velocity=SimpleNamespace(x=0.0, y=0.0, z=float(gz)),
        linear_acceleration=SimpleNamespace(x=float(ax), y=float(ay), z=float(az)),
    )


def _make_bool_msg(val: bool):
    return SimpleNamespace(data=bool(val))


class _FakeClock:
    def __init__(self, bus: "_VirtualSimBus"):
        self._bus = bus

    def now(self):
        return SimpleNamespace(nanoseconds=int(round(self._bus.ros_t * 1e9)))


class _FakePub:
    def __init__(self, bus: "_VirtualSimBus"):
        self._bus = bus
        self.messages = []

    def publish(self, msg):
        data = list(msg.data)
        self.messages.append((self._bus.ros_t, data))
        self._bus.set_cmd(data[0], data[1])


class _FakeRobotWiring:
    """Physical hardware wiring for Tank or Arcade with arbitrary swaps & polarities."""

    def __init__(self, mode: str, swap: bool, s1: float, s2: float):
        self.mode = mode
        self.swap = swap
        self.s1 = float(s1)
        self.s2 = float(s2)

    def raw_ppm_to_drive(self, ch1: float, ch2: float) -> Tuple[float, float]:
        """Map raw PPM (ch1, ch2) -> physical (throttle_fwd, turn_ccw)."""
        if self.mode == "tank":
            if self.swap:
                wL = self.s1 * ch2
                wR = self.s2 * ch1
            else:
                wL = self.s1 * ch1
                wR = self.s2 * ch2
            return 0.5 * (wL + wR), 0.5 * (wR - wL)
        # arcade
        if self.swap:
            # ch1 = throttle, ch2 = steer
            return self.s1 * ch1, self.s2 * ch2
        # ch1 = steer, ch2 = throttle
        return self.s2 * ch2, self.s1 * ch1


class _VirtualSimBus:
    """Fast deterministic physics + 60-70 Hz YOLO + 100 Hz IMU virtual ROS bus."""

    def __init__(
        self,
        wiring: _FakeRobotWiring,
        *,
        loaded_fwd: Tuple[float, float] = sc.IDENTITY_FWD_VEC,
        loaded_turn: Tuple[float, float] = sc.IDENTITY_TURN_VEC,
        heading0: float = 0.0,
        v_max_ft_s: float = 14.0,
        omega_max_rps: float = 4.2,
        tau_lin_s: float = 0.14,
        tau_ang_s: float = 0.09,
        cam_hz: float = 65.0,
        imu_hz: float = 100.0,
        cam_noise_ft: float = 0.025,
        gyro_noise_rps: float = 0.02,
        gyro_bias_rps: float = 0.015,
        gyro_sign_hw: float = 1.0,
        use_imu: bool = True,
        seed: int = 0,
    ):
        self.rng = random.Random(seed)
        self.wiring = wiring
        self.loaded_fwd = loaded_fwd
        self.loaded_turn = loaded_turn
        self.v_max = v_max_ft_s
        self.omega_max = omega_max_rps
        self.tau_lin = tau_lin_s
        self.tau_ang = tau_ang_s
        self.cam_dt = 1.0 / cam_hz
        self.imu_dt = 1.0 / imu_hz
        self.cam_noise_ft = cam_noise_ft
        self.gyro_noise_rps = gyro_noise_rps
        self.gyro_bias_rps = gyro_bias_rps
        self.gyro_sign_hw = gyro_sign_hw
        self.use_imu = use_imu

        self.mono_t = 100.0
        self.ros_t = 1_700_000_000.0
        self.x = 20.0
        self.y = 26.0
        self.heading = heading0
        self.v = 0.0
        self.omega = 0.0
        self.ax_mps2 = 0.0
        self.cmd_u1 = 0.0
        self.cmd_u2 = 0.0

        self._next_cam_t = self.ros_t
        self._next_imu_t = self.ros_t
        self._next_ovr_t = self.ros_t
        self._queue: deque = deque()
        self.node: sc.SelfCalibrator | None = None

    def set_cmd(self, u1: float, u2: float):
        self.cmd_u1 = max(-1.0, min(1.0, float(u1)))
        self.cmd_u2 = max(-1.0, min(1.0, float(u2)))

    def advance(self, dt_s: float):
        dt_s = max(0.0, float(dt_s))
        sub_dt = 0.002
        rem = dt_s
        while rem > 1e-9:
            step = min(sub_dt, rem)
            rem -= step
            self.mono_t += step
            self.ros_t += step

            # Apply currently loaded sim2real.py mixer -> raw PPM -> physical robot wiring
            ch1, ch2 = sim2real.mix_treads(
                self.cmd_u1, self.cmd_u2, self.loaded_fwd, self.loaded_turn
            )
            thr_phys, trn_phys = self.wiring.raw_ppm_to_drive(ch1, ch2)

            v_target = thr_phys * self.v_max
            w_target = trn_phys * self.omega_max
            v_prev = self.v
            self.v += (v_target - self.v) * (1.0 - math.exp(-step / self.tau_lin))
            self.omega += (w_target - self.omega) * (1.0 - math.exp(-step / self.tau_ang))
            self.ax_mps2 = ((self.v - v_prev) / step) * sc.FT_TO_M
            self.heading = sc._wrap(self.heading + self.omega * step)
            self.x += self.v * math.cos(self.heading) * step
            self.y += self.v * math.sin(self.heading) * step

            while self._next_cam_t <= self.ros_t + 1e-9:
                # Stamp is camera shutter time (e.g. 5-12 ms latency before arrival)
                shutter_t = self._next_cam_t - self.rng.uniform(0.004, 0.012)
                nx = self.x + self.rng.gauss(0.0, self.cam_noise_ft)
                ny = self.y + self.rng.gauss(0.0, self.cam_noise_ft)
                self._queue.append(("centroid", _make_point_msg(nx, ny, shutter_t)))
                self._next_cam_t += self.cam_dt

            if self.use_imu:
                while self._next_imu_t <= self.ros_t + 1e-9:
                    imu_stamp = self._next_imu_t - self.rng.uniform(0.002, 0.008)
                    gz = self.gyro_sign_hw * self.omega + self.gyro_bias_rps + self.rng.gauss(0.0, self.gyro_noise_rps)
                    yaw = sc._wrap(self.gyro_sign_hw * self.heading)
                    az = 9.80665 * self.gyro_sign_hw + self.rng.gauss(0.0, 0.05)
                    self._queue.append(("imu", _make_imu_msg(yaw, gz, self.ax_mps2, 0.0, az, imu_stamp)))
                    self._next_imu_t += self.imu_dt

            while self._next_ovr_t <= self.ros_t + 1e-9:
                self._queue.append(("override", _make_bool_msg(False)))
                self._next_ovr_t += 0.05

    def spin_once(self, _node, timeout_sec: float = 0.0):
        if not self._queue and timeout_sec > 0.0:
            self.advance(min(timeout_sec, 0.005))
        if not self._queue:
            return
        kind, msg = self._queue.popleft()
        if kind == "centroid":
            self.node._on_centroid(msg)
        elif kind == "imu":
            self.node._on_imu(msg)
        elif kind == "override":
            self.node._on_override(msg)


def _build_virtual_calibrator(
    bus: _VirtualSimBus,
    args,
    *,
    tread_path: Path,
    arena_path: Path = sc.ARENA_JSON_PATH,
    pub_count: int = 1,
) -> sc.SelfCalibrator:
    """Create a real SelfCalibrator instance wired to _VirtualSimBus (no DDS needed)."""
    node = object.__new__(sc.SelfCalibrator)
    node.args = args
    node.pub = _FakePub(bus)
    node._rx_count = 0
    node.use_imu = not getattr(args, "no_imu", False)
    node.imu_t = 0.0
    node.imu_recv_t = 0.0
    node.last_imu_age_s = float("inf")
    node.max_imu_age_s = 0.0
    node.imu_times = deque(maxlen=40)
    node.imu_gz = 0.0
    node.imu_yaw = float("nan")
    node.imu_accel = (0.0, 0.0, 0.0)
    node._still_gz = []
    node._still_ax = []
    node._still_ay = []
    node._still_az = []
    node._active_tel = None
    node.gyro_sign = None

    (
        node.arena_width_ft,
        node.arena_height_ft,
        node.keep_out,
        node.arena_spec,
        node.homography,
    ) = sc.load_arena_config(arena_path)

    if getattr(args, "assume_raw", False):
        node.existing_fwd_vec = sc.IDENTITY_FWD_VEC
        node.existing_turn_vec = sc.IDENTITY_TURN_VEC
        node.existing_cal_loaded = False
    else:
        (
            node.existing_fwd_vec,
            node.existing_turn_vec,
            node.existing_cal_loaded,
        ) = sc.load_existing_mixer(tread_path)

    node.facing_rad = sc.parse_facing_rad(getattr(args, "facing", None))

    node.pos = None
    node.pos_t = 0.0
    node.pos_recv_t = 0.0
    node.last_pos_age_s = float("inf")
    node.max_pos_age_s = 0.0
    node._pos_history = deque(maxlen=80)
    node._warned_unset_pos_stamp = False
    node._warned_unset_imu_stamp = False
    node._last_age_warn_t = 0.0
    node.override = True
    node.override_t = 0.0
    node.latest_frame = None
    node.status_text = ""
    node.est_heading = None
    node.target_pt = None
    node._last_draw_t = 0.0
    node._show_window = False
    node.get_clock = lambda: _FakeClock(bus)
    node.count_publishers = lambda _topic: pub_count
    bus.node = node
    return node


class TestSelfCalibrateHardening(unittest.TestCase):
    # ------------------------------------------------------------------
    # 1. 20/20 Randomized End-to-End Synthetic Runs (10 Tank + 10 Arcade)
    # ------------------------------------------------------------------
    def test_20_randomized_tank_and_arcade_runs(self):
        """Run 20 randomized end-to-end calibration sessions (10 Tank + 10 Arcade)
        covering all polarities, channel swaps, pre-existing loaded mixers,
        realistic 60-70 Hz YOLO + 100 Hz IMU timestamps, and --facing."""
        policy_yaml = REPO_ROOT / "nemesis_policy_engine" / "config" / "saw_policy.yaml"
        policy_before = policy_yaml.read_text(encoding="utf-8")

        # All 8 Tank wirings + 2 extra, and all 8 Arcade wirings + 2 extra = 20 runs
        tank_wirings = [
            _FakeRobotWiring("tank", swap, s1, s2)
            for swap in (False, True)
            for s1 in (1.0, -1.0)
            for s2 in (1.0, -1.0)
        ] + [
            _FakeRobotWiring("tank", False, 1.0, -1.0),
            _FakeRobotWiring("tank", True, -1.0, 1.0),
        ]
        arcade_wirings = [
            _FakeRobotWiring("arcade", swap, s1, s2)
            for swap in (False, True)
            for s1 in (1.0, -1.0)
            for s2 in (1.0, -1.0)
        ] + [
            _FakeRobotWiring("arcade", False, -1.0, 1.0),
            _FakeRobotWiring("arcade", True, 1.0, -1.0),
        ]
        all_wirings = tank_wirings + arcade_wirings
        self.assertEqual(len(all_wirings), 20)

        pre_existing_mixers = [
            None,                             # no tread_calibration.json on disk
            ((1.0, 1.0), (-1.0, 1.0)),        # identity tank
            ((0.0, 1.0), (1.0, 0.0)),         # arcade CH2=thr, CH1=steer
            ((-1.0, 1.0), (-1.0, -1.0)),      # flipped-sign tank
            ((1.0, 0.0), (0.0, -1.0)),        # arcade CH1=thr, CH2=-steer
        ]

        passed = 0
        max_seen_pos_age_ms = 0.0
        max_seen_imu_age_ms = 0.0

        for idx, wiring in enumerate(all_wirings):
            rng = random.Random(2026 + idx)
            heading0_deg = rng.uniform(-175.0, 175.0)
            heading0 = math.radians(heading0_deg)
            cam_hz = rng.uniform(60.0, 70.0)
            gyro_sign_hw = 1.0 if (idx % 2 == 0) else -1.0
            use_imu = (idx % 5 != 4)  # test both IMU-live (16 runs) and camera-only (4 runs)
            pre_mixer = pre_existing_mixers[idx % len(pre_existing_mixers)]

            with tempfile.TemporaryDirectory() as td:
                tread_path = Path(td) / "tread_calibration.json"
                if pre_mixer is not None:
                    loaded_fwd, loaded_turn = pre_mixer
                    tread_path.write_text(
                        json.dumps({"mode": "custom", "fwd_vec": list(loaded_fwd), "turn_vec": list(loaded_turn)}),
                        encoding="utf-8",
                    )
                else:
                    loaded_fwd, loaded_turn = sc.IDENTITY_FWD_VEC, sc.IDENTITY_TURN_VEC

                bus = _VirtualSimBus(
                    wiring,
                    loaded_fwd=loaded_fwd,
                    loaded_turn=loaded_turn,
                    heading0=heading0,
                    v_max_ft_s=rng.uniform(12.0, 18.0),
                    omega_max_rps=rng.uniform(3.2, 5.5),
                    cam_hz=cam_hz,
                    imu_hz=100.0,
                    cam_noise_ft=0.02,
                    gyro_noise_rps=0.02,
                    gyro_bias_rps=rng.uniform(-0.03, 0.03),
                    gyro_sign_hw=gyro_sign_hw,
                    use_imu=use_imu,
                    seed=500 + idx,
                )
                # Prime sensor queues slightly
                bus.advance(0.10)

                args = sc.parse_args(
                    [
                        "--throttle", "0.40",
                        "--pulse", "0.50",
                        "--settle", "0.30",
                        "--delay", "0.4",
                        "--facing", f"{heading0_deg:.2f}",
                        "--no-drive-test",
                        "--no-display",
                    ]
                    + ([] if use_imu else ["--no-imu"])
                )
                node = _build_virtual_calibrator(bus, args, tread_path=tread_path)

                buf = io.StringIO()
                with (
                    mock.patch.object(sc, "TREAD_CAL_PATH", tread_path),
                    mock.patch.object(sc.time, "monotonic", side_effect=lambda: bus.mono_t),
                    mock.patch.object(sc.time, "sleep", side_effect=bus.advance),
                    mock.patch.object(sc.rclpy, "spin_once", side_effect=bus.spin_once),
                    contextlib.redirect_stdout(buf),
                ):
                    node.run()

                stdout = buf.getvalue()
                self.assertTrue(
                    tread_path.is_file(),
                    f"Run {idx} ({wiring.mode}, swap={wiring.swap}, s=({wiring.s1},{wiring.s2}), pre={pre_mixer}) "
                    f"failed to save calibration!\n{stdout}",
                )
                self.assertIn("RESTART THE PPM NODE (sim2real.py)", stdout)

                # 1. Verify data age strictly < 50 ms
                max_seen_pos_age_ms = max(max_seen_pos_age_ms, node.max_pos_age_s * 1000.0)
                self.assertLess(
                    node.max_pos_age_s,
                    0.050,
                    f"Run {idx}: pos stamp age {node.max_pos_age_s * 1000:.1f} ms >= 50 ms!",
                )
                if use_imu:
                    max_seen_imu_age_ms = max(max_seen_imu_age_ms, node.max_imu_age_s * 1000.0)
                    self.assertLess(
                        node.max_imu_age_s,
                        0.050,
                        f"Run {idx}: imu stamp age {node.max_imu_age_s * 1000:.1f} ms >= 50 ms!",
                    )

                # 2. Verify saved mixer via sim2real.mix_treads -> physical robot == exact identity!
                saved = json.loads(tread_path.read_text(encoding="utf-8"))
                self.assertEqual(saved["mode"], wiring.mode, f"Run {idx}: wrong mode {saved}")
                fv = tuple(saved["fwd_vec"])
                tv = tuple(saved["turn_vec"])

                # Command straight forward (wL=+1, wR=+1) through restarted sim2real.py
                ppm_fwd = sim2real.mix_treads(1.0, 1.0, fv, tv)
                phys_thr_fwd, phys_trn_fwd = wiring.raw_ppm_to_drive(*ppm_fwd)
                self.assertAlmostEqual(
                    phys_thr_fwd, 1.0, places=3,
                    msg=f"Run {idx}: forward polarity wrong! saved={saved}, pre={pre_mixer}",
                )
                self.assertAlmostEqual(
                    phys_trn_fwd, 0.0, places=3,
                    msg=f"Run {idx}: forward command caused turn! saved={saved}, pre={pre_mixer}",
                )

                # Command pure CCW spin (wL=-1, wR=+1) through restarted sim2real.py
                ppm_ccw = sim2real.mix_treads(-1.0, 1.0, fv, tv)
                phys_thr_ccw, phys_trn_ccw = wiring.raw_ppm_to_drive(*ppm_ccw)
                self.assertAlmostEqual(
                    phys_thr_ccw, 0.0, places=3,
                    msg=f"Run {idx}: CCW command caused translation! saved={saved}, pre={pre_mixer}",
                )
                self.assertAlmostEqual(
                    phys_trn_ccw, 1.0, places=3,
                    msg=f"Run {idx}: CCW turn sign wrong! saved={saved}, pre={pre_mixer}",
                )

                if use_imu:
                    self.assertEqual(saved.get("gyro_sign"), gyro_sign_hw, f"Run {idx}: wrong gyro_sign")

                passed += 1

        self.assertEqual(passed, 20)
        # saw_policy.yaml MUST NEVER be modified
        self.assertEqual(policy_yaml.read_text(encoding="utf-8"), policy_before)
        print(
            f"  [PASS] 20/20 randomized calibration runs (10 tank + 10 arcade) | "
            f"max stamp age: pos={max_seen_pos_age_ms:.1f} ms, imu={max_seen_imu_age_ms:.1f} ms (< 50 ms)",
            flush=True,
        )

    # ------------------------------------------------------------------
    # 2. Data Path: Queue Draining, Stamp Age & Real Standstill
    # ------------------------------------------------------------------
    def test_spin_drain_empties_burst_and_keeps_age_under_50ms(self):
        bus = _VirtualSimBus(_FakeRobotWiring("tank", False, 1.0, 1.0), cam_hz=65.0, imu_hz=100.0)
        bus.advance(0.25)  # builds ~40+ queued centroid/IMU/override messages
        self.assertGreater(len(bus._queue), 30)
        node = _build_virtual_calibrator(bus, sc.parse_args(["--no-display"]), tread_path=Path("/nonexistent"))
        with mock.patch.object(sc.rclpy, "spin_once", side_effect=bus.spin_once):
            drained = node._spin_drain(0.0)
        self.assertGreater(drained, 30)
        self.assertEqual(len(bus._queue), 0)
        self.assertLess(node._pos_age_s(), 0.050)
        self.assertLess(node._imu_age_s(), 0.050)

    def test_stamp_to_sec_and_out_of_order_rejection(self):
        self.assertIsNone(sc.stamp_to_sec(None))
        self.assertIsNone(sc.stamp_to_sec(SimpleNamespace(sec=0, nanosec=0)))
        self.assertAlmostEqual(sc.stamp_to_sec(_make_stamp(1700000001.25)), 1700000001.25, places=6)

        bus = _VirtualSimBus(_FakeRobotWiring("tank", False, 1.0, 1.0))
        node = _build_virtual_calibrator(bus, sc.parse_args(["--no-display"]), tread_path=Path("/nonexistent"))
        # Deliver a fresh message, then an older out-of-order message: older must be ignored
        node._on_centroid(_make_point_msg(10.0, 20.0, bus.ros_t - 0.01))
        self.assertEqual(node.pos, (10.0, 20.0))
        node._on_centroid(_make_point_msg(99.0, 99.0, bus.ros_t - 0.10))
        self.assertEqual(node.pos, (10.0, 20.0))
        # Unset stamp falls back cleanly to receive time
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            node._on_centroid(_make_point_msg(12.0, 22.0, 0.0))
        self.assertEqual(node.pos, (12.0, 22.0))
        self.assertLess(node._pos_age_s(), 0.050)

    def test_wait_for_standstill_waits_for_real_stop(self):
        bus = _VirtualSimBus(
            _FakeRobotWiring("tank", False, 1.0, 1.0),
            tau_lin_s=0.35,  # slow coast-down so robot takes >0.6 s to physically stop
            tau_ang_s=0.30,
            cam_noise_ft=0.01,
            gyro_noise_rps=0.01,
        )
        bus.v = 10.0
        bus.omega = 3.0
        bus.advance(0.10)
        node = _build_virtual_calibrator(bus, sc.parse_args(["--settle", "0.30", "--no-display"]), tread_path=Path("/nonexistent"))
        with (
            mock.patch.object(sc.time, "monotonic", side_effect=lambda: bus.mono_t),
            mock.patch.object(sc.time, "sleep", side_effect=bus.advance),
            mock.patch.object(sc.rclpy, "spin_once", side_effect=bus.spin_once),
        ):
            reached, waited = node._wait_for_standstill(still_hold_s=0.30, max_wait_s=4.0)
        self.assertTrue(reached)
        # Must have waited longer than the 0.30s hold because robot was coasting fast
        self.assertGreater(waited, 0.90)
        self.assertLess(abs(bus.v), 0.30)
        self.assertLess(abs(bus.omega), 0.15)

    # ------------------------------------------------------------------
    # 3. Basis Pair Selection, Pre-Save Refusal, --facing, & Mixer Composition
    # ------------------------------------------------------------------
    def test_pick_basis_thin_margin_and_weak_motion_refusal(self):
        # Clean Tank pair -> valid
        good_tank = [
            ("CH1_ONLY (+,0)",  (1.0,  0.0), ( 0.0, 1.0), "arcade", 0.9, 0.2, 0.92),
            ("CH2_ONLY (0,+)",  (0.0,  1.0), (-1.0, 0.0), "arcade", 0.9, -0.2, 0.92),
            ("BOTH_SAME (+,+)", (1.0,  1.0), (-1.0, 1.0), "tank",   2.1, 0.0, 2.10),
            ("BOTH_OPP (+,-)",  (1.0, -1.0), ( 1.0, 1.0), "tank",   0.05, 0.05, 0.07),
        ]
        res = sc.pick_basis(good_tank)
        self.assertTrue(res["valid"])
        self.assertEqual(res["mode"], "tank")
        self.assertEqual(res["fwd_vec"], (1.0, 1.0))

        # Thin contrast margin (both probes in pair translate similarly) -> REFUSE
        thin_margin = [
            ("CH1_ONLY (+,0)",  (1.0,  0.0), ( 0.0, 1.0), "arcade", 1.1, 0.0, 1.10),
            ("CH2_ONLY (0,+)",  (0.0,  1.0), (-1.0, 0.0), "arcade", 1.0, 0.0, 1.00),
            ("BOTH_SAME (+,+)", (1.0,  1.0), (-1.0, 1.0), "tank",   1.5, 0.0, 1.50),
            ("BOTH_OPP (+,-)",  (1.0, -1.0), ( 1.0, 1.0), "tank",   1.1, 0.0, 1.10),
        ]
        res_thin = sc.pick_basis(thin_margin)
        self.assertFalse(res_thin["valid"])
        self.assertTrue(res_thin["refusal_reasons"])

        # Weak distance (robot barely moved) -> REFUSE
        weak_dist = [
            ("CH1_ONLY (+,0)",  (1.0,  0.0), ( 0.0, 1.0), "arcade", 0.02, 0.0, 0.02),
            ("CH2_ONLY (0,+)",  (0.0,  1.0), (-1.0, 0.0), "arcade", 0.25, 0.0, 0.25),
            ("BOTH_SAME (+,+)", (1.0,  1.0), (-1.0, 1.0), "tank",   0.10, 0.0, 0.10),
            ("BOTH_OPP (+,-)",  (1.0, -1.0), ( 1.0, 1.0), "tank",   0.10, 0.0, 0.10),
        ]
        res_weak = sc.pick_basis(weak_dist)
        self.assertFalse(res_weak["valid"])

    def test_refuses_to_save_when_rotation_under_20_deg(self):
        good_picked = sc.pick_basis([
            ("CH1_ONLY (+,0)",  (1.0,  0.0), ( 0.0, 1.0), "arcade", 0.05, 0.0, 0.05),
            ("CH2_ONLY (0,+)",  (0.0,  1.0), (-1.0, 0.0), "arcade", 2.00, 0.0, 2.00),
            ("BOTH_SAME (+,+)", (1.0,  1.0), (-1.0, 1.0), "tank",   1.10, 0.0, 1.10),
            ("BOTH_OPP (+,-)",  (1.0, -1.0), ( 1.0, 1.0), "tank",   1.05, 0.0, 1.05),
        ])
        self.assertTrue(good_picked["valid"])

        # 15 deg YOLO rotation -> REFUSE
        ok, reasons = sc.validate_calibration_pre_save(
            good_picked, math.radians(15.0), d1_ft=1.2, d2_ft=1.2, imu_dyaw_raw_rad=math.radians(35.0)
        )
        self.assertFalse(ok)
        self.assertTrue(any("20.0 deg" in r for r in reasons))

        # 40 deg YOLO rotation but 12 deg IMU rotation -> REFUSE
        ok2, reasons2 = sc.validate_calibration_pre_save(
            good_picked, math.radians(40.0), d1_ft=1.2, d2_ft=1.2, imu_dyaw_raw_rad=math.radians(12.0)
        )
        self.assertFalse(ok2)
        self.assertTrue(any("IMU rotation" in r for r in reasons2))

        # End-to-end refusal with weak turn rate (< 20 deg in 0.45s @ 0.45 cmd) -> file NOT written!
        with tempfile.TemporaryDirectory() as td:
            tread_path = Path(td) / "tread_calibration.json"
            bus = _VirtualSimBus(
                _FakeRobotWiring("tank", False, 1.0, 1.0),
                omega_max_rps=0.4,  # 0.4 * 0.45 * 0.45 = ~4.6 deg << 20 deg!
                seed=77,
            )
            bus.advance(0.1)
            args = sc.parse_args(["--delay", "0.2", "--settle", "0.25", "--no-drive-test", "--no-display"])
            node = _build_virtual_calibrator(bus, args, tread_path=tread_path)
            buf = io.StringIO()
            with (
                mock.patch.object(sc, "TREAD_CAL_PATH", tread_path),
                mock.patch.object(sc.time, "monotonic", side_effect=lambda: bus.mono_t),
                mock.patch.object(sc.time, "sleep", side_effect=bus.advance),
                mock.patch.object(sc.rclpy, "spin_once", side_effect=bus.spin_once),
                contextlib.redirect_stdout(buf),
            ):
                node.run()
            self.assertFalse(tread_path.exists(), "Should have REFUSED to save when rotation < 20 deg!")
            self.assertIn("REFUSING TO SAVE", buf.getvalue())

    def test_facing_parser_and_polarity_flip(self):
        self.assertAlmostEqual(sc.parse_facing_rad("E"), 0.0)
        self.assertAlmostEqual(sc.parse_facing_rad("+x"), 0.0)
        self.assertAlmostEqual(sc.parse_facing_rad("N"), math.pi / 2)
        self.assertAlmostEqual(sc.parse_facing_rad("+y"), math.pi / 2)
        self.assertAlmostEqual(sc.parse_facing_rad("top"), math.pi / 2)
        self.assertAlmostEqual(sc.parse_facing_rad("S"), -math.pi / 2)
        self.assertAlmostEqual(sc.parse_facing_rad("-y"), -math.pi / 2)
        self.assertAlmostEqual(sc.parse_facing_rad("bottom"), -math.pi / 2)
        self.assertAlmostEqual(abs(sc.parse_facing_rad("W")), math.pi)
        self.assertAlmostEqual(abs(sc.parse_facing_rad("-x")), math.pi)
        self.assertAlmostEqual(sc.parse_facing_rad("45"), math.pi / 4)
        with self.assertRaises(ValueError):
            sc.parse_facing_rad("not_a_dir")

        # Robot faces +y (90 deg), probe moved in -y (0, -2.0) -> MUST flip fwd_vec!
        fv, dx, dy, flipped, dot = sc.apply_facing((0.0, 1.0), 0.0, -2.0, math.pi / 2)
        self.assertTrue(flipped)
        self.assertEqual(fv, (0.0, -1.0))
        self.assertAlmostEqual(dy, 2.0)
        self.assertLess(dot, 0.0)

        # Robot faces +y (90 deg), probe moved in +y (0, +2.0) -> keep fwd_vec!
        fv2, _, _, flipped2, dot2 = sc.apply_facing((0.0, 1.0), 0.0, 2.0, math.pi / 2)
        self.assertFalse(flipped2)
        self.assertEqual(fv2, (0.0, 1.0))
        self.assertGreater(dot2, 0.0)

    def test_save_calibration_never_touches_saw_policy_yaml(self):
        policy_yaml = REPO_ROOT / "nemesis_policy_engine" / "config" / "saw_policy.yaml"
        before = policy_yaml.read_text(encoding="utf-8")
        with tempfile.TemporaryDirectory() as td:
            tread_path = Path(td) / "tread_calibration.json"
            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                sc.save_calibration("arcade", (0.0, 1.0), (1.0, 0.0), 3.2, latency_s=0.123, tread_path=tread_path)
            self.assertTrue(tread_path.is_file())
            out = buf.getvalue()
            self.assertIn("0.123", out)
            self.assertIn("RESTART THE PPM NODE (sim2real.py)", out)
        self.assertEqual(policy_yaml.read_text(encoding="utf-8"), before)

    def test_compose_mixer_handles_all_preexisting_mixers(self):
        # True hardware: Tank with CH1=-R, CH2=+L -> true fwd=(-1,1), turn=(-1,-1)
        # Pre-existing wrong Arcade mixer: fwd_old=(0,1), turn_old=(1,0)
        # Probed in /policy/channels: fwd_probe=(1,0), turn_probe=(0,-1)
        fv, tv, mode, sf, st = sc.compose_mixer((0.0, 1.0), (1.0, 0.0), (1.0, 0.0), (0.0, -1.0))
        self.assertEqual(mode, "tank")
        self.assertEqual(fv, (-1.0, 1.0))
        self.assertEqual(tv, (-1.0, -1.0))
        self.assertAlmostEqual(sf, 0.5)
        self.assertAlmostEqual(st, 0.5)

    # ------------------------------------------------------------------
    # 4. Patrol Safety: Stop Distance, Arena Size & Single-Publisher Guard
    # ------------------------------------------------------------------
    def test_speed_dependent_patrol_stop_distance(self):
        d0 = sc.compute_patrol_stop_dist(0.0, base_margin_ft=3.5)
        d5 = sc.compute_patrol_stop_dist(5.0, base_margin_ft=3.5)
        d10 = sc.compute_patrol_stop_dist(10.0, base_margin_ft=3.5)
        d15 = sc.compute_patrol_stop_dist(15.0, base_margin_ft=3.5)
        self.assertAlmostEqual(d0, 3.5)
        self.assertGreater(d5, d0)
        self.assertGreater(d10, d5)
        self.assertGreater(d15, d10)
        expected_10 = sc.ROBOT_RADIUS_FT + 0.25 * 10.0 + (10.0 ** 2) / (2.0 * 15.0) + 1.0
        self.assertAlmostEqual(d10, expected_10, places=6)

    def test_arena_floor_size_loaded_from_homography_json(self):
        with tempfile.TemporaryDirectory() as td:
            custom_json = Path(td) / "arena_homography.json"
            custom_json.write_text(json.dumps({"width_ft": 24.0, "height_ft": 18.0, "keep_out": []}), encoding="utf-8")
            w, h, ko, spec, _ = sc.load_arena_config(custom_json)
            self.assertEqual((w, h), (24.0, 18.0))
            self.assertIsNotNone(spec)
            self.assertTrue(spec.plain)

            # Fallback to 48x48 when file is absent
            w2, h2, _, spec2, _ = sc.load_arena_config(Path(td) / "missing.json")
            self.assertEqual((w2, h2), (48.0, 48.0))
            self.assertIsNone(spec2)

            # Waypoints stay strictly inside the 24x18 custom floor
            bus = _VirtualSimBus(_FakeRobotWiring("tank", False, 1.0, 1.0))
            node = _build_virtual_calibrator(bus, sc.parse_args(["--no-display"]), tread_path=Path(td) / "none.json", arena_path=custom_json)
            wps = node._safe_waypoints(min_clearance_ft=3.0)
            self.assertTrue(len(wps) >= 1)
            for wx, wy in wps:
                self.assertTrue(0.0 < wx < 24.0, f"Waypoint x={wx} outside 24 ft floor")
                self.assertTrue(0.0 < wy < 18.0, f"Waypoint y={wy} outside 18 ft floor")

    def test_single_publisher_guard_refuses_second_publisher(self):
        bus = _VirtualSimBus(_FakeRobotWiring("tank", False, 1.0, 1.0))
        node = _build_virtual_calibrator(
            bus, sc.parse_args(["--no-display"]), tread_path=Path("/nonexistent"), pub_count=2
        )
        with mock.patch.object(sc.rclpy, "spin_once", side_effect=bus.spin_once), self.assertRaises(RuntimeError) as ctx:
            node.run()
        self.assertIn("2 publishers on /policy/channels", str(ctx.exception))
        # No drive commands sent!
        self.assertEqual(len(node.pub.messages), 0)

    # ------------------------------------------------------------------
    # 5. analyze.py Hardening Checks (Dead Keys, Swapped Treads, Crashes)
    # ------------------------------------------------------------------
    def test_analyze_no_dead_keys_and_no_sign_flips_on_swapped_treads(self):
        """Verify saw_policy_patch.yaml emits ONLY real saw_policy.py parameters,
        omits gyro_sign/y_down on swapped treads, and handles edge cases without crashing."""
        import csv
        import re

        saw_policy_src = (POLICY_DIR / "nemesis_policy_engine" / "saw_policy.py").read_text(encoding="utf-8")
        declared_params = set(re.findall(r'P\(\s*"([^"]+)"', saw_policy_src))
        declared_params |= set(re.findall(r'declare_parameter\(\s*"([^"]+)"', saw_policy_src))
        self.assertNotIn("v_max_ft", declared_params)
        self.assertNotIn("yaw_trim_kp", declared_params)

        def mutate_csv(path, fn):
            with open(path, newline="") as f:
                rows = list(csv.DictReader(f))
                f.seek(0)
                fields = next(csv.reader(f))
            out = [r for r in (fn(dict(r)) for r in rows) if r is not None]
            with open(path, "w", newline="") as f:
                w = csv.DictWriter(f, fieldnames=fields)
                w.writeheader()
                w.writerows(out)

        truth = analyze.draw_truth(1)
        with tempfile.TemporaryDirectory() as td:
            td = Path(td)
            base = td / "base"
            analyze.make_run(base, truth, 1)

            # A. Swapped treads: MUST NOT emit gyro_sign or y_down in saw_policy_patch.yaml
            swapped = td / "swapped"
            shutil.copytree(base, swapped)
            mutate_csv(swapped / "commands.csv", lambda r: {**r, "left": r["right"], "right": r["left"]})
            fit_sw = analyze.analyze(swapped, print_summary=False)
            self.assertTrue(fit_sw["alignment"]["treads_swapped_suspect"])
            patch_sw = fit_sw["saw_policy_patch"]
            self.assertNotIn("gyro_sign", patch_sw)
            self.assertNotIn("y_down", patch_sw)
            self.assertNotIn("v_max_ft", patch_sw)
            self.assertNotIn("yaw_trim_kp", patch_sw)
            patch_yaml_sw = (swapped / "saw_policy_patch.yaml").read_text(encoding="utf-8")
            self.assertIn("SWAPPED TREADS", patch_yaml_sw)
            self.assertNotIn("\n    gyro_sign:", patch_yaml_sw)
            self.assertNotIn("\n    y_down:", patch_yaml_sw)
            for k in patch_sw:
                self.assertIn(k, declared_params, f"Dead ROS param in saw_policy_patch: {k}")

            # B. Inverted IMU: emits gyro_sign: -1.0, y_down: false, zero dead keys
            inv_imu = td / "inv_imu"
            shutil.copytree(base, inv_imu)
            mutate_csv(
                inv_imu / "imu.csv",
                lambda r: {
                    **r,
                    "gyro_z": str(-float(r["gyro_z"])),
                    "yaw_rad": str(-float(r["yaw_rad"])),
                    "accel_z": str(-float(r["accel_z"])),
                },
            )
            fit_imu = analyze.analyze(inv_imu, print_summary=False)
            self.assertEqual(fit_imu["saw_policy_patch"]["gyro_sign"], -1.0)
            self.assertEqual(fit_imu["saw_policy_patch"]["y_down"], False)
            for k in fit_imu["saw_policy_patch"]:
                self.assertIn(k, declared_params)

            # C. Inverted y_down: emits y_down: true, gyro_sign: +1.0, zero dead keys
            inv_yd = td / "inv_ydown"
            shutil.copytree(base, inv_yd)
            mutate_csv(inv_yd / "position.csv", lambda r: {**r, "y_ft": str(-float(r["y_ft"]))})
            fit_yd = analyze.analyze(inv_yd, print_summary=False)
            self.assertEqual(fit_yd["saw_policy_patch"]["gyro_sign"], 1.0)
            self.assertEqual(fit_yd["saw_policy_patch"]["y_down"], True)
            for k in fit_yd["saw_policy_patch"]:
                self.assertIn(k, declared_params)

            # D. Reverse-only throttle (previously crashed with KeyError: 'v_max'!)
            rev_only = td / "rev_only"
            shutil.copytree(base, rev_only)
            mutate_csv(
                rev_only / "events.csv",
                lambda r: r if r["maneuver"].startswith("step_rev") or r["event"].startswith("override") else None,
            )
            fit_rev = analyze.analyze(rev_only, print_summary=True)
            self.assertEqual(fit_rev["numbers"]["v_max"]["quality"], "not measured")
            for k in fit_rev["saw_policy_patch"]:
                self.assertIn(k, declared_params)

            # E. Still-only & noiseless still-only (previously risked log-scale 0.0 error)
            still = td / "still"
            shutil.copytree(base, still)
            mutate_csv(
                still / "events.csv",
                lambda r: r if r["maneuver"] == "still" or r["event"].startswith("override") else None,
            )
            mutate_csv(still / "position.csv", lambda r: {**r, "x_ft": "24.0", "y_ft": "24.0", "coasting": "0"})
            fit_st = analyze.analyze(still, print_summary=True)
            for k in fit_st["saw_policy_patch"]:
                self.assertIn(k, declared_params)

            # F. No-IMU run
            no_imu = td / "no_imu"
            shutil.copytree(base, no_imu)
            (no_imu / "imu.csv").write_text("t,t_stamp,yaw_rad,gyro_z,accel_x,accel_y,accel_z\n", encoding="utf-8")
            fit_noimu = analyze.analyze(no_imu, print_summary=False)
            for k in fit_noimu["saw_policy_patch"]:
                self.assertIn(k, declared_params)


if __name__ == "__main__":
    unittest.main(verbosity=2)
