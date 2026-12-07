#!/usr/bin/env python3
"""Comprehensive unit tests for Nemesis vision, TensorRT, telemetry, policy & PPM failsafes.

Covers:
  1. TensorRT .engine auto-loading, sidecar validation (SHA-256 / imgsz), and .pt fallback
  2. Tracker damped coasting (frame-rate invariance + bounded drift), arena wall clamping,
     Homography.arena_bounds conversion, confirm_frames hysteresis, swap_tracks, solo guards
  3. Camera capture_loop automatic reconnect on open failure, read errors, and stream stalls
  4. Telemetry 68B v1 + 44B/48B legacy decoding, imu_ok=False suppression, NaN/norm rejection,
     Dec 4 IMU lever-arm compensation, and SerialReader USB auto-reconnect + signal-loss watchdogs
  5. Policy startup NaN-checkpoint rejection, NaN input/output guards, weapon disarm on
     opponent coasting/loss, and clean recovery after IMU/camera dropout
  6. PPM sim2real.py -real gate, NaN/Inf/timeout safe neutral (1500 us), blade stopped (1000 us),
     tread calibration mixing, and generate_ppm_frame NaN resilience

Run with:
    .venv/bin/python scripts/tools/test_failsafes.py
"""

from __future__ import annotations

import json
import math
import os
import struct
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from pathlib import Path
from queue import Queue
from types import SimpleNamespace

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
DASHBOARD_DIR = REPO_ROOT / "nemesis_dashboard"
TELEMETRY_DIR = REPO_ROOT / "telemetry" / "ros_node"
CONTROL_DIR = REPO_ROOT / "nemesis_control" / "src"
POLICY_PKG_DIR = REPO_ROOT / "nemesis_policy_engine"
AUTON_DIR = REPO_ROOT / "auton_training"

for p in (DASHBOARD_DIR, TELEMETRY_DIR, CONTROL_DIR, POLICY_PKG_DIR, AUTON_DIR):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from backend.pipeline import _extract_arena_bounds, capture_loop
from backend.state import DashboardState, FrameStore
from backend.tracker import (
    COAST_VEL_TAU_S,
    DualTracker,
    RobotTrack,
    TrackDetection,
)
from utils.homography import Homography
import sim2real
from telemetry_packet import (
    LEGACY_PACKET_FORMAT,
    LEGACY_PACKET_RPM_FORMAT,
    PACKET_FORMAT,
    PACKET_SIZE,
    parse_packet,
)
from telemetry_receiver_ros import (
    IMU_OFFSET_X_M,
    IMU_OFFSET_Y_M,
    ImuPublisher,
    SerialReader,
    validate_imu_packet,
)


def _pack_v1(
    ts_ms: int = 1000,
    q=(1.0, 0.0, 0.0, 0.0),
    g=(0.0, 0.0, 0.0),
    a=(0.0, 0.0, 9.81),
    *,
    imu_ok: bool = True,
    can_ok: bool = True,
    motors=((10, 4200), (11, -3800)),
) -> bytes:
    flags = (0x0001 if imu_ok else 0) | (0x0002 if can_ok else 0)
    mids = [0xFF] * 4
    mrpm = [0] * 4
    for idx, (cid, erpm) in enumerate(motors[:4]):
        mids[idx] = int(cid)
        mrpm[idx] = int(erpm)
    return struct.pack(
        PACKET_FORMAT,
        1,
        len(motors[:4]),
        flags,
        int(ts_ms),
        *(float(v) for v in q),
        *(float(v) for v in g),
        *(float(v) for v in a),
        *mids,
        *mrpm,
    )


class TensorRTAutoLoadTests(unittest.TestCase):
    """Tests for TensorRT .engine auto-loading, sidecar validation, and .pt fallback."""

    def test_validate_sibling_engine_checks_sha256_and_imgsz(self):
        import torch
        from vision.yolo import _sha256_file, _validate_sibling_engine

        if not torch.cuda.is_available():
            self.skipTest("CUDA unavailable")

        with tempfile.TemporaryDirectory() as tmp:
            tmp_p = Path(tmp)
            pt = tmp_p / "model.pt"
            eng = tmp_p / "model.engine"
            meta = tmp_p / "model.engine.meta.json"
            pt.write_bytes(b"fake-pt-weights-v1")
            eng.write_bytes(b"fake-engine")
            sha = _sha256_file(pt)

            meta.write_text(json.dumps({
                "source_pt_sha256": sha,
                "imgsz": 1280,
                "task": "segment",
                "names": {"0": "robot", "1": "nemesis"},
            }))

            ok, m, reason = _validate_sibling_engine(eng, pt, 1280, "segment")
            self.assertTrue(ok, reason)
            self.assertEqual(m["imgsz"], 1280)

            # Wrong imgsz -> rejected
            ok_sz, _, reason_sz = _validate_sibling_engine(eng, pt, 640, "segment")
            self.assertFalse(ok_sz)
            self.assertIn("imgsz mismatch", reason_sz)

            # Modified .pt (SHA-256 stale) -> rejected
            pt.write_bytes(b"fake-pt-weights-v2-retrained")
            ok_sha, _, reason_sha = _validate_sibling_engine(eng, pt, 1280, "segment")
            self.assertFalse(ok_sha)
            self.assertIn("stale", reason_sha)

    def test_live_all_fixes_1280_engine_autoloads_and_fallback_works(self):
        import torch
        from vision.yolo import YoloDetector

        pt = DASHBOARD_DIR / "YOLO_models" / "all_fixes_1280.pt"
        eng = DASHBOARD_DIR / "YOLO_models" / "all_fixes_1280.engine"
        if not (torch.cuda.is_available() and pt.is_file() and eng.is_file()):
            self.skipTest("CUDA or exported all_fixes_1280.engine not present")

        # Default (use_tensorrt=True) auto-loads sibling .engine
        det_trt = YoloDetector(str(pt), mode="seg", imgsz=1280, use_tensorrt=True)
        self.assertTrue(det_trt.is_tensorrt)
        self.assertEqual(det_trt.backend, "tensorrt")
        self.assertEqual(Path(det_trt.loaded_model_path).resolve(), eng.resolve())
        self.assertEqual(det_trt.nemesis_class, 1)
        self.assertFalse(det_trt.agnostic_nms)
        # Smoke detect on blank frame
        res_trt = det_trt.detect(np.zeros((720, 1280, 3), dtype=np.uint8))
        self.assertIsInstance(res_trt, list)

        # Explicitly disabling TRT falls back cleanly to PyTorch .pt
        det_pt = YoloDetector(str(pt), mode="seg", imgsz=1280, use_tensorrt=False)
        self.assertFalse(det_pt.is_tensorrt)
        self.assertEqual(det_pt.backend, "pytorch")
        self.assertEqual(Path(det_pt.loaded_model_path).resolve(), pt.resolve())
        self.assertEqual(det_pt.nemesis_class, 1)


class TrackerCoastingAndBoundsTests(unittest.TestCase):
    """Tests for damped coasting, arena wall clamping, bounds conversion, and tracker modes."""

    def test_damped_coasting_is_framerate_invariant_and_bounded(self):
        # Track A: 1 single 0.5 s coast step
        t_a = RobotTrack((10.0, 20.0), 0.0, coast_vel_tau_s=COAST_VEL_TAU_S)
        t_a.vel = np.array([20.0, 0.0], dtype=np.float64)
        t_a.coast(0.5)

        # Track B: 50 small 0.01 s coast steps
        t_b = RobotTrack((10.0, 20.0), 0.0, coast_vel_tau_s=COAST_VEL_TAU_S)
        t_b.vel = np.array([20.0, 0.0], dtype=np.float64)
        for k in range(1, 51):
            t_b.coast(0.01 * k)

        np.testing.assert_allclose(t_a.pos, t_b.pos, atol=1e-9)
        np.testing.assert_allclose(t_a.vel, t_b.vel, atol=1e-9)

        # Even after long coasting, displacement is strictly bounded by |v0| * tau
        max_disp = 20.0 * COAST_VEL_TAU_S
        t_a.coast(1.9)
        self.assertLessEqual(t_a.pos[0] - 10.0, max_disp + 1e-6)
        self.assertGreater(t_a.pos[0] - 10.0, 0.9 * max_disp)

    def test_coasting_clamps_to_arena_walls_and_zeros_outward_velocity(self):
        track = RobotTrack((47.0, 24.0), 0.0, arena_bounds=(0.0, 48.0, 0.0, 48.0))
        track.vel = np.array([20.0, 5.0], dtype=np.float64)
        track.coast(0.5)
        self.assertAlmostEqual(track.pos[0], 48.0, places=6)
        self.assertEqual(track.vel[0], 0.0)
        self.assertGreater(track.pos[1], 24.0)
        self.assertLessEqual(track.pos[1], 48.0)

    def test_extract_arena_bounds_handles_homography_minx_miny_maxx_maxy(self):
        # Homography stores arena_bounds as (min_x, min_y, max_x, max_y)
        h = Homography([(0.0, 0.0), (30.0, 0.0), (30.0, 20.0), (0.0, 20.0)], [], 1.0)
        self.assertEqual(h.arena_bounds, (0.0, 0.0, 30.0, 20.0))
        # _extract_arena_bounds must convert to (min_x, max_x, min_y, max_y)
        self.assertEqual(_extract_arena_bounds(h), (0.0, 30.0, 0.0, 20.0))

        # Also check mock homography with only arena_bounds (no homog_dest)
        h_only_bounds = SimpleNamespace(arena_bounds=(2.0, 4.0, 32.0, 24.0))
        self.assertEqual(_extract_arena_bounds(h_only_bounds), (2.0, 32.0, 4.0, 24.0))

    def test_step_joint_confirm_frames_hysteresis_and_swap_tracks(self):
        tr = DualTracker(confirm_frames=2, arena_bounds=(0.0, 48.0, 0.0, 48.0))
        d0 = [
            TrackDetection((10.0, 20.0), (100, 100, 160, 160), 0.9, 1, 0),
            TrackDetection((30.0, 20.0), (500, 100, 560, 160), 0.9, 0, 1),
        ]
        # Frame 1: pending only
        nem1, opp1 = tr.step_joint(d0, t_now=0.0, nemesis_class=1)
        self.assertIsNone(nem1)
        self.assertIsNone(opp1)

        # Frame 2: confirmed
        nem2, opp2 = tr.step_joint(d0, t_now=0.05, nemesis_class=1)
        self.assertIsNotNone(nem2)
        self.assertIsNotNone(opp2)
        self.assertAlmostEqual(nem2[0][0], 10.0, places=3)
        self.assertAlmostEqual(opp2[0][0], 30.0, places=3)

        # Atomic swap_tracks
        tr.swap_tracks()
        self.assertAlmostEqual(tr.nem.pos[0], 30.0, places=3)
        self.assertAlmostEqual(tr.opp.pos[0], 10.0, places=3)

    def test_step_joint_solo_class_flicker_never_spawns_opponent(self):
        tr = DualTracker(confirm_frames=1)
        tr.step_joint([TrackDetection((20.0, 20.0), (200, 200, 280, 280), 0.9, 1, 0)], t_now=1.0, nemesis_class=1)
        # Solo Nemesis flickers to class 0 on its own position
        nem_info, opp_info = tr.step_joint(
            [TrackDetection((20.2, 20.1), (202, 201, 282, 281), 0.85, 0, 0)],
            t_now=1.05,
            nemesis_class=1,
        )
        self.assertIsNotNone(nem_info)
        self.assertIsNone(opp_info)


class CameraReconnectTests(unittest.TestCase):
    """Tests for capture_loop automatic reconnect on open failures, read exceptions, and stalls."""

    def test_capture_loop_recovers_after_open_fail_stall_and_exception(self):
        attempts = {"count": 0, "released": 0}
        good_frame = np.zeros((120, 160, 3), dtype=np.uint8)

        class _FakeCap:
            def __init__(self, mode):
                self._mode = mode
                self._reads = 0

            def isOpened(self):
                return self._mode != "fail_open"

            def read(self):
                self._reads += 1
                if self._mode == "stall":
                    if self._reads <= 2:
                        return True, good_frame
                    return False, None
                if self._mode == "raise":
                    raise RuntimeError("GStreamer bus error")
                return True, good_frame

            def release(self):
                attempts["released"] += 1

        modes = ["fail_open", "stall", "raise", "healthy"]

        def factory(_src):
            idx = min(attempts["count"], len(modes) - 1)
            attempts["count"] += 1
            return _FakeCap(modes[idx])

        app = SimpleNamespace(
            config=SimpleNamespace(video_source="fake://cam", capture_fps=60),
            stop=threading.Event(),
            fight_run=0,
            frames=FrameStore(),
            state=DashboardState(override=True),
            recorder=None,
            ros=SimpleNamespace(publish_image=lambda _f: None),
        )

        th = threading.Thread(
            target=capture_loop,
            args=(app,),
            kwargs={
                "open_capture": factory,
                "stall_s": 0.05,
                "max_consec_fails": 3,
                "backoff_init_s": 0.02,
                "backoff_max_s": 0.05,
                "fail_sleep_s": 0.005,
            },
            daemon=True,
        )
        th.start()
        try:
            deadline = time.perf_counter() + 3.0
            while attempts["count"] < 4 and time.perf_counter() < deadline:
                time.sleep(0.01)
            # Let healthy stream deliver several frames after recovery
            seq_before = app.frames.get()[2]
            deadline = time.perf_counter() + 1.0
            while app.frames.get()[2] < seq_before + 5 and time.perf_counter() < deadline:
                time.sleep(0.01)
        finally:
            app.stop.set()
            th.join(timeout=2.0)

        self.assertGreaterEqual(attempts["count"], 4, "Should reconnect through all fault modes")
        self.assertGreaterEqual(attempts["released"], 3, "Should cleanly release failed captures")
        self.assertGreaterEqual(app.frames.get()[2], 5, "Should deliver frames after recovery")


class TelemetryTests(unittest.TestCase):
    """Tests for 68B v1 + 44B/48B legacy packets, lever-arm compensation, and serial auto-reconnect."""

    def test_parse_packet_68b_v1_44b_and_48b_legacy(self):
        # 68-byte v1
        raw_v1 = _pack_v1(ts_ms=12345, q=(1, 0, 0, 0), g=(0.1, 0.2, 0.3), a=(1.0, -2.0, 9.8),
                          imu_ok=True, can_ok=True, motors=((10, 5000), (11, -4500)))
        self.assertEqual(len(raw_v1), PACKET_SIZE)
        p1 = parse_packet(raw_v1)
        self.assertIsNotNone(p1)
        self.assertEqual(p1["protocol_version"], 1)
        self.assertEqual(p1["timestamp_ms"], 12345)
        self.assertTrue(p1["status"]["imu_ok"])
        self.assertTrue(p1["status"]["can_ok"])
        self.assertEqual(p1["motors"], [{"id": 10, "erpm": 5000}, {"id": 11, "erpm": -4500}])
        self.assertIsNone(p1["erpm"])

        # 44-byte legacy
        raw_44 = struct.pack(LEGACY_PACKET_FORMAT, 500, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.5, 0.1, 0.2, 9.81)
        p44 = parse_packet(raw_44)
        self.assertIsNotNone(p44)
        self.assertEqual(p44["protocol_version"], 0)
        self.assertEqual(p44["timestamp_ms"], 500)
        self.assertEqual(p44["motors"], [])
        self.assertIsNone(p44["erpm"])

        # 48-byte legacy + weapon ERPM
        raw_48 = struct.pack(LEGACY_PACKET_RPM_FORMAT, 600, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 2.0, 0.0, 0.0, 9.81, 18500.0)
        p48 = parse_packet(raw_48)
        self.assertIsNotNone(p48)
        self.assertEqual(p48["protocol_version"], 0)
        self.assertAlmostEqual(p48["erpm"], 18500.0, places=2)

        # Invalid length rejected
        self.assertIsNone(parse_packet(b"\x00" * 17))

    def test_validate_imu_packet_rejects_imu_fault_nan_and_bad_norm(self):
        good = parse_packet(_pack_v1(imu_ok=True))
        ok, _ = validate_imu_packet(good)
        self.assertTrue(ok)

        dead_imu = parse_packet(_pack_v1(imu_ok=False))
        ok, reason = validate_imu_packet(dead_imu)
        self.assertFalse(ok)
        self.assertIn("imu_ok=False", reason)

        nan_pkt = parse_packet(_pack_v1(g=(0.0, 0.0, float("nan"))))
        ok, reason = validate_imu_packet(nan_pkt)
        self.assertFalse(ok)
        self.assertIn("non-finite", reason)

        zero_quat = parse_packet(_pack_v1(q=(0.0, 0.0, 0.0, 0.0)))
        ok, reason = validate_imu_packet(zero_quat)
        self.assertFalse(ok)
        self.assertIn("norm", reason)

    def test_imu_publisher_lever_arm_compensation_and_imu_ok_suppression(self):
        import rclpy
        from rclpy.clock import Clock

        rclpy.init()
        try:
            node = ImuPublisher(start_reader=False, imu_offset_x_m=IMU_OFFSET_X_M, imu_offset_y_m=IMU_OFFSET_Y_M)
            published_imu = []
            published_motors = []
            published_erpm = []
            node.publisher_ = SimpleNamespace(publish=lambda m: published_imu.append(m))
            node.motor_publisher = SimpleNamespace(publish=lambda m: published_motors.append(m))
            node.erpm_publisher_ = SimpleNamespace(publish=lambda m: published_erpm.append(m))

            # 1. Valid 68B packet with yaw rate gz = 2.0 rad/s (centripetal lever-arm check)
            pkt1 = parse_packet(_pack_v1(ts_ms=1000, q=(2.0, 0.0, 0.0, 0.0), g=(0.0, 0.0, 2.0), a=(0.0, 0.0, 9.81),
                                         imu_ok=True, motors=((10, 3000),)))
            self.assertTrue(node.publish_imu_message(pkt1))
            self.assertEqual(len(published_imu), 1)
            self.assertEqual(len(published_motors), 1)
            self.assertEqual(list(published_motors[0].data), [10, 3000])
            # Quaternion normalized to unit norm
            self.assertAlmostEqual(published_imu[0].orientation.w, 1.0, places=6)
            # Centripetal lever-arm correction: a_com = a_imu + gz^2 * r
            self.assertAlmostEqual(published_imu[0].linear_acceleration.x, 4.0 * IMU_OFFSET_X_M, places=6)
            self.assertAlmostEqual(published_imu[0].linear_acceleration.y, 4.0 * IMU_OFFSET_Y_M, places=6)

            # 2. Second packet 100 ms later with gz = 4.0 rad/s (checks tangential alpha_z term too!)
            pkt2 = parse_packet(_pack_v1(ts_ms=1100, q=(1.0, 0.0, 0.0, 0.0), g=(0.0, 0.0, 4.0), a=(0.0, 0.0, 9.81),
                                         imu_ok=True, motors=((10, 3100),)))
            self.assertTrue(node.publish_imu_message(pkt2))
            expected_alpha = 0.3 * ((4.0 - 2.0) / 0.1)  # 6.0 rad/s^2
            self.assertAlmostEqual(
                published_imu[1].linear_acceleration.x,
                16.0 * IMU_OFFSET_X_M + expected_alpha * IMU_OFFSET_Y_M,
                places=5,
            )
            self.assertAlmostEqual(
                published_imu[1].linear_acceleration.y,
                16.0 * IMU_OFFSET_Y_M - expected_alpha * IMU_OFFSET_X_M,
                places=5,
            )

            # 3. imu_ok=False -> /nemesis/imu MUST be suppressed, /nemesis/motor_erpm STILL published!
            pkt_fault = parse_packet(_pack_v1(ts_ms=1200, imu_ok=False, motors=((10, 3200),)))
            self.assertFalse(node.publish_imu_message(pkt_fault))
            self.assertEqual(len(published_imu), 2)
            self.assertEqual(len(published_motors), 3)
            self.assertEqual(list(published_motors[2].data), [10, 3200])

            # 4. 48B legacy ERPM packet publishes both /nemesis/imu and /nemesis/weapon/erpm
            raw_48 = struct.pack(LEGACY_PACKET_RPM_FORMAT, 1300, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 9.81, 12345.0)
            self.assertTrue(node.publish_imu_message(parse_packet(raw_48)))
            self.assertEqual(len(published_imu), 3)
            self.assertEqual(len(published_erpm), 1)
            self.assertAlmostEqual(published_erpm[0].data, 12345.0, places=2)

            node.destroy_node()
        finally:
            rclpy.shutdown()

    def test_serial_reader_auto_reconnects_and_logs_signal_loss_recovery(self):
        logs: list[str] = []
        q: Queue = Queue(maxsize=50)
        good_payload = _pack_v1(ts_ms=5000, imu_ok=True, motors=((1, 100),))
        ports_seen: list[str] = []
        open_calls = {"n": 0}

        class _Status:
            value = 0
            name = "NO_DATA"

        class _FakeLink:
            def __init__(self, port: str):
                self.port = port
                self.status = _Status()
                self.rx_buff = []
                self.bytes_read = 0
                self._step = 0
                self._session = open_calls["n"]

            def open(self):
                open_calls["n"] += 1
                self._session = open_calls["n"]
                ports_seen.append(self.port)
                if self._session == 1:
                    raise OSError("Port temporarily absent")

            def available(self):
                self._step += 1
                if self._session == 2:
                    if self._step == 1:
                        self.rx_buff = list(good_payload)
                        self.bytes_read = len(good_payload)
                        return True
                    if self._step == 2:
                        time.sleep(0.15)  # trigger signal_loss_s=0.08
                        return False
                    raise OSError("USB serial unplugged")
                if self._session >= 3:
                    if self._step <= 2:
                        self.rx_buff = list(good_payload)
                        self.bytes_read = len(good_payload)
                        return True
                    return False
                return False

            def close(self):
                pass

        port_seq = ["/dev/ttyACM0", "/dev/ttyACM0", "/dev/ttyACM1"]

        def detect_port():
            idx = min(open_calls["n"], len(port_seq) - 1)
            return port_seq[idx]

        reader = SerialReader(
            "/dev/ttyACM0",
            q,
            reconnect_interval_s=0.02,
            open_settle_s=0.0,
            signal_loss_s=0.08,
            read_stall_s=10.0,
            port_detector=detect_port,
            link_factory=_FakeLink,
            log_fn=logs.append,
        )
        reader.start()
        try:
            deadline = time.perf_counter() + 3.0
            while (reader.reconnect_count < 1 or q.qsize() < 2) and time.perf_counter() < deadline:
                time.sleep(0.01)
        finally:
            reader.stop()
            reader.join(timeout=2.0)

        self.assertGreaterEqual(open_calls["n"], 3)
        self.assertIn("/dev/ttyACM1", ports_seen)
        self.assertGreaterEqual(reader.reconnect_count, 1)
        self.assertGreaterEqual(q.qsize(), 2)
        joined = "\n".join(logs)
        self.assertIn("signal lost", joined)
        self.assertIn("signal recovered", joined)


class PolicyFailsafeTests(unittest.TestCase):
    """Tests for saw_policy.py NaN guards, weapon disarm, and dropout recovery."""

    def test_validate_checkpoint_state_dict_rejects_nan_and_inf(self):
        import torch
        from nemesis_policy_engine.saw_policy import validate_checkpoint_state_dict

        good_sd = {"w": torch.zeros(4, 4), "b": torch.ones(4)}
        validate_checkpoint_state_dict(good_sd, "good.pt")

        nan_sd = {"w": torch.tensor([1.0, float("nan")])}
        with self.assertRaises(RuntimeError) as ctx:
            validate_checkpoint_state_dict(nan_sd, "bad_nan.pt")
        self.assertIn("NaN/Inf", str(ctx.exception))

        inf_sd = {"w": torch.tensor([1.0, float("inf")])}
        with self.assertRaises(RuntimeError):
            validate_checkpoint_state_dict(inf_sd, "bad_inf.pt")

    def test_saw_policy_nan_guards_weapon_disarm_and_dropout_recovery(self):
        import rclpy
        from geometry_msgs.msg import PointStamped
        from rclpy.clock import Clock, ClockType
        from rclpy.duration import Duration
        from sensor_msgs.msg import Imu
        from std_msgs.msg import Bool
        from nemesis_policy_engine.safety_shield import NEUTRAL_CHANNELS, SafetyShield, ShieldConfig
        from nemesis_policy_engine.saw_policy import SawPolicyNode
        from deploy import Arena, HeadingEstimator

        class _FakePilot:
            def __init__(self):
                self.cfg = SimpleNamespace(fight_s=180.0, swings=10)
                self.tread_k = 0.5
                self.time_left = 180.0
                self.reset_count = 0
                self.resume_count = 0
                self.next_cmd = SimpleNamespace(
                    left=0.4, right=0.4, blade=1.0, arm_motor=1.0,
                    throttle=0.4, turn=0.0, gate_open=False, time_left=170.0,
                )

            def reset(self):
                self.reset_count += 1

            def resume(self, _dt):
                self.resume_count += 1

            def step(self, x, y, ex, ey, a, gyro, blade_read=-1.0):
                return self.next_cmd

        class _DummyLogger:
            def info(self, *a, **kw): pass
            def warn(self, *a, **kw): pass
            def error(self, *a, **kw): pass

        rclpy.init()
        try:
            # Build lightweight SawPolicyNode instance without loading a disk checkpoint
            node = SawPolicyNode.__new__(SawPolicyNode)
            clock = Clock(clock_type=ClockType.ROS_TIME)
            published = []
            node.get_clock = lambda: clock
            node.get_logger = lambda: _DummyLogger()
            node.pub = SimpleNamespace(publish=lambda m: published.append(list(m.data)))
            node.arena = Arena(48.0, 48.0, units_ft=1.0, origin="corner", y_down=False)
            node.pilot = _FakePilot()
            node.heading = HeadingEstimator(lag_s=0.05)
            node.shield = SafetyShield(ShieldConfig(own_stale_s=0.5, imu_stale_s=0.3, opp_stale_s=1.5))
            node.weapon_enabled = True  # even if weapon_enabled=True, SafetyShield + opp coasting lock it off
            node.stop_at_bell = False
            node.override_timeout_s = 0.25
            node.opp_weapon_stale_s = 0.25
            node.gyro_sign = 1.0
            node.yaw_source = "orientation"
            node.initial_heading = "opponent"
            node.blade_full_erpm = 0.0
            node.dt = 0.03

            node._own = node._opp = None
            node._own_t = node._opp_t = None
            node._own_coasting = False
            node._opp_coasting = False
            node._own_prev = None
            node._own_prev_t = None
            node._own_vel = (0.0, 0.0)
            node._own_new = False
            node._gyro = 0.0
            node._imu_t = None
            node._imu_stamp = None
            node._imu_last_sig = None
            node._imu_change_t = None
            node._imu_moving_since = None
            node._yaw_last = None
            node._dyaw = 0.0
            node._erpm = None
            node._stale_reason = None
            node._stale_since = None
            node._imu_was_lost = False
            node._own_was_lost = False
            node._override = True
            node._override_t = None
            node._fight_on = False
            node._paused_at = None
            node._tracking = False
            node._throttle = 0.0
            node._last_lr = (0.0, 0.0)
            node._bell_said = False

            def mk_pt(x, y, z=0.0):
                m = PointStamped()
                m.header.stamp = clock.now().to_msg()
                m.point.x, m.point.y, m.point.z = float(x), float(y), float(z)
                return m

            def mk_imu(w=1.0, x=0.0, y=0.0, z=0.0, gz=0.0):
                m = Imu()
                m.header.stamp = clock.now().to_msg()
                m.orientation.w, m.orientation.x, m.orientation.y, m.orientation.z = float(w), float(x), float(y), float(z)
                m.angular_velocity.z = float(gz)
                return m

            # 1. Valid sensors + autonomous override
            node._on_own(mk_pt(20.0, 24.0))
            node._on_opp(mk_pt(32.0, 24.0))
            node._on_imu(mk_imu(w=1.0, gz=0.0))
            node._on_override(Bool(data=False))

            # 2. Inject NaN centroid & NaN IMU -> MUST be ignored without corrupting valid state!
            node._on_own(mk_pt(float("nan"), 24.0))
            node._on_opp(mk_pt(32.0, float("inf")))
            node._on_imu(mk_imu(w=float("nan"), gz=float("nan")))
            self.assertEqual(node._own, (20.0, 24.0))
            self.assertEqual(node._opp, (32.0, 24.0))
            self.assertEqual(node._gyro, 0.0)

            # 3. Normal tick with opponent coasting -> drives forward, weapon MUST be disarmed [-1.0, 0.0]!
            node._on_opp(mk_pt(33.0, 24.0, z=1.0))
            self.assertTrue(node._opp_coasting)
            node._tick()
            self.assertGreater(published[-1][0], 0.0)
            self.assertEqual(published[-1][2], -1.0)
            self.assertEqual(published[-1][3], 0.0)

            # 4. Pilot outputs NaN -> immediate neutral stop [0, 0, -1, 0] + pilot reset!
            resets_before = node.pilot.reset_count
            node.pilot.next_cmd = SimpleNamespace(
                left=float("nan"), right=0.5, blade=0.0, arm_motor=0.0,
                throttle=float("nan"), turn=0.0, gate_open=False, time_left=169.0,
            )
            node._tick()
            self.assertEqual(published[-1], list(NEUTRAL_CHANNELS))
            self.assertGreater(node.pilot.reset_count, resets_before)

            # Restore finite pilot output
            node.pilot.next_cmd = SimpleNamespace(
                left=0.4, right=0.4, blade=-1.0, arm_motor=0.0,
                throttle=0.4, turn=0.0, gate_open=False, time_left=168.0,
            )
            node._on_override(Bool(data=False))
            node._tick()
            self.assertGreater(published[-1][0], 0.0)

            # 5. Simulate IMU dropout (age > 0.3s) -> neutral stop & resets IMU deltas
            node._imu_t = clock.now() - Duration(seconds=0.5)
            node._dyaw = 1.23  # stale delta that must be wiped
            node._on_override(Bool(data=False))
            node._tick()
            self.assertEqual(published[-1], list(NEUTRAL_CHANNELS))
            self.assertTrue(node._imu_was_lost)
            self.assertEqual(node._dyaw, 0.0)
            self.assertIsNone(node._yaw_last)

            # 6. IMU recovers cleanly -> resumes driving with zero yaw spike
            node._on_imu(mk_imu(w=1.0, gz=0.0))
            node._on_own(mk_pt(20.1, 24.0))
            node._on_opp(mk_pt(32.0, 24.0))
            node._on_override(Bool(data=False))
            node._tick()
            self.assertFalse(node._imu_was_lost)
            self.assertIsNone(node._stale_reason)
            self.assertGreater(published[-1][0], 0.0)
            self.assertEqual(published[-1][2], -1.0)
            self.assertEqual(published[-1][3], 0.0)
        finally:
            rclpy.shutdown()


class PpmSim2RealFailsafeTests(unittest.TestCase):
    """Tests for nemesis_control/src/sim2real.py failsafes and calibration mixing."""

    def test_refuses_to_run_without_real_flag(self):
        proc = subprocess.run(
            [sys.executable, str(CONTROL_DIR / "sim2real.py")],
            capture_output=True,
            text=True,
            timeout=5,
        )
        self.assertEqual(proc.returncode, 2)
        self.assertIn("-real", proc.stderr)

    def test_boot_channels_and_nan_inf_timeout_safe_neutral(self):
        # Boot defaults: treads 1500, blade 1000 (stopped!), arm 1500
        self.assertEqual(sim2real.channels_us[0], 1500)
        self.assertEqual(sim2real.channels_us[1], 1500)
        self.assertEqual(sim2real.channels_us[2], 1000)
        self.assertEqual(sim2real.channels_us[3], 1500)

        # float_to_us NaN/Inf/None -> default_us (never 1000 us reverse for treads!)
        for bad in (None, float("nan"), float("inf"), float("-inf"), "bad"):
            self.assertEqual(sim2real.float_to_us(bad), 1500)
            self.assertEqual(sim2real.float_to_us(bad, default_us=1000), 1000)

        # Timeout (None) -> safe neutral
        self.assertEqual(
            sim2real.safe_channels_us(None, None, 1.0, 1.0, weapon_enabled=True)[:4],
            [1500, 1500, 1000, 1500],
        )

        # Single NaN tread -> BOTH treads neutral + blade stopped (no 1-tread spin!)
        self.assertEqual(
            sim2real.safe_channels_us(float("nan"), 0.8, 1.0, 1.0, weapon_enabled=True)[:4],
            [1500, 1500, 1000, 1500],
        )
        self.assertEqual(
            sim2real.safe_channels_us(0.8, float("inf"), 1.0, 1.0, weapon_enabled=True)[:4],
            [1500, 1500, 1000, 1500],
        )

        # Weapon disabled -> CH3 strictly 1000 us, CH4 strictly 1500 us even if blade=+1, arm=+1
        out_drive_only = sim2real.safe_channels_us(
            0.5, 0.5, 1.0, 1.0, weapon_enabled=False, fwd_vec=(1.0, 1.0), turn_vec=(-1.0, 1.0)
        )
        self.assertEqual(out_drive_only[:4], [1750, 1750, 1000, 1500])

        # Weapon enabled with NaN blade -> blade safely stopped (1000 us)
        out_nan_blade = sim2real.safe_channels_us(
            0.5, 0.5, float("nan"), float("inf"), weapon_enabled=True, fwd_vec=(1.0, 1.0), turn_vec=(-1.0, 1.0)
        )
        self.assertEqual(out_nan_blade[:4], [1750, 1750, 1000, 1500])

    def test_tread_calibration_mixer_and_ppm_frame_nan_resilience(self):
        # Inverted right tread calibration: fwd=(+1, -1), turn=(-1, -1)
        # Forward (wL=+0.5, wR=+0.5): thr=0.5, turn=0 -> ch1=+0.5 (1750), ch2=-0.5 (1250)
        out = sim2real.safe_channels_us(
            0.5, 0.5, -1.0, 0.0, weapon_enabled=False, fwd_vec=(1.0, -1.0), turn_vec=(-1.0, -1.0)
        )
        self.assertEqual(out[:4], [1750, 1250, 1000, 1500])

        # generate_ppm_frame survives NaN/Inf/out-of-range inputs cleanly
        frame = sim2real.generate_ppm_frame([float("nan"), float("inf"), float("-inf"), 5000, 1500, 1500, 1500, 1500])
        self.assertEqual(frame.dtype, np.float32)
        self.assertTrue(np.all(np.isfinite(frame)))
        self.assertGreater(len(frame), 900)


class TieredDropoutAndConfigSyncTests(unittest.TestCase):
    """Tests for 10 Hz IMU / camera dropout safeguards, anti-spin turn caps, and keep_out sync."""

    def test_tiered_imu_and_camera_degradation_caps_turn_and_pauses_escape(self):
        from nemesis_policy_engine.safety_shield import SafetyShield, ShieldConfig

        cfg = ShieldConfig(
            own_warn_s=0.25,
            own_stale_s=0.75,
            imu_warn_s=0.25,
            imu_stale_s=0.85,
            opp_warn_s=0.50,
            opp_stale_s=1.50,
            max_throttle=0.8,
            max_turn=0.8,
            max_dcmd_per_s=100.0,
        )
        sh = SafetyShield(cfg)

        # 1. Healthy 10 Hz IMU (imu_age=0.12s <= 0.25s) -> full authority
        r_ok = sh.check_sensors((24.0, 24.0), (24.0, 34.0), 0.03, 0.03, 0.12, False, 48.0, 48.0)
        self.assertTrue(r_ok.ok)
        self.assertFalse(r_ok.degraded)
        self.assertEqual(r_ok.speed_cap, 1.0)
        self.assertEqual(r_ok.turn_cap, 1.0)

        # 2. Degraded IMU (imu_age=0.55s, 5 dropped packets @ 10 Hz) -> stays alive WITH tight turn cap!
        r_deg = sh.check_sensors((24.0, 24.0), (24.0, 34.0), 0.03, 0.03, 0.55, False, 48.0, 48.0)
        self.assertTrue(r_deg.ok)
        self.assertTrue(r_deg.degraded)
        self.assertIn("IMU_DEGRADED", r_deg.warning)
        self.assertLessEqual(r_deg.turn_cap, 0.30)
        self.assertLessEqual(r_deg.speed_cap, 0.35)

        # Verify filter_command enforces turn_cap AND does not accumulate stuck timer while degraded
        for _ in range(80):  # 2.4 s > stuck_duration_s (1.5 s)
            cmd = sh.filter_command(
                1.0, 1.0, 24.0, 24.0, 0.0, 0.0, 0.0, 0.0, 0.03,
                speed_cap=r_deg.speed_cap, turn_cap=r_deg.turn_cap, sensor_degraded=True,
            )
            self.assertFalse(cmd.escape_active, "Escape macro must never fire during degraded sensor gap!")
            self.assertLessEqual(abs(cmd.turn_eff), r_deg.turn_cap + 1e-6)

        # 3. Lost IMU (imu_age=0.90s > 0.85s) -> hard stop
        r_lost = sh.check_sensors((24.0, 24.0), (24.0, 34.0), 0.03, 0.03, 0.90, False, 48.0, 48.0)
        self.assertFalse(r_lost.ok)
        self.assertIn("IMU_STALE", r_lost.reason)

        # 4. Spark-cloud own-camera ride-through (own_age=0.50s <= 0.75s) -> alive, tapered; > 0.75s -> stop
        r_spark = sh.check_sensors((24.0, 24.0), (24.0, 34.0), 0.50, 0.03, 0.05, False, 48.0, 48.0)
        self.assertTrue(r_spark.ok)
        self.assertTrue(r_spark.degraded)
        self.assertIn("OWN_DEGRADED", r_spark.warning)
        r_own_lost = sh.check_sensors((24.0, 24.0), (24.0, 34.0), 0.80, 0.03, 0.05, False, 48.0, 48.0)
        self.assertFalse(r_own_lost.ok)
        self.assertIn("OWN_STALE", r_own_lost.reason)

    def test_keep_out_synced_across_all_three_configs_and_blue_square_clear(self):
        import yaml
        from nemesis_policy_engine.safety_shield import nearest_wall, parse_keep_out

        ah = json.loads((DASHBOARD_DIR / "arena_homography.json").read_text(encoding="utf-8"))
        pol = yaml.safe_load((POLICY_PKG_DIR / "config" / "saw_policy.yaml").read_text(encoding="utf-8"))
        s2r = yaml.safe_load((REPO_ROOT / "SIM2REAL" / "settings.yaml").read_text(encoding="utf-8"))

        ko_ah = parse_keep_out(ah["keep_out"])
        ko_pol = parse_keep_out(pol["/**"]["ros__parameters"]["keep_out"])
        ko_s2r = tuple((float(x0), float(x1), float(y0), float(y1)) for x0, y0, x1, y1 in s2r["keep_out"])

        self.assertEqual(ko_ah, ko_pol)
        self.assertEqual(ko_ah, ko_s2r)

        # Blue starting square center (24.1, 8.0) must NOT overlap any keep_out box!
        clr, _, _ = nearest_wall(24.1, 8.0, keep_out=ko_pol, robot_radius_ft=1.917)
        self.assertGreater(clr, 0.0, f"Blue starting square overlapped keep_out (clr={clr:.2f} ft)")

    def test_optical_flow_yaw_bridges_between_imu_without_double_counting(self):
        import rclpy
        from rclpy.clock import Clock, ClockType
        from sensor_msgs.msg import Imu
        from std_msgs.msg import Float32MultiArray
        from nemesis_policy_engine.saw_policy import SawPolicyNode
        from deploy import Arena

        rclpy.init()
        try:
            node = SawPolicyNode.__new__(SawPolicyNode)
            clock = Clock(clock_type=ClockType.ROS_TIME)
            node.get_clock = lambda: clock
            node.get_logger = lambda: SimpleNamespace(info=lambda *a, **k: None, warn=lambda *a, **k: None, error=lambda *a, **k: None)
            node.arena = Arena(48.0, 48.0, units_ft=1.0, origin="corner", y_down=False)
            node.gyro_sign = 1.0
            node.yaw_source = "orientation"
            node.use_flow_yaw = True
            node._yaw_last = None
            node._dyaw = 0.0
            node._flow_dyaw_since_imu = 0.0
            node._flow_omega = 0.0
            node._flow_t = None
            node._imu_stamp = None
            node._imu_last_sig = None
            node._imu_change_t = None
            node._gyro = 0.0
            node._imu_t = None

            def mk_imu_yaw(yaw_rad):
                m = Imu()
                m.header.stamp = clock.now().to_msg()
                m.orientation.w = math.cos(yaw_rad / 2.0)
                m.orientation.z = math.sin(yaw_rad / 2.0)
                return m

            # Anchor IMU at yaw = 0.0 rad
            node._on_imu(mk_imu_yaw(0.0))
            self.assertAlmostEqual(node._dyaw, 0.0, places=6)

            # 3 camera optical-flow steps between 10 Hz IMU packets (+0.05 rad each = +0.15 rad)
            total_applied = 0.0
            for _ in range(3):
                node._on_flow_dyaw(Float32MultiArray(data=[0.05, 1.5, 0.033, 25.0]))
                total_applied += node._dyaw
                node._dyaw = 0.0
            self.assertAlmostEqual(total_applied, 0.15, places=6)

            # Real IMU arrives at true yaw = +0.18 rad -> residual must be EXACTLY +0.03 rad (total = +0.18, zero double-count!)
            node._on_imu(mk_imu_yaw(0.18))
            total_applied += node._dyaw
            node._dyaw = 0.0
            self.assertAlmostEqual(total_applied, 0.18, places=6)
            self.assertAlmostEqual(node._flow_dyaw_since_imu, 0.0, places=6)
        finally:
            rclpy.shutdown()


if __name__ == "__main__":
    unittest.main(verbosity=2)
