#!/usr/bin/env python3
"""Unit tests for Nemesis / opponent detection & tracking isolation.

Verifies that Nemesis is NEVER marked as both Nemesis and opponent across:
  - Pixel-space mutual exclusion (vision/base.py & vision/yolo.py)
  - Arena-space mutual exclusion in feet and meters (backend/tracker.py)
  - Two-class and one-class tracking with gating & track consistency
  - End-to-end pipeline processing (backend/pipeline.py) and solo-mode ROS safety

Run with:
    .venv/bin/python scripts/tools/test_detection_isolation.py
"""

from __future__ import annotations

import sys
import threading
import time
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np

DASHBOARD_DIR = Path(__file__).resolve().parents[2] / "nemesis_dashboard"
if str(DASHBOARD_DIR) not in sys.path:
    sys.path.insert(0, str(DASHBOARD_DIR))

from backend.pipeline import process_frame_detections, vision_loop
from backend.state import DashboardState, FrameStore
from backend.tracker import (
    ASSOC_MAX_DIST,
    MIN_ROBOT_SEPARATION,
    REACQUIRE_TIMEOUT,
    TRACK_TIMEOUT,
    DualTracker,
)
from vision.base import (
    Detection,
    Detector,
    bbox_containment,
    bbox_iou,
    detections_overlap,
    suppress_nemesis_overlaps,
)


def _rect_poly(x1: float, y1: float, x2: float, y2: float) -> list[list[float]]:
    return [[x1, y1], [x2, y1], [x2, y2], [x1, y2]]


def _make_det(
    bbox: tuple[float, float, float, float],
    conf: float = 0.9,
    cls: int | None = None,
    *,
    with_mask: bool = False,
    mask: list[list[float]] | None = None,
    center: tuple[float, float] | None = None,
) -> Detection:
    x1, y1, x2, y2 = bbox
    cx = (x1 + x2) / 2.0 if center is None else center[0]
    cy = (y1 + y2) / 2.0 if center is None else center[1]
    poly = mask if mask is not None else (_rect_poly(x1, y1, x2, y2) if with_mask else None)
    return Detection(center=(cx, cy), bbox=bbox, confidence=conf, mask=poly, class_id=cls)


def _linear_homography(px_per_unit: float = 20.0):
    """Simple scale homography: arena = pixel / px_per_unit."""
    s = 1.0 / float(px_per_unit)
    H = np.array([[s, 0.0, 0.0], [0.0, s, 0.0], [0.0, 0.0, 1.0]], dtype=np.float32)
    inv_H = np.linalg.inv(H).astype(np.float32)
    return SimpleNamespace(matrix=H, inv_matrix=inv_H)


class _FakeTensor:
    def __init__(self, data):
        self._arr = np.asarray(data, dtype=np.float32)

    def tolist(self):
        return self._arr.tolist()

    def __float__(self):
        return float(self._arr.flat[0])

    def __int__(self):
        return int(self._arr.flat[0])


class _FakeBox:
    def __init__(self, xyxy, conf, cls_id):
        self.xyxy = [_FakeTensor(xyxy)]
        self.conf = [_FakeTensor([conf])]
        self.cls = [_FakeTensor([cls_id])]


class _FakeResults:
    def __init__(self, boxes, contours=None):
        self.boxes = boxes
        self.masks = SimpleNamespace(xy=[np.asarray(c, dtype=np.float32) for c in contours]) if contours is not None else None


class _MockUltralyticsModel:
    def __init__(self, names, results_factory):
        self.names = names
        self._results_factory = results_factory
        self.last_predict_kwargs = {}

    def predict(self, frame, **kwargs):
        self.last_predict_kwargs = kwargs
        return [self._results_factory(frame)]


class PixelExclusionTests(unittest.TestCase):
    """Tests for pixel-space cross-class and duplicate suppression."""

    def test_solo_nemesis_overlapping_enemy_box_suppressed_even_if_enemy_higher_conf(self):
        """YOLO fires BOTH nemesis (0.75) and robot (0.92) on Nemesis -> only Nemesis kept."""
        nem = _make_det((400, 300, 540, 410), conf=0.75, cls=1)
        dup_enemy = _make_det((406, 304, 544, 412), conf=0.92, cls=0)

        kept = suppress_nemesis_overlaps([dup_enemy, nem], nemesis_class=1)
        self.assertEqual(len(kept), 1)
        self.assertEqual(kept[0].class_id, 1)

        # Also check segmentation mode with overlapping masks
        nem_seg = _make_det((400, 300, 540, 410), conf=0.47, cls=1, with_mask=True)
        dup_seg = _make_det((405, 305, 540, 410), conf=0.85, cls=0, with_mask=True)
        kept_seg = suppress_nemesis_overlaps([dup_seg, nem_seg], nemesis_class=1)
        self.assertEqual(len(kept_seg), 1)
        self.assertEqual(kept_seg[0].class_id, 1)

    def test_solo_nemesis_nested_arm_or_blade_box_rejected(self):
        """Smaller nested enemy box inside Nemesis (arm/blade) is rejected even when IoU < 0.20."""
        nem = _make_det((400, 300, 560, 420), conf=0.88, cls=1)
        # Small 24x24 box inside Nemesis -> IoU is ~0.03, but containment is 1.0
        tiny_blade = _make_det((510, 340, 534, 364), conf=0.82, cls=0)
        self.assertLess(bbox_iou(nem.bbox, tiny_blade.bbox), 0.20)
        self.assertGreaterEqual(bbox_containment(nem.bbox, tiny_blade.bbox), 0.99)
        self.assertTrue(detections_overlap(nem, tiny_blade))

        kept = suppress_nemesis_overlaps([nem, tiny_blade], nemesis_class=1)
        self.assertEqual(len(kept), 1)
        self.assertEqual(kept[0].class_id, 1)

        # Nested box in seg mode sitting inside a concave notch (disjoint masks, 100% bbox containment)
        c_shape_mask = [
            [400, 300], [560, 300], [560, 330], [450, 330],
            [450, 390], [560, 390], [560, 420], [400, 420],
        ]
        nem_concave = _make_det((400, 300, 560, 420), conf=0.88, cls=1, mask=c_shape_mask, center=(430, 360))
        notch_arm = _make_det((480, 340, 540, 380), conf=0.79, cls=0, with_mask=True)
        kept_concave = suppress_nemesis_overlaps([nem_concave, notch_arm], nemesis_class=1)
        self.assertEqual(len(kept_concave), 1)
        self.assertEqual(kept_concave[0].class_id, 1)

    def test_side_by_side_close_combat_both_preserved(self):
        """Nemesis + real opponent ~3 ft apart (non-overlapping boxes) -> BOTH kept."""
        # At 40 px/ft, 120 px = 3.0 ft center-to-center; robot boxes ~100x80 px
        nem = _make_det((400, 300, 500, 380), conf=0.89, cls=1)
        opp = _make_det((520, 300, 620, 380), conf=0.91, cls=0)

        self.assertFalse(detections_overlap(nem, opp))
        kept = suppress_nemesis_overlaps([nem, opp], nemesis_class=1)
        self.assertEqual(len(kept), 2)
        self.assertEqual({d.class_id for d in kept}, {0, 1})

    def test_oblique_close_combat_disjoint_masks_preserved(self):
        """Two robots stacked in oblique camera view: touching bboxes (IoU~0.25) but disjoint masks."""
        nem_poly = [[1058, 700], [1110, 675], [1173, 700], [1165, 725], [1065, 725]]
        opp_poly = [[1094, 653], [1181, 653], [1181, 676], [1130, 672], [1094, 678]]
        nem = _make_det((1058, 675, 1173, 725), conf=0.85, cls=1, mask=nem_poly, center=(1115, 708))
        opp = _make_det((1094, 653, 1181, 678), conf=0.88, cls=0, mask=opp_poly, center=(1137, 665))

        self.assertFalse(detections_overlap(nem, opp))
        kept = suppress_nemesis_overlaps([nem, opp], nemesis_class=1)
        self.assertEqual(len(kept), 2)
        self.assertEqual({d.class_id for d in kept}, {0, 1})

    def test_yolo_detector_applies_nemesis_priority_suppression(self):
        """YoloDetector keeps agnostic_nms=False, area filtering, and suppresses overlapping robot box on Nemesis."""
        from vision.yolo import YoloDetector

        det_instance = YoloDetector.__new__(YoloDetector)
        det_instance.mode = "box"
        det_instance.imgsz = 640
        det_instance.seg_points = 60
        det_instance.max_detections = 2
        det_instance.nemesis_class = 1
        det_instance.model = _MockUltralyticsModel(
            {0: "robot", 1: "nemesis"},
            lambda _f: _FakeResults([
                _FakeBox([400, 300, 540, 410], 0.94, 0),  # duplicate robot on Nemesis (higher conf!)
                _FakeBox([404, 302, 538, 408], 0.72, 1),  # Nemesis itself
                _FakeBox([10, 10, 14, 14], 0.99, 0),      # tiny 16 px^2 spark (filtered by min_area_px)
            ]),
        )

        dets = det_instance.detect(np.zeros((480, 640, 3), dtype=np.uint8))
        self.assertFalse(det_instance.model.last_predict_kwargs.get("agnostic_nms", True))
        self.assertEqual(len(dets), 1)
        self.assertEqual(dets[0].class_id, 1)


class TrackerIsolationTests(unittest.TestCase):
    """Tests for arena-space mutual exclusion, velocity gating, and track consistency."""

    def test_assoc_max_dist_is_realistic_not_100(self):
        self.assertLessEqual(ASSOC_MAX_DIST, 12.0)
        self.assertGreaterEqual(ASSOC_MAX_DIST, 4.0)
        self.assertGreaterEqual(MIN_ROBOT_SEPARATION, 1.8)

    def test_arena_exclusion_rejects_overlapping_opponent_feet_and_meters(self):
        """Opponent candidate within physical overlap distance (< 1.8 ft / < 0.55 m) is rejected."""
        tracker_ft = DualTracker(units="ft")
        nem_info, opp_info = tracker_ft.step_two_class(
            arena_positions=[(20.0, 20.0), (21.2, 20.3)],  # 1.24 ft apart (< 1.8 ft)
            nem_candidates=[0],
            opp_candidates=[1],
            t_now=1.0,
            confidences=[0.85, 0.90],
        )
        self.assertIsNotNone(nem_info)
        self.assertEqual(nem_info[1], 0)
        self.assertIsNone(opp_info)

        # Same physical separation in meters (0.38 m < 0.55 m)
        tracker_m = DualTracker(units="m")
        nem_m, opp_m = tracker_m.step_two_class(
            arena_positions=[(6.0, 6.0), (6.35, 6.10)],  # 0.36 m apart (< 0.55 m)
            nem_candidates=[0],
            opp_candidates=[1],
            t_now=1.0,
            confidences=[0.85, 0.90],
        )
        self.assertIsNotNone(nem_m)
        self.assertIsNone(opp_m)

        # Real opponent 3.0 ft (~0.91 m) away IS accepted in both units
        nem_ok, opp_ok = tracker_ft.step_two_class(
            arena_positions=[(20.0, 20.0), (23.0, 20.0)],
            nem_candidates=[0],
            opp_candidates=[1],
            t_now=1.05,
        )
        self.assertEqual(nem_ok[1], 0)
        self.assertEqual(opp_ok[1], 1)

        nem_m_ok, opp_m_ok = tracker_m.step_two_class(
            arena_positions=[(6.0, 6.0), (6.95, 6.0)],  # 0.95 m (~3.1 ft)
            nem_candidates=[0],
            opp_candidates=[1],
            t_now=1.05,
        )
        self.assertEqual(nem_m_ok[1], 0)
        self.assertEqual(opp_m_ok[1], 1)

    def test_step_known_never_assigns_same_index_to_both(self):
        tracker = DualTracker()
        nem_info, opp_info = tracker.step_known([(15.0, 15.0)], nem_idx=0, opp_idx=0, t_now=1.0)
        self.assertIsNotNone(nem_info)
        self.assertEqual(nem_info[1], 0)
        self.assertIsNone(opp_info)

    def test_solo_nemesis_class_flicker_does_not_spawn_opponent(self):
        """Solo Nemesis flickers for a frame to class 0 (robot) -> opp MUST stay None."""
        tracker = DualTracker()
        for k in range(5):
            nem_info, opp_info = tracker.step_two_class(
                [(20.0 + 0.1 * k, 20.0)], [0], [], t_now=1.0 + 0.03 * k
            )
            self.assertIsNotNone(nem_info)
            self.assertIsNone(opp_info)

        # Frame 5: YOLO misses 'nemesis' class and outputs only 'robot' on Nemesis's body
        nem_info, opp_info = tracker.step_two_class(
            [(20.5, 20.0)], nem_candidates=[], opp_candidates=[0], t_now=1.18
        )
        self.assertIsNotNone(nem_info)
        self.assertIsNone(nem_info[1])  # Nemesis coasts briefly
        self.assertIsNone(opp_info)     # Opponent is NOT created on top of Nemesis!

    def test_opponent_disappears_never_steals_nemesis_two_class_and_one_class(self):
        """When opponent disappears, opponent coasts briefly and drops to None; never steals Nemesis."""
        # --- Two-class mode ---
        t2 = DualTracker()
        t2.step_two_class([(10.0, 20.0), (30.0, 20.0)], [0], [1], t_now=0.0)
        t2.step_two_class([(10.2, 20.0), (29.5, 20.0)], [0], [1], t_now=0.1)

        # Opponent disappears; only Nemesis (plus a duplicate robot box on Nemesis) appears
        nem_info, opp_info = t2.step_two_class(
            [(10.4, 20.0), (10.5, 20.1)], [0], [1], t_now=0.2
        )
        self.assertEqual(nem_info[1], 0)
        self.assertIsNotNone(opp_info)
        self.assertIsNone(opp_info[1])  # coasting, NOT matched to det 1

        # After TRACK_TIMEOUT, opponent drops cleanly to None
        nem_info, opp_info = t2.step_two_class([(10.8, 20.0)], [0], [], t_now=0.1 + TRACK_TIMEOUT + 0.2)
        self.assertEqual(nem_info[1], 0)
        self.assertIsNone(opp_info)

        # --- One-class mode (even when opponent was driving TOWARD Nemesis before disappearing!) ---
        t1 = DualTracker()
        t1.step([(10.0, 20.0), (15.0, 20.0)], t_now=0.0)
        t1.step([(10.0, 20.0), (13.5, 20.0)], t_now=0.1)

        for step_idx in range(1, 30):
            t = 0.1 + 0.1 * step_idx
            nem_info, opp_info = t1.step([(10.0, 20.0)], t_now=t)
            self.assertIsNotNone(nem_info)
            self.assertEqual(nem_info[1], 0, f"Nemesis lost its detection at t={t:.2f}s")
            if opp_info is not None:
                self.assertIsNone(opp_info[1], f"Opponent stole Nemesis at t={t:.2f}s")

        self.assertIsNone(opp_info)

    def test_one_class_single_detection_never_duplicates_or_swaps(self):
        """One-class tracker with solo Nemesis never spawns a ghost opponent."""
        tracker = DualTracker()
        nem_info, opp_info = tracker.step([(12.0, 12.0)], t_now=0.0)
        self.assertEqual(nem_info[1], 0)
        self.assertIsNone(opp_info)

        for k in range(1, 10):
            nem_info, opp_info = tracker.step([(12.0 + 0.3 * k, 12.0)], t_now=0.05 * k)
            self.assertEqual(nem_info[1], 0)
            self.assertIsNone(opp_info)

        # Overlapping duplicate detection 0.5 ft away on Nemesis -> still nem only
        nem_info, opp_info = tracker.step([(15.0, 12.0), (15.4, 12.2)], t_now=0.50)
        self.assertEqual(nem_info[1], 0)
        self.assertIsNone(opp_info)

        # Sudden 25-ft single-frame glitch while solo -> nem coasts, opp NOT hallucinated!
        nem_info, opp_info = tracker.step([(40.0, 40.0)], t_now=0.55)
        self.assertIsNone(nem_info[1])
        self.assertIsNone(opp_info)

        # After REACQUIRE_TIMEOUT, solo Nemesis cleanly re-acquires without spawning opp
        nem_info, opp_info = tracker.step([(40.0, 40.0)], t_now=0.50 + REACQUIRE_TIMEOUT + 0.1)
        self.assertEqual(nem_info[1], 0)
        self.assertIsNone(opp_info)

    def test_one_class_init_with_duplicate_detections_does_not_spawn_both(self):
        """Initializing one-class tracker with two overlapping detections (<1.8 ft) creates only Nemesis."""
        tracker = DualTracker()
        nem_info, opp_info = tracker.step([(20.0, 20.0), (20.6, 20.2)], t_now=0.0)
        self.assertEqual(nem_info[1], 0)
        self.assertIsNone(opp_info)

    def test_two_class_opponent_prefers_track_consistent_detection_over_distant_fp(self):
        """Two-class mode prefers the non-Nemesis detection near the previous opponent track."""
        tracker = DualTracker()
        tracker.step_two_class(
            arena_positions=[(10.0, 20.0), (25.0, 20.0)],
            nem_candidates=[0],
            opp_candidates=[1],
            t_now=0.0,
            confidences=[0.90, 0.80],
        )

        # Next frame: real opponent moves slightly (conf 0.72), distant background FP has conf 0.97
        nem_info, opp_info = tracker.step_two_class(
            arena_positions=[(10.1, 20.0), (25.3, 20.1), (45.0, 5.0)],
            nem_candidates=[0],
            opp_candidates=[1, 2],
            t_now=0.05,
            confidences=[0.90, 0.72, 0.97],
        )
        self.assertEqual(nem_info[1], 0)
        self.assertEqual(opp_info[1], 1)

        # Next frame: real opponent momentarily occluded; only distant FP present -> gated out (coasts)
        nem_info, opp_info = tracker.step_two_class(
            arena_positions=[(10.2, 20.0), (45.0, 5.0)],
            nem_candidates=[0],
            opp_candidates=[1],
            t_now=0.10,
            confidences=[0.90, 0.97],
        )
        self.assertEqual(nem_info[1], 0)
        self.assertIsNone(opp_info[1])

        # If opponent genuinely reappears elsewhere after REACQUIRE_TIMEOUT, clean re-acquisition occurs
        nem_info, opp_info = tracker.step_two_class(
            arena_positions=[(10.5, 20.0), (42.0, 10.0)],
            nem_candidates=[0],
            opp_candidates=[1],
            t_now=0.05 + REACQUIRE_TIMEOUT + 0.1,
            confidences=[0.90, 0.85],
        )
        self.assertEqual(opp_info[1], 1)
        self.assertAlmostEqual(opp_info[0][0], 42.0, places=3)


class PipelineIsolationTests(unittest.TestCase):
    """Tests for backend/pipeline.py process_frame_detections and vision_loop."""

    def test_pipeline_solo_nemesis_overlapping_and_nested_no_homography_and_with_homography(self):
        """Solo Nemesis with overlapping + nested enemy boxes -> opponent is None in both modes."""
        nem = _make_det((400, 300, 540, 410), conf=0.80, cls=1)
        overlap_enemy = _make_det((405, 305, 538, 408), conf=0.93, cls=0)
        nested_arm = _make_det((480, 330, 525, 375), conf=0.84, cls=0)

        # Without homography
        res_no_h = process_frame_detections(
            [overlap_enemy, nested_arm, nem],
            frame_height=720,
            nemesis_class=1,
            homography=SimpleNamespace(matrix=None, inv_matrix=None),
            tracker=DualTracker(),
            t_now=1.0,
        )
        self.assertIsNotNone(res_no_h["nem"])
        self.assertIsNone(res_no_h["opp"])
        self.assertIsNone(res_no_h["opp_h"])
        self.assertIsNone(res_no_h["opp_conf"])

        # With homography (20 px/ft)
        res_h = process_frame_detections(
            [overlap_enemy, nested_arm, nem],
            frame_height=720,
            nemesis_class=1,
            homography=_linear_homography(20.0),
            tracker=DualTracker(),
            t_now=1.0,
        )
        self.assertIsNotNone(res_h["nem"])
        self.assertIsNotNone(res_h["nem_h"])
        self.assertTrue(res_h["nem_seen"])
        self.assertIsNone(res_h["opp"])
        self.assertIsNone(res_h["opp_h"])
        self.assertFalse(res_h["opp_seen"])

    def test_pipeline_close_combat_3ft_apart_both_detected(self):
        """Nemesis and real opponent ~3 ft apart (non-overlapping) -> both detected cleanly."""
        homog = _linear_homography(40.0)
        tracker = DualTracker()
        nem = _make_det((400, 400, 500, 480), conf=0.90, cls=1)
        opp = _make_det((520, 400, 620, 480), conf=0.88, cls=0)

        res = process_frame_detections(
            [nem, opp],
            frame_height=720,
            nemesis_class=1,
            homography=homog,
            tracker=tracker,
            t_now=1.0,
        )
        self.assertIsNotNone(res["nem"])
        self.assertIsNotNone(res["opp"])
        self.assertTrue(res["nem_seen"])
        self.assertTrue(res["opp_seen"])
        dist_ft = np.hypot(res["nem_h"][0] - res["opp_h"][0], res["nem_h"][1] - res["opp_h"][1])
        self.assertAlmostEqual(dist_ft, 3.0, delta=0.1)

    def test_pipeline_arena_exclusion_catches_non_overlapping_protruding_part(self):
        """Non-overlapping small box on protruding saw tip (< 1.8 ft in arena) rejected by homography."""
        homog = _linear_homography(40.0)
        tracker = DualTracker()
        nem = _make_det((400, 400, 460, 460), conf=0.90, cls=1)
        saw_tip = _make_det((475, 420, 505, 445), conf=0.75, cls=0)

        res = process_frame_detections(
            [nem, saw_tip],
            frame_height=720,
            nemesis_class=1,
            homography=homog,
            tracker=tracker,
            t_now=1.0,
        )
        self.assertIsNotNone(res["nem_h"])
        self.assertIsNone(res["opp"])
        self.assertIsNone(res["opp_h"])

    def test_vision_loop_solo_never_publishes_opponent_centroid(self):
        """End-to-end vision_loop solo check: /opponent/centroid is never published."""

        class _SoloDupDetector(Detector):
            nemesis_class = 1

            def detect(self, frame):
                return [
                    _make_det((400, 300, 540, 410), conf=0.82, cls=1, with_mask=True),
                    _make_det((405, 303, 536, 407), conf=0.91, cls=0, with_mask=True),
                ]

        published_centroids = []
        published_visions = []

        class _FakeRos:
            def publish_centroid(self, robot, cx, cy, coasting=False):
                published_centroids.append((robot, cx, cy, coasting))

        class _FakeServer:
            def publish_vision(self, payload):
                published_visions.append(payload)

        app = SimpleNamespace(
            config=SimpleNamespace(vision_fps=0),
            stop=threading.Event(),
            frames=FrameStore(),
            state=DashboardState(override=False),
            detector=_SoloDupDetector(),
            homography=_linear_homography(20.0),
            swap=False,
            fight_run=0,
            frame_size=None,
            ros=_FakeRos(),
            server=_FakeServer(),
        )

        thread = threading.Thread(target=vision_loop, args=(app,), daemon=True)
        thread.start()
        try:
            frame = np.zeros((720, 1280, 3), dtype=np.uint8)
            for _ in range(5):
                app.frames.put(frame, time.perf_counter())
                time.sleep(0.02)
            deadline = time.perf_counter() + 2.0
            while len(published_visions) < 3 and time.perf_counter() < deadline:
                time.sleep(0.01)
        finally:
            app.stop.set()
            thread.join(timeout=2.0)

        self.assertGreaterEqual(len(published_visions), 1)
        self.assertTrue(any(r == "nemesis" for r, *_ in published_centroids))
        self.assertFalse(any(r == "opponent" for r, *_ in published_centroids))
        for payload in published_visions:
            self.assertIsNotNone(payload["nemesis"])
            self.assertIsNotNone(payload["nemesisHomog"])
            self.assertIsNone(payload["opponent"])
            self.assertIsNone(payload["opponentHomog"])
            self.assertIsNone(payload["opponentSegment"])


if __name__ == "__main__":
    unittest.main(verbosity=2)
