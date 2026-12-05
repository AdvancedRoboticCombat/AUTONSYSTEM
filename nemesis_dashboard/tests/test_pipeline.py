"""The vision loop with a stand-in detector, through to the page's numbers:
detections -> floor mapping -> tracker -> derived values -> state and vision
messages. Needs numpy, OpenCV and aiohttp (skipped without them); no camera,
model, ROS or GPU.
"""

import json
import sys
import threading
import time
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

try:
    import aiohttp  # noqa: F401  (backend.server)
    import cv2  # noqa: F401
    import numpy as np

    from backend import pipeline
    from backend.app import Dashboard
    from backend.config import Config
    from vision.base import Detection, Detector
except ImportError as error:  # pragma: no cover
    raise unittest.SkipTest(f"needs the dashboard's packages: {error}")

# 10 pixels to the foot, arena (0, 0) at pixel (100, 50)
ARENA = [(0, 0), (48, 0), (48, 48), (0, 48)]
PIXELS = [(100, 50), (580, 50), (580, 530), (100, 530)]


def pixel(x, y):
    return 10 * x + 100, 10 * y + 50


class StandIn(Detector):
    """Returns whatever the test last put in .found: {class: (x_ft, y_ft)}."""
    nemesis_class = 1

    def __init__(self):
        self.found = {}

    def detect(self, frame):
        detections = []
        for cls, (x, y) in self.found.items():
            u, v = pixel(x, y)
            detections.append(Detection(center=(u, v), bbox=(u - 10, v - 10, u + 10, v + 10), confidence=0.9,
                                        mask=[[u - 10, v - 10], [u + 10, v - 10], [u, v + 10]], class_id=cls))
        return detections


class VisionToPage(unittest.TestCase):
    def setUp(self):
        config = Config(vision="none", video_source=None, use_ros=False, vision_fps=0,
                        homog_dest=ARENA, default_clicked_points=PIXELS, start_manual=False)
        self.app = Dashboard(config)
        self.detector = self.app.detector = StandIn()
        self.messages = []
        self.app.server.publish_vision = self.messages.append
        self.thread = threading.Thread(target=pipeline.vision_loop, args=(self.app,), daemon=True)
        self.thread.start()
        self.frame = np.zeros((600, 640, 3), np.uint8)

    def tearDown(self):
        self.app.stop.set()
        self.thread.join(timeout=3)
        self.assertFalse(self.thread.is_alive())

    def show(self, found):
        """One frame with these robots in it; waits until the loop has dealt with it."""
        before = len(self.messages)
        self.detector.found = found
        self.app.frames.put(self.frame, time.perf_counter())
        deadline = time.monotonic() + 2
        while len(self.messages) == before:
            self.assertLess(time.monotonic(), deadline, "the vision loop did not answer")
            time.sleep(0.001)

    def run_towards_each_other(self, seconds=0.6):
        """Nemesis (class 1) at +5 ft/s along x, the opponent (class 0) at -3 ft/s, 12 ft apart in y = 0."""
        start = time.perf_counter()
        while (t := time.perf_counter() - start) < seconds:
            self.show({1: (10 + 5 * t, 24), 0: (30 - 3 * t, 24)})
            time.sleep(1 / 60)

    def state(self):
        self.app.refresh()
        return json.loads(self.app.state.to_json())["data"]

    def test_numbers_on_the_page(self):
        self.run_towards_each_other()
        s = self.state()
        self.assertTrue(s["floorMap"])
        self.assertAlmostEqual(s["engagement"]["closingFtS"], 8.0, delta=0.6)
        self.assertAlmostEqual(s["kinematics"]["nemSpeedFtS"], 5.0, delta=0.4)
        self.assertAlmostEqual(s["kinematics"]["oppSpeedFtS"], 3.0, delta=0.4)
        self.assertAlmostEqual(s["engagement"]["distanceFt"], 20 - 8 * 0.6, delta=0.6)
        self.assertAlmostEqual(s["engagement"]["ttcS"], s["engagement"]["distanceFt"] / 8, delta=0.2)
        self.assertEqual(s["kinematics"]["wallSide"], "W")  # Nemesis is nearest the left wall
        self.assertEqual(s["fixes"]["nemesis"]["state"], "real")
        self.assertEqual(s["vision"]["nemConfidence"], 90.0)
        self.assertEqual(s["arena"]["axes"], {"x": [1, 0], "y": [0, 1]})
        self.assertIsNone(s["engagement"]["bearingDeg"])  # no policy, so no heading
        self.assertEqual(s["authority"], "waiting")

        last = self.messages[-1]
        self.assertAlmostEqual(last["distanceFt"], s["engagement"]["distanceFt"], delta=0.2)
        self.assertEqual((last["nemesisConf"], last["opponentConf"]), (0.9, 0.9))
        self.assertEqual(len(last["nemesisSegment"]), 3)
        json.dumps(last, allow_nan=False)

    def test_bearing_with_the_policy_heading(self):
        self.run_towards_each_other(0.3)
        # Our nose along +y (down the picture here); the opponent along +x is then on our left
        self.app.robot.on_policy_status(time.perf_counter(), {"state": "driving", "headingRad": 1.5707963})
        s = self.state()
        self.assertEqual((s["engagement"]["bearingDeg"], s["engagement"]["bearingSide"]), (90, "L"))
        self.assertEqual(s["arena"]["headingRad"], 1.571)

    def test_lost_robot_coasts_then_confidence_drops(self):
        self.run_towards_each_other(0.3)
        for _ in range(5):
            self.show({0: (28, 24)})
            time.sleep(0.02)
        s = self.state()
        self.assertEqual(s["fixes"]["nemesis"]["state"], "coasting")
        self.assertGreaterEqual(s["fixes"]["nemesis"]["ageMs"], 60)
        self.assertEqual(s["vision"]["nemConfidence"], 0)
        self.assertIsNone(self.messages[-1]["nemesisConf"])
        self.assertIsNotNone(self.messages[-1]["nemesis"])  # the coasted position is still drawn

    def test_swap_forgets_the_tracks(self):
        self.run_towards_each_other(0.3)
        self.app.handle_action("swap_btn_pressed", who="test")
        self.assertIsNone(self.state()["kinematics"]["nemSpeedFtS"])
        self.run_towards_each_other(0.6)
        s = self.state()
        self.assertAlmostEqual(s["kinematics"]["nemSpeedFtS"], 3.0, delta=0.4)
        self.assertAlmostEqual(s["kinematics"]["oppSpeedFtS"], 5.0, delta=0.4)

    def test_stopped_video_is_not_shown_as_live(self):
        self.run_towards_each_other(0.3)
        self.app.state.update("vision", captureFps=70.0, fps=60.0, latencyMs=18.0)
        time.sleep(1.1)
        s = self.state()
        self.assertEqual((s["vision"]["captureFps"], s["vision"]["fps"], s["vision"]["latencyMs"]), (0, 0, None))
        self.assertEqual(s["fixes"]["nemesis"]["state"], "stale")
        self.assertIsNone(s["engagement"]["distanceFt"])

    def test_override_changes_who_is_driving_at_once(self):
        self.app.set_override(True, who="test")
        s = json.loads(self.app.state.to_json())["data"]  # no refresh of ours
        self.assertEqual((s["override"], s["authority"]), (True, "manual"))


if __name__ == "__main__":
    unittest.main()
