"""Tests of backend/derived.py: the numbers the page works out. numpy only; no
camera, ROS or GPU.

    python -m unittest discover -s nemesis_dashboard/tests
"""

import json
import math
import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from backend import derived  # noqa: E402

# Arena (feet) -> picture (pixels, y down)
IMAGE_LIKE = np.array([[10.0, 0, 100], [0, 10.0, 50], [0, 0, 1]])    # arena y runs down the picture
MATH_LIKE = np.array([[10.0, 0, 100], [0, -10.0, 600], [0, 0, 1]])   # arena y runs up the picture
QUARTER = np.array([[0, -10.0, 600], [10.0, 0, 50], [0, 0, 1]])      # camera turned 90 degrees

RIGHT_DOWN = ((1, 0), (0, 1))
RIGHT_UP = ((1, 0), (0, -1))


def new_link(**changes):
    values = dict(watchdog_s=3.0, pole_pairs=7, reduction=1.0, moi_kgm2=0.1)
    values.update(changes)
    return derived.RobotLink(**values)


class Basics(unittest.TestCase):
    def test_number_never_gives_nan_or_infinity(self):
        self.assertIsNone(derived.number(None))
        self.assertIsNone(derived.number(float("nan")))
        self.assertIsNone(derived.number(float("inf")))
        self.assertEqual(derived.number(np.float32(1.23456), 2), 1.23)
        self.assertIs(type(derived.number(np.float32(2))), float)

    def test_to_feet(self):
        self.assertEqual(derived.to_feet((12, 6), 1.0, "corner", 48, 48), (12, 6))
        self.assertEqual(derived.to_feet((0, 0), 1.0, "center", 48, 40), (24, 20))
        x, y = derived.to_feet((3.048, 1.524), 1 / 0.3048, "corner", 48, 48)
        self.assertAlmostEqual(x, 10)
        self.assertAlmostEqual(y, 5)


class View(unittest.TestCase):
    def test_axes_and_handedness(self):
        self.assertEqual(derived.view_axes(IMAGE_LIKE, (24, 24)), RIGHT_DOWN)
        self.assertEqual(derived.view_axes(MATH_LIKE, (24, 24)), RIGHT_UP)
        self.assertEqual(derived.view_axes(QUARTER, (24, 24)), ((0, 1), (-1, 0)))
        self.assertFalse(derived.left_is_positive(RIGHT_DOWN))
        self.assertTrue(derived.left_is_positive(RIGHT_UP))
        # Turning the camera does not mirror the floor
        self.assertFalse(derived.left_is_positive(derived.view_axes(QUARTER, (24, 24))))

    def test_picture_side(self):
        self.assertEqual(derived.picture_side((-1, 0), RIGHT_DOWN), "W")
        self.assertEqual(derived.picture_side((0, -1), RIGHT_DOWN), "N")
        self.assertEqual(derived.picture_side((0, -1), RIGHT_UP), "S")
        self.assertEqual(derived.picture_side((1, 0), derived.view_axes(QUARTER, (24, 24))), "S")


class Geometry(unittest.TestCase):
    def test_velocity_is_the_fitted_line(self):
        samples = [(100.0 + i * 0.02, 5 + 3 * i * 0.02, 7 - 4 * i * 0.02) for i in range(15)]
        vx, vy = derived.velocity(samples)
        self.assertAlmostEqual(vx, 3.0, places=6)
        self.assertAlmostEqual(vy, -4.0, places=6)

    def test_velocity_needs_enough_track(self):
        self.assertIsNone(derived.velocity([(0, 0, 0), (0.2, 1, 1)]))
        self.assertIsNone(derived.velocity([(0, 0, 0), (0.01, 1, 1), (0.02, 2, 2)]))

    def test_closing_speed(self):
        self.assertAlmostEqual(derived.closing_speed((0, 0), (10, 0), (4, 0), (-2, 0)), 6.0)
        self.assertAlmostEqual(derived.closing_speed((0, 0), (10, 0), (-1, 0), (1, 0)), -2.0)
        self.assertAlmostEqual(derived.closing_speed((0, 0), (10, 0), (0, 5), (0, -5)), 0.0)
        self.assertIsNone(derived.closing_speed((1, 1), (1, 1), (0, 0), (0, 0)))

    def test_bearing_side_follows_the_floor(self):
        # Nose along +x, the other robot toward +y
        degrees, side = derived.bearing((0, 0), (10, 10), 0.0, left_positive=True)
        self.assertAlmostEqual(degrees, 45)
        self.assertEqual(side, "L")
        self.assertEqual(derived.bearing((0, 0), (10, 10), 0.0, left_positive=False)[1], "R")
        # Across the wrap
        degrees, side = derived.bearing((0, 0), (-10, -1), math.radians(179), left_positive=True)
        self.assertLess(degrees, 10)
        self.assertEqual(side, "L")

    def test_wall_clearance(self):
        gap, direction = derived.wall_clearance((6, 20), 48, 48)
        self.assertEqual((gap, direction), (6, (-1.0, 0.0)))
        gap, direction = derived.wall_clearance((30, 47), 48, 48)
        self.assertEqual((gap, direction), (1, (0.0, 1.0)))
        self.assertEqual(derived.wall_clearance((-2, 20), 48, 48)[0], 0.0)


class Weapon(unittest.TestCase):
    def test_rotor_energy(self):
        self.assertAlmostEqual(derived.rotor_energy_j(1000, 0.099), 0.5 * 0.099 * (1000 * math.pi / 30) ** 2)

    def feed(self, meter, energies, dt=0.05, start=0.0):
        for i, energy in enumerate(energies):
            meter.add(start + i * dt, energy)
        return start + len(energies) * dt

    def test_spin_up_and_coast_down_are_not_hits(self):
        meter = derived.HitMeter()
        self.feed(meter, [i * 200 for i in range(25)])  # up to 4800 J
        self.assertIsNone(meter.last_hit_j)
        # Friction stops it in 8 s: speed falls evenly, energy with its square
        self.feed(meter, [4800 * (1 - i / 160) ** 2 for i in range(161)], start=2.0)
        self.assertIsNone(meter.last_hit_j)

    def test_a_sudden_drop_is_the_energy_of_the_hit(self):
        meter = derived.HitMeter()
        t = self.feed(meter, [4800] * 10)
        t = self.feed(meter, [3600, 3500], start=t)
        self.assertEqual(meter.last_hit_j, 4800 - 3500)
        t = self.feed(meter, [3600, 4200, 4800, 4800, 4800], start=t)  # spins up again
        self.assertEqual(meter.last_hit_j, 1300)                       # still the last hit
        self.feed(meter, [4800, 2000], start=t)
        self.assertEqual(meter.last_hit_j, 2800)

    def test_small_dips_are_not_hits(self):
        meter = derived.HitMeter()
        self.feed(meter, [300, 300, 10])        # a weak weapon: not enough energy
        self.feed(meter, [4800, 4800, 4200], start=1.0)  # a small share
        self.assertIsNone(meter.last_hit_j)


class Combat(unittest.TestCase):
    def tracker(self, axes=RIGHT_UP):
        tracker = derived.CombatTracker(48, 48)
        tracker.set_view(axes)
        return tracker

    def drive(self, tracker, seconds=0.4, fps=60, start=100.0):
        """Nemesis at +4 ft/s along x toward an opponent coming at -2 ft/s."""
        n = int(seconds * fps)
        for i in range(n + 1):
            t = start + i / fps
            dt = i / fps
            tracker.update(t, {"nemesis": ((10 + 4 * dt, 20), True), "opponent": ((24 - 2 * dt, 20), True)})
        return start + n / fps

    def test_engagement_and_kinematics(self):
        tracker = self.tracker()
        now = self.drive(tracker)
        s = tracker.snapshot(now, heading=math.radians(90))  # nose along +y, opponent along +x
        self.assertAlmostEqual(s["engagement"]["distanceFt"], 11.6, places=1)
        self.assertAlmostEqual(s["engagement"]["closingFtS"], 6.0, places=1)
        self.assertAlmostEqual(s["engagement"]["ttcS"], 1.9, places=1)
        self.assertEqual((s["engagement"]["bearingDeg"], s["engagement"]["bearingSide"]), (90, "R"))
        self.assertAlmostEqual(s["kinematics"]["nemSpeedFtS"], 4.0, places=1)
        self.assertAlmostEqual(s["kinematics"]["oppSpeedFtS"], 2.0, places=1)
        self.assertEqual((s["kinematics"]["wallFt"], s["kinematics"]["wallSide"]), (11.6, "W"))
        self.assertEqual(s["fixes"]["nemesis"], {"ageMs": 0, "state": "real"})
        self.assertEqual(s["arena"]["axes"], {"x": [1, 0], "y": [0, -1]})
        self.assertAlmostEqual(s["arena"]["nemesis"]["x"], 11.6)

    def test_opening_gap_has_no_time_to_contact(self):
        tracker = self.tracker()
        for i in range(20):
            t = i / 60
            tracker.update(t, {"nemesis": ((20 - 5 * t, 20), True), "opponent": ((30, 20), True)})
        s = tracker.snapshot(19 / 60)
        self.assertLess(s["engagement"]["closingFtS"], 0)
        self.assertIsNone(s["engagement"]["ttcS"])
        self.assertIsNone(s["engagement"]["bearingDeg"])  # no heading given

    def test_coasting_then_stale(self):
        tracker = self.tracker()
        now = self.drive(tracker)
        later = now + 0.2
        tracker.update(later, {"nemesis": ((12, 20), False), "opponent": ((23, 20), True)})
        s = tracker.snapshot(later)
        self.assertEqual(s["fixes"]["nemesis"], {"ageMs": 200, "state": "coasting"})
        self.assertAlmostEqual(s["arena"]["nemesis"]["x"], 12)
        self.assertIsNotNone(s["engagement"]["distanceFt"])  # the last real fix is 0.2 s old

        s = tracker.snapshot(later + 2.0)  # no frames at all since
        self.assertEqual(s["fixes"]["opponent"]["state"], "stale")
        self.assertIsNone(s["engagement"]["distanceFt"])
        self.assertIsNone(s["kinematics"]["nemSpeedFtS"])
        self.assertIsNone(s["kinematics"]["wallFt"])
        self.assertIsNone(s["arena"]["nemesis"])

    def test_without_floor_mapping(self):
        tracker = derived.CombatTracker(48, 48)
        tracker.update(1.0, {"nemesis": (None, True), "opponent": (None, False)})
        s = tracker.snapshot(1.0)
        self.assertEqual(s["fixes"]["nemesis"]["state"], "real")
        self.assertEqual(s["fixes"]["opponent"]["state"], "none")
        self.assertIsNone(s["engagement"]["distanceFt"])
        self.assertIsNone(s["arena"]["axes"])

    def test_reset_and_bad_positions(self):
        tracker = self.tracker()
        now = self.drive(tracker)
        tracker.reset()
        s = tracker.snapshot(now)
        self.assertIsNone(s["engagement"]["distanceFt"])
        self.assertEqual(s["fixes"]["nemesis"]["state"], "none")
        self.assertIsNotNone(s["arena"]["axes"])  # the mapping is still there
        tracker.update(now, {"nemesis": ((float("nan"), 2), True), "opponent": ((5, 5), True)})
        json.dumps(tracker.snapshot(now, heading=float("nan")), allow_nan=False)

    def test_before_any_frame(self):
        s = derived.CombatTracker(48, 48).snapshot(5.0)
        self.assertEqual(s["fixes"]["nemesis"], {"ageMs": None, "state": "none"})
        json.dumps(s, allow_nan=False)


class Robot(unittest.TestCase):
    def test_nothing_received(self):
        s = new_link().snapshot(10.0)
        self.assertEqual(set(s["parts"].values()), {"none"})
        self.assertEqual(s["telemetry"]["weapon"],
                         {"volt": None, "curr": None, "temp": None, "rpm": None, "silent": None, "heard": False})
        self.assertEqual(s["imu"], {"yawDeg": None, "yawRateDegS": None, "hz": 0, "ageS": None})
        self.assertEqual(s["commands"], {"left": None, "right": None, "blade": None, "arm": None, "hz": 0})
        self.assertEqual(s["weapon"], {"energyJ": None, "transferJ": None})
        self.assertIsNone(s["fight"]["clockS"])
        json.dumps(s, allow_nan=False)

    def test_weapon_erpm(self):
        link = new_link()
        link.on_weapon_erpm(10.0, -57400.0)  # sign is direction
        s = link.snapshot(10.1)
        self.assertEqual(s["telemetry"]["weapon"]["rpm"], 8200)
        self.assertIsNone(s["telemetry"]["driveL"]["rpm"])
        self.assertEqual(s["parts"]["weapon_esc"], "ok")
        self.assertEqual(s["parts"]["weapon_motor"], "ok")
        self.assertEqual(s["parts"]["arm_esc"], "none")
        self.assertEqual(s["weapon"]["energyJ"], round(0.5 * 0.1 * (8200 * math.pi / 30) ** 2))
        link.on_weapon_erpm(10.2, float("nan"))  # ignored
        self.assertEqual(link.snapshot(10.2)["telemetry"]["weapon"]["rpm"], 8200)

    def test_reduction_lowers_the_weapon_energy(self):
        link = new_link(reduction=2.0)
        link.on_weapon_rpm(1.0, 8000)
        self.assertEqual(link.snapshot(1.0)["weapon"]["energyJ"], round(0.5 * 0.1 * (4000 * math.pi / 30) ** 2))

    def test_silent_after_being_heard(self):
        link = new_link()
        link.on_weapon_erpm(10.0, 7000)
        s = link.snapshot(13.2)
        self.assertEqual(s["parts"]["weapon_esc"], "silent")
        self.assertEqual(s["telemetry"]["weapon"]["silent"], {"what": "ESC", "s": 3.2})
        self.assertIsNone(s["telemetry"]["weapon"]["rpm"])
        self.assertTrue(s["telemetry"]["weapon"]["heard"])
        self.assertIsNone(s["weapon"]["energyJ"])
        self.assertIsNone(s["telemetry"]["arm"]["silent"])  # never heard is not "silent"

        link.heard("arm_motor", 13.0)
        s = link.snapshot(17.0)
        self.assertEqual(s["telemetry"]["arm"]["silent"], {"what": "motor", "s": 4.0})

    def test_imu(self):
        link = new_link()
        for i in range(96):  # two seconds at 48 Hz
            link.on_imu(10 + i / 48, -47.6, math.radians(-42))
        s = link.snapshot(10 + 95 / 48)["imu"]
        self.assertEqual((s["yawDeg"], s["yawRateDegS"], s["hz"]), (312.4, -42, 48))
        s = link.snapshot(14.0)["imu"]
        self.assertEqual((s["yawDeg"], s["yawRateDegS"], s["hz"]), (None, None, 0))
        self.assertAlmostEqual(s["ageS"], 2.0, places=1)
        link.on_imu(15.0, 359.97, float("nan"))
        s = link.snapshot(15.0)["imu"]
        self.assertEqual((s["yawDeg"], s["yawRateDegS"]), (0.0, None))
        link.on_imu(15.1, None, 0.0)  # no orientation in the message
        self.assertIsNone(link.snapshot(15.1)["imu"]["yawDeg"])

    def test_drive_commands(self):
        link = new_link()
        for i in range(34):
            link.on_commands(10 + i * 0.03, [0.62, 0.18, 3.0, float("nan")])
        s = link.snapshot(10 + 33 * 0.03)["commands"]
        self.assertEqual((s["left"], s["right"], s["blade"], s["arm"]), (0.62, 0.18, 1.0, None))
        self.assertIn(s["hz"], (33, 34))
        self.assertIsNone(link.snapshot(12.0)["commands"]["left"])
        link.on_commands(12.0, [0.1])  # too short: ignored
        self.assertIsNone(link.snapshot(12.0)["commands"]["left"])
        link.on_commands(12.0, [0.1, 0.2])
        s = link.snapshot(12.0)["commands"]
        self.assertEqual((s["blade"], s["arm"]), (-1.0, 0.0))

    def test_policy_status(self):
        link = new_link()
        link.on_policy_status(10.0, {"state": "driving", "timeLeftS": 134.4, "swingsLeft": 3, "swings": 5,
                                     "headingRad": 1.5, "weaponEnabled": True, "bandDir": [0, -1]})
        s = link.snapshot(10.1)["fight"]
        self.assertEqual((s["clockS"], s["swingsLeft"], s["swingsTotal"], s["weaponEnabled"], s["bandDir"]),
                         (134, 3, 5, True, [0, -1]))
        self.assertEqual(link.heading(10.1), 1.5)
        self.assertIsNone(link.heading(12.0))
        self.assertIsNone(link.snapshot(12.0)["fight"]["clockS"])
        for junk in (None, 3, [], {"state": 4}, {}):
            link.on_policy_status(12.0, junk)
        self.assertIsNone(link.heading(12.0))

    def test_policy_status_with_wrong_types_is_not_passed_on(self):
        link = new_link()
        link.on_policy_status(1.0, {"state": "driving", "detail": 7, "timeLeftS": "soon", "swingsLeft": None,
                                    "swings": [1], "headingRad": float("nan"), "weaponEnabled": "yes",
                                    "bandDir": [0, "up"]})
        s = link.snapshot(1.1)
        self.assertEqual(s["fight"], {"clockS": None, "swingsLeft": None, "swingsTotal": None,
                                      "weaponEnabled": None, "bandDir": None})
        self.assertIsNone(link.heading(1.1))
        self.assertEqual(link.authority(1.1, False, True)[0], "autonomous")
        json.dumps(s, allow_nan=False)

    def test_authority(self):
        link = new_link()
        self.assertEqual(link.authority(1.0, True, True)[0], "manual")
        self.assertEqual(link.authority(1.0, False, False), ("waiting", "ROS is off"))
        self.assertEqual(link.authority(1.0, False, True), ("waiting", "no policy status"))

        link.on_policy_status(2.0, {"state": "waiting", "detail": "waiting for the IMU"})
        self.assertEqual(link.authority(2.1, False, True), ("waiting", "waiting for the IMU"))
        link.on_policy_status(3.0, {"state": "stale", "detail": "our position is 1.2 s old"})
        self.assertEqual(link.authority(3.1, False, True), ("silent", "our position is 1.2 s old"))
        link.on_policy_status(4.0, {"state": "bell"})
        self.assertEqual(link.authority(4.1, False, True)[0], "silent")
        link.on_policy_status(5.0, {"state": "manual"})
        self.assertEqual(link.authority(5.1, False, True)[0], "waiting")
        link.on_policy_status(6.0, {"state": "driving"})
        self.assertEqual(link.authority(6.1, False, True)[0], "autonomous")
        self.assertEqual(link.authority(6.1, True, True)[0], "manual")  # the button wins
        # The policy goes quiet
        self.assertEqual(link.authority(9.0, False, True), ("silent", "nothing from the policy"))

    def test_commands_alone_mean_autonomous(self):
        """A policy node from before the status topic still shows as driving."""
        link = new_link()
        link.on_commands(1.0, [0, 0, -1, 0])
        self.assertEqual(link.authority(1.2, False, True)[0], "autonomous")
        self.assertEqual(link.authority(2.0, False, True)[0], "silent")


if __name__ == "__main__":
    unittest.main()
