#!/usr/bin/env python3
"""
Phantom opponent: publishes a virtual /opponent/centroid at 30 Hz so saw_policy_node
(or a simple pursuit baseline) can be flown solo with no second physical robot.

Solo test patterns (auto-sized to --floor WxH, default 48x48 ft):
    python SIM2REAL/phantom_opponent.py --pattern static                         # center of floor
    python SIM2REAL/phantom_opponent.py --pattern static --x 34 --y 27           # custom point
    python SIM2REAL/phantom_opponent.py --pattern orbit --floor 24x24 --speed 4  # smooth safe circle
    python SIM2REAL/phantom_opponent.py --pattern patrol --floor 30x20 --speed 4 # back-and-forth across center
    python SIM2REAL/phantom_opponent.py --pattern waypoints --reach-ft 3.5       # advance when Nemesis arrives

Legacy explicit geometry (kept for SIM2REAL/run.sh compatibility):
    python SIM2REAL/phantom_opponent.py --at 34 27                       # standing at a point
    python SIM2REAL/phantom_opponent.py --line 30 18 30 36 --speed 4     # back and forth between two points
    python SIM2REAL/phantom_opponent.py --circle 26 27 8 --speed 4       # round a circle (centre x y, radius)

Arena feet in the policy's frame, speed in ft/s (negative: the other way round
the circle). The message matches what the dashboard sends for a real detection:
geometry_msgs/PointStamped, point.z = 0, stamped now.
"""
import argparse
import json
import math
import time

import rclpy
from geometry_msgs.msg import PointStamped
from rclpy.node import Node
from std_msgs.msg import String

RATE_HZ = 30.0
DEFAULT_AT = [34.0, 27.0]


def parse_floor(spec: str) -> tuple[float, float]:
    """Parse 'WxH' (e.g. '48x48' or '24x16') into (width_ft, height_ft)."""
    raw = spec.lower().replace("*", "x").strip()
    parts = raw.split("x")
    if len(parts) != 2:
        raise argparse.ArgumentTypeError(f"Expected WxH (e.g. 24x24), got {spec!r}")
    try:
        w, h = float(parts[0]), float(parts[1])
    except ValueError as exc:
        raise argparse.ArgumentTypeError(f"Non-numeric floor size {spec!r}") from exc
    if not (math.isfinite(w) and math.isfinite(h) and w > 0.0 and h > 0.0):
        raise argparse.ArgumentTypeError(f"Floor dimensions must be positive, got {spec!r}")
    return w, h


def parse_waypoints(spec: str) -> list[tuple[float, float]]:
    """Parse 'x1,y1;x2,y2;...' into [(x1, y1), (x2, y2), ...]."""
    pts = []
    for chunk in spec.split(";"):
        chunk = chunk.strip()
        if not chunk:
            continue
        xy = [p.strip() for p in chunk.split(",")]
        if len(xy) != 2:
            raise argparse.ArgumentTypeError(f"Expected x,y in waypoint {chunk!r}")
        x, y = float(xy[0]), float(xy[1])
        if not (math.isfinite(x) and math.isfinite(y)):
            raise argparse.ArgumentTypeError(f"Non-finite waypoint {chunk!r}")
        pts.append((x, y))
    if not pts:
        raise argparse.ArgumentTypeError("Empty --waypoints list")
    return pts


def default_margin(w: float, h: float) -> float:
    return min(6.0, min(w, h) * 0.22)


def default_waypoints(w: float, h: float, margin: float) -> list[tuple[float, float]]:
    """Safe 5-point interior circuit testing straight runs and turns across the floor."""
    cx, cy = w / 2.0, h / 2.0
    m = max(1.0, min(margin, min(w, h) * 0.4))
    return [
        (w - m, cy),
        (w - m, h - m),
        (m, h - m),
        (m, m),
        (cx, cy),
    ]


def build_plan(args) -> dict:
    """Resolve CLI options into a normalized pattern plan."""
    w, h = args.floor
    cx, cy = w / 2.0, h / 2.0
    margin = args.margin if args.margin is not None else default_margin(w, h)

    # Legacy explicit flags take precedence if given without --pattern
    if args.pattern is None:
        if args.line:
            return {"kind": "line", "line": tuple(args.line), "speed": args.speed}
        if args.circle:
            return {"kind": "circle", "circle": tuple(args.circle), "speed": args.speed}
        if args.at is not None:
            return {"kind": "static", "point": tuple(args.at)}
        if args.x is not None or args.y is not None:
            return {"kind": "static", "point": (args.x if args.x is not None else cx,
                                                args.y if args.y is not None else cy)}
        return {"kind": "static", "point": tuple(DEFAULT_AT)}

    pat = args.pattern
    px = args.x if args.x is not None else cx
    py = args.y if args.y is not None else cy

    if pat == "static":
        return {"kind": "static", "point": (px, py)}

    if pat == "orbit":
        max_r = max(1.0, min(px - margin, w - margin - px, py - margin, h - margin - py))
        default_r = min(8.0, max_r)
        r = args.radius if args.radius is not None else default_r
        if r <= 0.0:
            raise ValueError(f"Orbit radius must be > 0, got {r}")
        return {"kind": "orbit", "circle": (px, py, r), "speed": args.speed}

    if pat == "patrol":
        max_half = max(1.0, min(px - margin, w - margin - px))
        half = (args.span / 2.0) if args.span is not None else min(10.0, max_half)
        x0, x1 = max(0.5, px - half), min(w - 0.5, px + half)
        return {"kind": "patrol", "line": (x0, py, x1, py), "speed": args.speed}

    if pat == "waypoints":
        pts = parse_waypoints(args.waypoints) if args.waypoints else default_waypoints(w, h, margin)
        return {"kind": "waypoints", "waypoints": pts, "reach_ft": max(0.5, float(args.reach_ft))}

    raise ValueError(f"Unknown pattern: {pat!r}")


def place_from_plan(plan: dict, t: float, waypoint_idx: int = 0) -> tuple[float, float]:
    """Compute virtual opponent (x, y) in arena feet at elapsed time t."""
    kind = plan["kind"]
    if kind in ("line", "patrol"):
        x0, y0, x1, y1 = plan["line"]
        length = math.hypot(x1 - x0, y1 - y0)
        speed = abs(float(plan["speed"]))
        along = (speed * t) % (2.0 * length) if length > 1e-6 else 0.0
        share = (along if along <= length else 2.0 * length - along) / length if length > 1e-6 else 0.0
        return x0 + share * (x1 - x0), y0 + share * (y1 - y0)
    if kind in ("circle", "orbit"):
        cx, cy, radius = plan["circle"]
        angle = float(plan["speed"]) * t / radius if radius > 1e-6 else 0.0
        return cx + radius * math.cos(angle), cy + radius * math.sin(angle)
    if kind == "waypoints":
        pts = plan["waypoints"]
        return pts[waypoint_idx % len(pts)]
    return plan["point"]


def place(args, t):
    """Backward-compatible helper for callers passing parsed argparse args."""
    return place_from_plan(build_plan(args), t)


class Phantom(Node):
    def __init__(self, plan: dict, rate_hz: float = RATE_HZ):
        super().__init__("sim2real_phantom_opponent")
        self.plan = plan
        self.t0 = time.monotonic()
        self.waypoint_idx = 0
        self.waypoints_reached = 0
        self._last_advance_t = 0.0
        self._nemesis_pos = None

        self.pub = self.create_publisher(PointStamped, "/opponent/centroid", 10)
        self.status_pub = self.create_publisher(String, "/phantom/status", 10)
        self.create_subscription(PointStamped, "/nemesis/centroid", self._on_nemesis, 10)
        self.create_timer(1.0 / max(1.0, float(rate_hz)), self._tick)
        self.create_timer(0.25, self._publish_status)

    def _on_nemesis(self, msg: PointStamped):
        if not (math.isfinite(msg.point.x) and math.isfinite(msg.point.y) and math.isfinite(msg.point.z)):
            return
        if msg.point.z > 0.5:
            return
        self._nemesis_pos = (float(msg.point.x), float(msg.point.y))
        if self.plan["kind"] != "waypoints":
            return
        now = time.monotonic()
        if now - self._last_advance_t < 0.25:
            return
        wx, wy = place_from_plan(self.plan, now - self.t0, self.waypoint_idx)
        dist = math.hypot(self._nemesis_pos[0] - wx, self._nemesis_pos[1] - wy)
        if dist <= self.plan["reach_ft"]:
            pts = self.plan["waypoints"]
            self.waypoints_reached += 1
            self.waypoint_idx = (self.waypoint_idx + 1) % len(pts)
            self._last_advance_t = now
            nx, ny = pts[self.waypoint_idx]
            print(
                f"[phantom] waypoint #{self.waypoints_reached} reached (dist {dist:.2f} ft) "
                f"-> next [{self.waypoint_idx + 1}/{len(pts)}] ({nx:.1f}, {ny:.1f})",
                flush=True,
            )
            self._publish_status()

    def _current_xy(self) -> tuple[float, float]:
        return place_from_plan(self.plan, time.monotonic() - self.t0, self.waypoint_idx)

    def _tick(self):
        x, y = self._current_xy()
        msg = PointStamped()
        msg.header.stamp = self.get_clock().now().to_msg()
        msg.header.frame_id = "arena"
        msg.point.x = float(x)
        msg.point.y = float(y)
        msg.point.z = 0.0
        self.pub.publish(msg)

    def _publish_status(self):
        x, y = self._current_xy()
        pts = self.plan.get("waypoints", [])
        payload = {
            "pattern": self.plan["kind"],
            "x": round(x, 3),
            "y": round(y, 3),
            "waypoint_idx": self.waypoint_idx if pts else 0,
            "waypoints_reached": self.waypoints_reached,
            "total_waypoints": len(pts),
        }
        self.status_pub.publish(String(data=json.dumps(payload)))


def describe_plan(plan: dict) -> str:
    kind = plan["kind"]
    if kind == "static":
        x, y = plan["point"]
        return f"static ({x:.1f}, {y:.1f})"
    if kind in ("orbit", "circle"):
        cx, cy, r = plan["circle"]
        return f"{kind} center=({cx:.1f}, {cy:.1f}) r={r:.1f} ft @ {plan['speed']:g} ft/s"
    if kind in ("patrol", "line"):
        x0, y0, x1, y1 = plan["line"]
        return f"{kind} ({x0:.1f}, {y0:.1f}) <-> ({x1:.1f}, {y1:.1f}) @ {plan['speed']:g} ft/s"
    if kind == "waypoints":
        pts = ", ".join(f"({x:.1f},{y:.1f})" for x, y in plan["waypoints"])
        return f"waypoints [{pts}] reach={plan['reach_ft']:g} ft"
    return str(plan)


def main():
    ap = argparse.ArgumentParser(description="Publish a virtual /opponent/centroid for solo RL/control tests.")
    ap.add_argument("--pattern", choices=("static", "orbit", "patrol", "waypoints"), default=None,
                    help="solo test pattern (default: legacy --at/--line/--circle)")
    ap.add_argument("--floor", type=parse_floor, default=(48.0, 48.0), metavar="WxH",
                    help="test floor size in feet (default 48x48)")
    ap.add_argument("--margin", type=float, default=None, help="wall keep-in margin in feet for auto patterns")
    ap.add_argument("--x", type=float, default=None, help="target/center X in ft (default: floor center)")
    ap.add_argument("--y", type=float, default=None, help="target/center Y in ft (default: floor center)")
    ap.add_argument("--radius", type=float, default=None, help="circle radius in ft for --pattern orbit")
    ap.add_argument("--span", type=float, default=None, help="line length in ft for --pattern patrol")
    ap.add_argument("--waypoints", type=str, default=None, help="custom waypoints 'x1,y1;x2,y2;...'")
    ap.add_argument("--reach-ft", type=float, default=3.5, help="distance in ft to advance waypoint (default 3.5)")
    ap.add_argument("--speed", type=float, default=4.0, help="ft/s along orbit/patrol/line/circle (default 4)")
    ap.add_argument("--rate-hz", type=float, default=RATE_HZ, help="publish rate in Hz (default 30)")

    # Legacy flags (SIM2REAL/run.sh compatibility)
    path = ap.add_mutually_exclusive_group()
    path.add_argument("--at", nargs=2, type=float, metavar=("X", "Y"), default=None, help="stand at this point")
    path.add_argument("--line", nargs=4, type=float, metavar=("X0", "Y0", "X1", "Y1"), help="back and forth between two points")
    path.add_argument("--circle", nargs=3, type=float, metavar=("X", "Y", "R"), help="round a circle (center x y, radius)")
    args = ap.parse_args()

    plan = build_plan(args)
    rclpy.init()
    node = Phantom(plan, rate_hz=args.rate_hz)
    print(f"[phantom] /opponent/centroid at {args.rate_hz:g} Hz: {describe_plan(plan)}", flush=True)
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, rclpy.executors.ExternalShutdownException):
        pass
    finally:
        if rclpy.ok():
            node.destroy_node()
            rclpy.shutdown()


if __name__ == "__main__":
    main()
