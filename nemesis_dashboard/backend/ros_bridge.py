"""The ROS side of the backend. The only module that imports rclpy: with
--no-ros the Dashboard uses NullRos (app.py) and this file is never loaded."""

from __future__ import annotations

import json
import math
import time
from typing import TYPE_CHECKING

import rclpy
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from rclpy.qos import QoSProfile, ReliabilityPolicy, HistoryPolicy
from std_msgs.msg import Float64, Bool, Float32MultiArray, Int32MultiArray, String
from geometry_msgs.msg import PointStamped, PoseStamped
from sensor_msgs.msg import Imu, Image

from utils.geometry import quat_to_yaw_deg

from .config import FRAME_ID, OVERRIDE_PUBLISH_HZ

if TYPE_CHECKING:
    from .app import Dashboard


class NemesisNode(Node):
    def __init__(self, app: "Dashboard"):
        super().__init__("nemesis_backend_node")
        self.app = app

        # --- CENTROID & OPTICAL-FLOW YAW PUBLISHERS (from video processing) ---
        self.nem_centroid_pub = self.create_publisher(PointStamped, "/nemesis/centroid", 10)
        self.opp_centroid_pub = self.create_publisher(PointStamped, "/opponent/centroid", 10)
        self.nem_flow_pub = self.create_publisher(Float32MultiArray, "/nemesis/flow_dyaw", 10)
        self.nem_override_pub = self.create_publisher(Bool, "/nemesis/override", 10)

        # --- IMAGE PUBLISHER (raw BGR frames for pose tracker) ---
        image_qos = QoSProfile(
            reliability=ReliabilityPolicy.BEST_EFFORT,
            history=HistoryPolicy.KEEP_LAST,
            depth=1,
        )
        self.image_pub = self.create_publisher(Image, "/camera/image_raw", image_qos)

        # --- Subscribers: what the page shows about the robot and the policy ---
        self.create_subscription(Imu, "/nemesis/imu", self._on_imu_data, 50)
        self.create_subscription(Float64, "/nemesis/weapon/erpm", self._on_weapon_erpm, 10)
        self.create_subscription(Int32MultiArray, "/nemesis/motor_erpm", self._on_motor_erpm, 10)
        self.create_subscription(Float32MultiArray, "/control/channels", self._on_commands, 20)
        self.create_subscription(String, "/nemesis/policy/status", self._on_policy_status, 10)
        # TODO: confirm real topic names (these four come from the simulator)
        self.create_subscription(Float64, "/nemesis/weapon_motor/cmd_vel", self._on_weapon_motor_data, 10)
        self.create_subscription(Float64, "/nemesis/arm_motor/cmd_vel", self._on_arm_motor_data, 10)
        self.create_subscription(Float64, "/nemesis/left_wheels/cmd_vel", self._on_left_wheel_data, 10)
        self.create_subscription(Float64, "/nemesis/right_wheels/cmd_vel", self._on_right_wheel_data, 10)
        self.create_subscription(PoseStamped, "/nemesis/pose", self._on_pose_data, 10)
        self.create_subscription(Float32MultiArray, "/nemesis/predicted_arc", self._on_predicted_arc, 10)

        # Publish the override state at a fixed rate, independent of the camera:
        # manual takeover must still work when no frames are arriving.
        self.create_timer(1.0 / OVERRIDE_PUBLISH_HZ, self._publish_override_state)

        self.get_logger().info("--- NEMESIS BACKEND NODE READY ---")

    def _publish_override_state(self):
        msg = Bool()
        msg.data = self.app.override
        self.nem_override_pub.publish(msg)

    # --- Centroid publishing (called from the vision loop) ---
    def publish_centroid(self, pub, cx: float, cy: float, coasting: bool = False):
        """Arena position of one robot. point.z is 0.0 when the position comes
        from a detection in this frame and 1.0 when the tracker is coasting
        (extrapolating a robot the detector did not find), so consumers that
        want real fixes only can tell them apart."""
        msg = PointStamped()
        msg.header.stamp = self.get_clock().now().to_msg()
        msg.header.frame_id = FRAME_ID
        msg.point.x = float(cx)
        msg.point.y = float(cy)
        msg.point.z = 1.0 if coasting else 0.0
        pub.publish(msg)

    def publish_flow_dyaw(self, dyaw_rad: float, omega_rps: float, dt_s: float, inliers: int):
        """Inter-frame masked optical-flow rotation [dyaw_rad, omega_rps, dt_s, inliers] in arena frame."""
        msg = Float32MultiArray()
        msg.data = [float(dyaw_rad), float(omega_rps), float(dt_s), float(inliers)]
        self.nem_flow_pub.publish(msg)

    # --- Raw image publishing (called from the capture loop) ---
    def publish_image(self, frame):
        # Only the (currently parked) 6D pose tracker consumes raw frames.
        # Serialising ~8 MB per frame is expensive, so skip it until something
        # actually subscribes to /camera/image_raw.
        if self.image_pub.get_subscription_count() == 0:
            return
        h, w = frame.shape[:2]
        msg = Image()
        msg.header.stamp = self.get_clock().now().to_msg()
        msg.header.frame_id = FRAME_ID
        msg.height = h
        msg.width = w
        msg.encoding = "bgr8"
        msg.is_bigendian = 0
        msg.step = w * 3
        msg.data = frame.tobytes()
        self.image_pub.publish(msg)

    # --- Incoming robot data handlers: all of it goes to app.robot (derived.py) ---
    def _on_weapon_motor_data(self, msg):
        self.app.robot.on_weapon_rpm(time.perf_counter(), msg.data)

    def _on_arm_motor_data(self, msg):
        # TODO: not yet wired up — arm motor RPM → telemetry
        self.app.robot.heard("arm_motor", time.perf_counter())

    def _on_left_wheel_data(self, msg):
        # TODO: not yet wired up — left wheel speed → telemetry
        self.app.robot.heard("leftWheel_motor", time.perf_counter())

    def _on_right_wheel_data(self, msg):
        # TODO: not yet wired up — right wheel speed → telemetry
        self.app.robot.heard("rightWheel_motor", time.perf_counter())

    def _on_weapon_erpm(self, msg: Float64):
        self.app.robot.on_weapon_erpm(time.perf_counter(), msg.data)

    def _on_commands(self, msg: Float32MultiArray):
        data = list(msg.data)
        self.app.robot.on_commands(time.perf_counter(), data)
        if len(data) >= 2:
            def finite(val: float, default: float = 0.0) -> float:
                v = float(val)
                return v if math.isfinite(v) else default
            self.app.state.record_control(
                left=finite(data[0], 0.0),
                right=finite(data[1], 0.0),
                blade=finite(data[2], -1.0) if len(data) > 2 else -1.0,
                arm=finite(data[3], 0.0) if len(data) > 3 else 0.0,
                override=bool(self.app.override),
                now=time.time(),
            )

    def _on_motor_erpm(self, msg: Int32MultiArray):
        data = msg.data
        items = [{"canId": int(data[i]), "erpm": int(data[i + 1])} for i in range(0, len(data) - 1, 2)]
        items.sort(key=lambda item: item["canId"])
        self.app.state.record_motors(items=items, now=time.time())

    def _on_policy_status(self, msg: String):
        try:
            status = json.loads(msg.data)
        except ValueError:
            self.get_logger().warn("/nemesis/policy/status is not JSON", throttle_duration_sec=10)
            return
        self.app.robot.on_policy_status(time.perf_counter(), status)

    def _on_pose_data(self, msg: PoseStamped):
        # TODO: not yet wired up — pose → dashboard
        return

    def _on_imu_data(self, msg: Imu):
        q = msg.orientation
        norm = math.sqrt(q.w * q.w + q.x * q.x + q.y * q.y + q.z * q.z)
        yaw = quat_to_yaw_deg(q.x, q.y, q.z, q.w) if (math.isfinite(norm) and 0.85 < norm < 1.15) else None
        gz = float(msg.angular_velocity.z) if math.isfinite(msg.angular_velocity.z) else 0.0
        self.app.robot.on_imu(time.perf_counter(), yaw, gz)

    def _on_predicted_arc(self, msg: Float32MultiArray):
        """Receives flat [x0,y0, x1,y1, ...] arc from policy engine, forwards to frontend."""
        data = msg.data
        arc = []
        for i in range(0, len(data) - 1, 2):
            arc.append({"x": float(data[i]), "y": float(data[i + 1])})
        self.app.server.publish_arc(arc)


class RosBridge:
    """What the rest of the backend sees of ROS (NullRos in app.py is its stand-in)."""

    def __init__(self, app: "Dashboard"):
        rclpy.init()
        self.node = NemesisNode(app)

    def publish_centroid(self, robot: str, cx: float, cy: float, coasting: bool = False):
        """robot: "nemesis" or "opponent"."""
        if not rclpy.ok():  # Ctrl-C shut ROS down during this frame
            return
        pub = self.node.nem_centroid_pub if robot == "nemesis" else self.node.opp_centroid_pub
        self.node.publish_centroid(pub, cx, cy, coasting)

    def publish_flow_dyaw(self, dyaw_rad: float, omega_rps: float, dt_s: float, inliers: int):
        if rclpy.ok():
            self.node.publish_flow_dyaw(dyaw_rad, omega_rps, dt_s, inliers)

    def publish_image(self, frame):
        if rclpy.ok():
            self.node.publish_image(frame)

    def spin(self):
        """Runs the node in the calling (main) thread until Ctrl-C."""
        try:
            rclpy.spin(self.node)
        except (KeyboardInterrupt, ExternalShutdownException):
            pass

    def shutdown(self):
        # Ctrl-C may already have shut the ROS context down
        if rclpy.ok():
            self.node.destroy_node()
            rclpy.shutdown()
