#!/usr/bin/env python3
"""ROS 2 LoRa IMU & motor telemetry receiver with auto-reconnect and lever-arm compensation.

Decodes:
  - 68-byte v1 telemetry packets (IMU + status flags [imu_ok, can_ok] + up to 4 CAN motors)
  - 44-byte and 48-byte legacy telemetry packets (IMU + optional weapon ERPM float)

Publishes:
  - /nemesis/imu           (sensor_msgs/Imu, unit quaternion + lever-arm compensated linear accel)
  - /nemesis/motor_erpm    (std_msgs/Int32MultiArray, repeating [CAN ID, ERPM] pairs for v1 packets)
  - /nemesis/weapon/erpm   (std_msgs/Float64, preserved for 48-byte legacy packets)

Failsafes:
  - Outer USB serial auto-reconnect loop (re-scans /dev/ttyACM* & /dev/ttyUSB* every 1 s)
  - Throttled LoRa/IMU signal-loss (> 1.0 s silence) & recovery logging
  - NaN/Inf & quaternion norm rejection + v1 imu_ok==False suppression (never publish dead IMU)
"""

import glob
import math
import os
import threading
import time
from queue import Empty, Full, Queue
from typing import Callable, Optional, Tuple

import rclpy
from rclpy.node import Node
from sensor_msgs.msg import Imu
from std_msgs.msg import Float64, Int32MultiArray, MultiArrayDimension

# IMPORTANT: This implementation uses pySerialTransfer for all serial I/O.
from pySerialTransfer import pySerialTransfer as txfer
from serial import SerialException

try:
    from telemetry_packet import (
        LEGACY_PACKET_RPM_SIZE,
        LEGACY_PACKET_SIZE,
        PACKET_SIZE,
        parse_packet,
    )
except ImportError:  # pragma: no cover - when imported as telemetry.ros_node.telemetry_receiver_ros
    from .telemetry_packet import (
        LEGACY_PACKET_RPM_SIZE,
        LEGACY_PACKET_SIZE,
        PACKET_SIZE,
        parse_packet,
    )


# === CONFIG - override with NEMESIS_IMU_PORT or TELEMETRY_PORT, else auto-detect ===
def _detect_port(default: str = "/dev/ttyACM0") -> str:
    env_port = os.environ.get("NEMESIS_IMU_PORT") or os.environ.get("TELEMETRY_PORT")
    if env_port:
        return env_port
    for pattern in ("/dev/ttyACM*", "/dev/ttyUSB*"):
        matches = sorted(glob.glob(pattern))
        if matches:
            return matches[0]
    return default


PORT = _detect_port()
BAUDRATE = 115200  # kept for logging only; pySerialTransfer uses the underlying serial default

# IMU lever-arm offset from robot centre of mass in body frame (+x forward, +y left), meters.
# Measured robot: width = 3 ft 10 in (3.8333 ft), length = 1.5 ft.
# IMU mounted 3 ft from left edge (1.0833 ft right of centre -> y = -0.3302 m)
# and 6 in (0.5 ft) from front edge (0.25 ft forward of centre -> x = +0.0762 m).
IMU_OFFSET_X_M = float(os.environ.get("NEMESIS_IMU_OFFSET_X_M", "0.0762"))
IMU_OFFSET_Y_M = float(os.environ.get("NEMESIS_IMU_OFFSET_Y_M", "-0.3302"))

DEFAULT_RECONNECT_INTERVAL_S = 1.0
DEFAULT_OPEN_SETTLE_S = 2.0
DEFAULT_SIGNAL_LOSS_S = 1.0
DEFAULT_READ_STALL_S = 10.0
DEFAULT_WARN_THROTTLE_S = 5.0
QUAT_NORM_MIN = 0.1
QUAT_NORM_MAX = 10.0


def validate_imu_packet(packet: dict) -> Tuple[bool, str]:
    """Validate parsed telemetry packet before publishing /nemesis/imu.

    Checks:
      1. For v1+ packets, requires status.imu_ok == True (rejects stale/dead BNO08x data
         while LoRa link is still alive). Legacy v0 packets have no status flags.
      2. All 10 IMU floats (quat w/x/y/z, gyro x/y/z, accel x/y/z) must be finite.
      3. Quaternion norm must satisfy 0.1 < norm < 10.0.
    """
    if not isinstance(packet, dict):
        return False, "malformed packet"

    version = int(packet.get("protocol_version", 0))
    if version >= 1:
        status = packet.get("status") or {}
        if not status.get("imu_ok", False):
            return False, "imu_ok=False (BNO08x IMU fault on robot)"

    try:
        q = packet["quaternion"]
        g = packet["gyroscope"]
        a = packet["accelerometer"]
        vals = (
            float(q["w"]), float(q["x"]), float(q["y"]), float(q["z"]),
            float(g["x"]), float(g["y"]), float(g["z"]),
            float(a["x"]), float(a["y"]), float(a["z"]),
        )
    except (KeyError, TypeError, ValueError):
        return False, "missing or non-numeric IMU fields"

    if not all(math.isfinite(v) for v in vals):
        return False, "non-finite IMU float(s)"

    qw, qx, qy, qz = vals[:4]
    gx, gy, gz = vals[4:7]
    ax, ay, az = vals[7:10]
    norm = math.sqrt(qw * qw + qx * qx + qy * qy + qz * qz)
    if not (0.5 <= norm <= 2.5):
        return False, f"invalid quaternion norm={norm:.4f}"
    if max(abs(gx), abs(gy), abs(gz)) > 40.0:
        return False, f"corrupt gyro magnitude max={max(abs(gx), abs(gy), abs(gz)):.2f} rad/s"
    if max(abs(ax), abs(ay), abs(az)) > 250.0:
        return False, f"corrupt accel magnitude max={max(abs(ax), abs(ay), abs(az)):.2f} m/s^2"

    return True, ""


class SerialReader(threading.Thread):
    """Uses pySerialTransfer to receive framed packets reliably with automatic
    USB serial reconnect, port re-discovery, and LoRa signal-loss watchdog logging.
    The thread pushes parsed packets to packet_queue.
    """

    def __init__(
        self,
        port: Optional[str],
        packet_queue: Queue,
        *,
        reconnect_interval_s: float = DEFAULT_RECONNECT_INTERVAL_S,
        open_settle_s: float = DEFAULT_OPEN_SETTLE_S,
        signal_loss_s: float = DEFAULT_SIGNAL_LOSS_S,
        read_stall_s: float = DEFAULT_READ_STALL_S,
        warn_throttle_s: float = DEFAULT_WARN_THROTTLE_S,
        port_detector: Optional[Callable[[], str]] = None,
        link_factory: Optional[Callable[[str], object]] = None,
        log_fn: Optional[Callable[[str], None]] = None,
    ):
        super().__init__(daemon=True)
        self.port = port or _detect_port()
        self.packet_queue = packet_queue
        self._stop_event = threading.Event()
        self.running = True
        self.link = None

        self.reconnect_interval_s = max(0.01, float(reconnect_interval_s))
        self.open_settle_s = max(0.0, float(open_settle_s))
        self.signal_loss_s = max(0.05, float(signal_loss_s))
        self.read_stall_s = float(read_stall_s)
        self.warn_throttle_s = max(0.1, float(warn_throttle_s))
        self._port_detector = port_detector or (lambda: _detect_port(self.port))
        self._link_factory = link_factory or txfer.SerialTransfer
        self._check_device_path = link_factory is None
        self._log = log_fn or (lambda msg: print(msg, flush=True))

        # Watchdog / reconnect state (inspectable by tests)
        self.reconnect_count = 0
        self._ever_opened = False
        self._ever_received_packet = False
        self._last_packet_t: Optional[float] = None
        self._signal_lost = False
        self._last_loss_warn_t = 0.0
        self._last_open_warn_t = 0.0
        self._last_crc_warn_t = 0.0

    def _enqueue_packet(self, packet: dict):
        try:
            self.packet_queue.put_nowait(packet)
        except Full:
            # Drop oldest stale packet so reader never deadlocks behind a slow consumer
            try:
                self.packet_queue.get_nowait()
            except Empty:
                pass
            try:
                self.packet_queue.put_nowait(packet)
            except Full:
                pass

    def _check_signal_loss(self, now: float):
        if not self._ever_received_packet or self._last_packet_t is None:
            return
        age = now - self._last_packet_t
        if age > self.signal_loss_s:
            if not self._signal_lost:
                self._signal_lost = True
                self._last_loss_warn_t = now
                self._log(
                    f"[WARN] LoRa/IMU signal lost (>{self.signal_loss_s:.1f}s without packet)"
                )
            elif (now - self._last_loss_warn_t) >= self.warn_throttle_s:
                self._last_loss_warn_t = now
                self._log(
                    f"[WARN] LoRa/IMU signal lost ({age:.1f}s without packet)"
                )

    def _close_link(self):
        link = self.link
        self.link = None
        if link is not None:
            try:
                link.close()
                self._log("[SerialReader] pySerialTransfer closed")
            except Exception:
                pass

    def run(self):
        while self.running and not self._stop_event.is_set():
            active_port = self._port_detector() or self.port
            self.port = active_port
            had_packet_this_session = False
            last_path_check_t = time.monotonic()

            try:
                self.link = self._link_factory(active_port)
                self.link.open()
                # Allow microcontroller / USB-CDC link to settle after open (interruptible)
                if self.open_settle_s > 0.0 and self._stop_event.wait(self.open_settle_s):
                    break

                if self._ever_opened:
                    self.reconnect_count += 1
                    self._log(f"[INFO] [SerialReader] Reconnected pySerialTransfer on {active_port}")
                else:
                    self._ever_opened = True
                    self._log(f"[SerialReader] Opened pySerialTransfer on {active_port}")
                    self._log(
                        f"[SerialReader] Expecting payload size: {PACKET_SIZE}B v1 or "
                        f"legacy {LEGACY_PACKET_SIZE}B/{LEGACY_PACKET_RPM_SIZE}B"
                    )

                while self.running and not self._stop_event.is_set():
                    if not self.link.available():
                        now = time.monotonic()
                        status = getattr(self.link, "status", None)
                        status_val = getattr(status, "value", 0)
                        if status_val < 0:
                            if (now - self._last_crc_warn_t) >= 1.0:
                                self._last_crc_warn_t = now
                                if status == txfer.Status.CRC_ERROR:
                                    self._log("[SerialReader] ERROR: CRC_ERROR")
                                elif status == txfer.Status.PAYLOAD_ERROR:
                                    self._log("[SerialReader] ERROR: PAYLOAD_ERROR")
                                elif status == txfer.Status.STOP_BYTE_ERROR:
                                    self._log("[SerialReader] ERROR: STOP_BYTE_ERROR")
                                else:
                                    name = getattr(status, "name", str(status))
                                    self._log(f"[SerialReader] ERROR: {name}")
                            self._stop_event.wait(0.001)
                            continue

                        self._check_signal_loss(now)

                        # Detect unplugged USB serial device even if driver returns 0 bytes instead of raising
                        if (
                            self._check_device_path
                            and active_port.startswith("/dev/")
                            and (now - last_path_check_t) >= 0.5
                        ):
                            last_path_check_t = now
                            if not os.path.exists(active_port):
                                raise OSError(f"Serial device disappeared: {active_port}")

                        # Detect wedged serial link after packets were previously flowing
                        if (
                            self.read_stall_s > 0.0
                            and had_packet_this_session
                            and self._last_packet_t is not None
                            and (now - self._last_packet_t) >= self.read_stall_s
                        ):
                            self._log(
                                f"[WARN] [SerialReader] Read stall on {active_port} "
                                f"(>{self.read_stall_s:.1f}s without packet); reopening serial link"
                            )
                            break

                        self._stop_event.wait(0.001)
                        continue

                    rec_size = self.link.bytes_read
                    payload = bytes(self.link.rx_buff[:rec_size])
                    packet = parse_packet(payload)
                    if packet is not None:
                        now = time.monotonic()
                        if self._signal_lost:
                            outage = (now - self._last_packet_t) if self._last_packet_t is not None else 0.0
                            self._signal_lost = False
                            self._log(f"[INFO] LoRa/IMU signal recovered after {outage:.1f}s")
                        self._last_packet_t = now
                        self._ever_received_packet = True
                        had_packet_this_session = True
                        self._enqueue_packet(packet)
                    elif rec_size > 0:
                        self._log(
                            f"[SerialReader] Invalid telemetry packet: {rec_size} bytes "
                            f"(expected {PACKET_SIZE}B v1 or legacy {LEGACY_PACKET_SIZE}B/{LEGACY_PACKET_RPM_SIZE}B)"
                        )

            except (SerialException, OSError, Exception) as e:
                now = time.monotonic()
                self._check_signal_loss(now)
                if (now - self._last_open_warn_t) >= self.warn_throttle_s or had_packet_this_session:
                    self._last_open_warn_t = now
                    self._log(
                        f"[WARN] [SerialReader] Serial error on {active_port}: {e}; "
                        f"re-detecting port in {self.reconnect_interval_s:.1f}s"
                    )
            finally:
                self._close_link()

            if self.running and not self._stop_event.is_set():
                self._stop_event.wait(self.reconnect_interval_s)

    def stop(self):
        self.running = False
        self._stop_event.set()


class ImuPublisher(Node):
    def __init__(
        self,
        *,
        start_reader: bool = True,
        signal_loss_s: float = DEFAULT_SIGNAL_LOSS_S,
        imu_offset_x_m: float = IMU_OFFSET_X_M,
        imu_offset_y_m: float = IMU_OFFSET_Y_M,
    ):
        super().__init__("imu_publisher_node")
        self.publisher_ = self.create_publisher(Imu, "/nemesis/imu", 10)
        # VESC CAN motor ERPM pairs (68-byte v1 protocol)
        self.motor_publisher = self.create_publisher(
            Int32MultiArray, "/nemesis/motor_erpm", 10
        )
        # Legacy 48-byte weapon VESC ERPM topic (preserved for backwards compatibility)
        self.erpm_publisher_ = self.create_publisher(Float64, "/nemesis/weapon/erpm", 10)

        self.imu_offset_x_m = float(imu_offset_x_m)
        self.imu_offset_y_m = float(imu_offset_y_m)
        self.packet_queue = Queue(maxsize=200)
        self.signal_loss_s = max(0.05, float(signal_loss_s))
        self.warn_throttle_s = DEFAULT_WARN_THROTTLE_S

        self._last_imu_pub_t: Optional[float] = None
        self._imu_lost = False
        self._last_imu_loss_warn_t = 0.0
        self._last_invalid_warn_t = 0.0
        self.packet_count = 0
        self.rejected_imu_count = 0

        # Lever-arm tangential acceleration & frozen-timestamp detector state
        self._prev_gz: Optional[float] = None
        self._prev_ts_ms: Optional[int] = None
        self._same_ts_streak: int = 0
        self._alpha_z = 0.0

        self.serial_reader = None
        if start_reader:
            self.serial_reader = SerialReader(
                PORT,
                self.packet_queue,
                signal_loss_s=self.signal_loss_s,
            )
            self.serial_reader.start()

        timer_period = 0.01
        self.timer = self.create_timer(timer_period, self.timer_callback)
        self.get_logger().info(
            f"IMU Publisher Node started (pySerialTransfer; lever arm "
            f"x={self.imu_offset_x_m:+.4f}m, y={self.imu_offset_y_m:+.4f}m)"
        )

    def _reset_lever_arm_state(self):
        self._prev_gz = None
        self._prev_ts_ms = None
        self._same_ts_streak = 0
        self._alpha_z = 0.0

    def _check_signal_watchdog(self, now: Optional[float] = None):
        if self._last_imu_pub_t is None:
            return
        now = time.monotonic() if now is None else now
        age = now - self._last_imu_pub_t
        if age > self.signal_loss_s:
            if not self._imu_lost:
                self._imu_lost = True
                self._last_imu_loss_warn_t = now
                self._reset_lever_arm_state()
                self.get_logger().warn(
                    f"[WARN] LoRa/IMU signal lost (>{self.signal_loss_s:.1f}s without packet)"
                )
            elif (now - self._last_imu_loss_warn_t) >= self.warn_throttle_s:
                self._last_imu_loss_warn_t = now
                self.get_logger().warn(
                    f"[WARN] LoRa/IMU signal lost ({age:.1f}s without valid IMU)"
                )

    def timer_callback(self):
        try:
            while True:
                packet = self.packet_queue.get_nowait()
                self.publish_imu_message(packet)
        except Empty:
            pass
        self._check_signal_watchdog()

    def publish_imu_message(self, packet) -> bool:
        """Validate & publish /nemesis/imu, /nemesis/motor_erpm, and legacy /nemesis/weapon/erpm.
        Returns True if a valid /nemesis/imu message was published, False if suppressed."""
        now = time.monotonic()
        imu_valid, reason = validate_imu_packet(packet)

        # Reject packets whose device timestamp_ms has stopped advancing across >= 5 consecutive frames
        if imu_valid and isinstance(packet, dict):
            ts_check = packet.get("timestamp_ms")
            if ts_check is not None and self._prev_ts_ms is not None and int(ts_check) == int(self._prev_ts_ms):
                self._same_ts_streak += 1
                if self._same_ts_streak >= 5:
                    imu_valid = False
                    reason = f"frozen device timestamp_ms={ts_check} ({self._same_ts_streak} repeats)"
            else:
                self._same_ts_streak = 0

        if imu_valid:
            q = packet["quaternion"]
            g = packet["gyroscope"]
            a = packet["accelerometer"]
            qw, qx, qy, qz = float(q["w"]), float(q["x"]), float(q["y"]), float(q["z"])
            norm = math.sqrt(qw * qw + qx * qx + qy * qy + qz * qz)

            msg = Imu()
            msg.header.stamp = self.get_clock().now().to_msg()
            msg.header.frame_id = "imu_link"

            msg.orientation.w = qw / norm
            msg.orientation.x = qx / norm
            msg.orientation.y = qy / norm
            msg.orientation.z = qz / norm

            gx = float(g["x"])
            gy = float(g["y"])
            gz = float(g["z"])
            msg.angular_velocity.x = gx
            msg.angular_velocity.y = gy
            msg.angular_velocity.z = gz

            # Estimate smoothed yaw angular acceleration alpha_z for tangential lever-arm term
            ts_ms = packet.get("timestamp_ms")
            if self._imu_lost:
                self._reset_lever_arm_state()
            if ts_ms is not None and self._prev_gz is not None and self._prev_ts_ms is not None:
                dt_s = (int(ts_ms) - int(self._prev_ts_ms)) * 1e-3
                if 0.002 <= dt_s <= 0.2:
                    raw_alpha = (gz - self._prev_gz) / dt_s
                    if math.isfinite(raw_alpha):
                        self._alpha_z = 0.7 * self._alpha_z + 0.3 * raw_alpha
                elif dt_s > 0.2 or dt_s < 0.0:
                    self._alpha_z = 0.0
            self._prev_gz = gz
            self._prev_ts_ms = ts_ms

            # Remove centripetal + tangential acceleration caused by off-centre IMU mounting:
            #   a_com = a_imu + omega^2 * r + (alpha_z * r_y, -alpha_z * r_x)
            ax_imu = float(a["x"])
            ay_imu = float(a["y"])
            az_imu = float(a["z"])
            msg.linear_acceleration.x = (
                ax_imu + (gz * gz) * self.imu_offset_x_m + self._alpha_z * self.imu_offset_y_m
            )
            msg.linear_acceleration.y = (
                ay_imu + (gz * gz) * self.imu_offset_y_m - self._alpha_z * self.imu_offset_x_m
            )
            msg.linear_acceleration.z = az_imu

            self.publisher_.publish(msg)
            if self._imu_lost:
                outage = (now - self._last_imu_pub_t) if self._last_imu_pub_t is not None else 0.0
                self._imu_lost = False
                self.get_logger().info(f"[INFO] LoRa/IMU signal recovered after {outage:.1f}s")
            self._last_imu_pub_t = now
            self.packet_count += 1

            if self.packet_count % 50 == 0:
                self.get_logger().info(
                    f"Published {self.packet_count} IMU messages | "
                    f"Quat: [{msg.orientation.w:.3f}, {msg.orientation.x:.3f}, "
                    f"{msg.orientation.y:.3f}, {msg.orientation.z:.3f}]"
                )
        else:
            self.rejected_imu_count += 1
            self._reset_lever_arm_state()
            if (now - self._last_invalid_warn_t) >= 2.0:
                self._last_invalid_warn_t = now
                self.get_logger().warn(f"[WARN] Suppressing /nemesis/imu: {reason}")

        # Motor CAN ERPM telemetry (v1 68-byte protocol) can remain valid even when BNO08x IMU faults
        if isinstance(packet, dict):
            motors = packet.get("motors")
            if motors is not None and (int(packet.get("protocol_version", 0)) >= 1 or len(motors) > 0):
                motor_msg = Int32MultiArray()
                motor_msg.layout.dim = []
                if motors:
                    dimension = MultiArrayDimension()
                    dimension.label = "repeating [CAN ID, electrical RPM] pairs"
                    dimension.size = len(motors) * 2
                    dimension.stride = dimension.size
                    motor_msg.layout.dim = [dimension]
                    for motor in motors:
                        motor_msg.data.extend([int(motor["id"]), int(motor["erpm"])])
                self.motor_publisher.publish(motor_msg)

            # Legacy 48-byte weapon ERPM topic
            erpm = packet.get("erpm")
            if erpm is not None:
                try:
                    erpm_f = float(erpm)
                except (TypeError, ValueError):
                    erpm_f = float("nan")
                if math.isfinite(erpm_f):
                    self.erpm_publisher_.publish(Float64(data=erpm_f))

        return imu_valid

    def destroy_node(self):
        self.get_logger().info("Shutting down IMU Publisher Node...")
        if self.serial_reader:
            self.serial_reader.stop()
            self.serial_reader.join(timeout=2.0)
        super().destroy_node()


def main(args=None):
    rclpy.init(args=args)
    node = ImuPublisher()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        print("\nShutting down...")
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()
