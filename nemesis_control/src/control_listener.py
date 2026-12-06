#!/usr/bin/env python3
import math
import rclpy
import threading
import time
from rclpy.node import Node

from std_msgs.msg import Float32MultiArray

# A command older than this is treated as "no command" (see get_channels).
STALE_SEC = 0.15

# Global variables
global_ch1 = None
global_ch2 = None
global_ch3 = -1.0       # blade: stopped unless a message says otherwise
global_ch4 = 0.0        # arm: no command
global_ch_time = None
global_ch_lock = threading.Lock()


class ControlSubscriberNode(Node):
    def __init__(self):
        super().__init__("control_subscriber_node")
        self.control_sub_ = self.create_subscription(
            Float32MultiArray,
            "/control/channels",
            self.control_channels_callback,
            10,
        )

    def control_channels_callback(self, msg: Float32MultiArray):
        if len(msg.data) < 2:
            return
        ch1 = float(msg.data[0])
        ch2 = float(msg.data[1])
        global global_ch1, global_ch2, global_ch3, global_ch4, global_ch_time

        if not (math.isfinite(ch1) and math.isfinite(ch2)):
            with global_ch_lock:
                global_ch1 = None
                global_ch2 = None
                global_ch3 = -1.0
                global_ch4 = 0.0
                global_ch_time = None
            self.get_logger().warn(
                f"Rejected non-finite tread command ({ch1}, {ch2}); commanding neutral",
                throttle_duration_sec=1.0,
            )
            return

        ch3 = float(msg.data[2]) if len(msg.data) > 2 else -1.0
        ch4 = float(msg.data[3]) if len(msg.data) > 3 else 0.0
        if not math.isfinite(ch3):
            ch3 = -1.0
        if not math.isfinite(ch4):
            ch4 = 0.0

        with global_ch_lock:
            global_ch1 = ch1
            global_ch2 = ch2
            global_ch3 = ch3
            global_ch4 = ch4
            global_ch_time = time.monotonic()


def get_channels():
    """Latest (left, right, blade, arm) from /control/channels.

    Returns four Nones if nothing has arrived yet, the last tread command was
    rejected as non-finite, or the last message is older than STALE_SEC, so the
    caller can fall back to neutral instead of repeating an old command forever.
    """
    with global_ch_lock:
        if (
            global_ch_time is None
            or global_ch1 is None
            or global_ch2 is None
            or time.monotonic() - global_ch_time > STALE_SEC
        ):
            return None, None, None, None
        return global_ch1, global_ch2, global_ch3, global_ch4


def main(args=None):
    rclpy.init(args=args)

    control_subscriber_node = ControlSubscriberNode()

    rclpy.spin(control_subscriber_node)

    control_subscriber_node.destroy_node()
    rclpy.shutdown()


if __name__ == "__main__":
    main()

