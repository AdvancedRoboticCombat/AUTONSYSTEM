"""Shared decoder for the transmitter's SerialTransfer telemetry payload.

Supports:
  - 68-byte v1 packet: ``<BBHI10f4B4i`` (version, motor_count, flags [imu_ok, can_ok],
    timestamp_ms, quaternion[4], gyro[3], accel[3], motor_ids[4], motor_erpm[4])
  - 44-byte legacy v0 packet: ``<I10f`` (timestamp_ms, quaternion[4], gyro[3], accel[3])
  - 48-byte legacy v0+ERPM packet: ``<I10ff`` (44-byte legacy + weapon VESC ERPM float)
"""

import struct
from typing import Optional

LEGACY_PACKET_FORMAT = "<I10f"
LEGACY_PACKET_RPM_FORMAT = "<I10ff"
PACKET_FORMAT = "<BBHI10f4B4i"

LEGACY_PACKET_SIZE = struct.calcsize(LEGACY_PACKET_FORMAT)          # 44 bytes
LEGACY_PACKET_RPM_SIZE = struct.calcsize(LEGACY_PACKET_RPM_FORMAT)  # 48 bytes
PACKET_SIZE = struct.calcsize(PACKET_FORMAT)                        # 68 bytes
PACKET_SIZES = (LEGACY_PACKET_SIZE, LEGACY_PACKET_RPM_SIZE, PACKET_SIZE)


def parse_packet(data: bytes) -> Optional[dict]:
    """Decode a 68-byte v1 packet or legacy 44/48-byte IMU telemetry packet."""
    size = len(data)
    erpm = None
    if size == LEGACY_PACKET_SIZE:
        values = struct.unpack(LEGACY_PACKET_FORMAT, data)
        version = 0
        motor_count = 0
        flags = 0
        timestamp_ms = values[0]
        imu_values = values[1:11]
        motor_ids = ()
        motor_erpm = ()
    elif size == LEGACY_PACKET_RPM_SIZE:
        values = struct.unpack(LEGACY_PACKET_RPM_FORMAT, data)
        version = 0
        motor_count = 0
        flags = 0
        timestamp_ms = values[0]
        imu_values = values[1:11]
        erpm = values[11]
        motor_ids = ()
        motor_erpm = ()
    elif size == PACKET_SIZE:
        values = struct.unpack(PACKET_FORMAT, data)
        version, motor_count, flags, timestamp_ms = values[:4]
        if version != 1 or motor_count > 4:
            return None
        imu_values = values[4:14]
        motor_ids = values[14:18]
        motor_erpm = values[18:22]
    else:
        return None

    motors = [
        {"id": controller_id, "erpm": motor_val}
        for controller_id, motor_val in zip(motor_ids, motor_erpm)
        if controller_id != 0xFF
    ]
    if len(motors) != motor_count:
        return None

    return {
        "protocol_version": version,
        "timestamp_ms": timestamp_ms,
        "status": {
            "imu_ok": bool(flags & 0x0001),
            "can_ok": bool(flags & 0x0002),
        },
        "quaternion": {
            "w": imu_values[0],
            "x": imu_values[1],
            "y": imu_values[2],
            "z": imu_values[3],
        },
        "gyroscope": {
            "x": imu_values[4],
            "y": imu_values[5],
            "z": imu_values[6],
        },
        "accelerometer": {
            "x": imu_values[7],
            "y": imu_values[8],
            "z": imu_values[9],
        },
        "motors": motors,
        "erpm": erpm,
    }
