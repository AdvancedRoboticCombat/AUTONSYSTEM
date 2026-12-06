#!/usr/bin/env bash
# Standalone GigE camera + IMU recorder.
# Waits for the camera on Ethernet, applies saved settings (camera_settings.json),
# records H.264 .mp4 + frames.csv, automatically discovers the LoRa IMU (USB serial
# or ROS /nemesis/imu fallback) into imu.csv, and writes synced_frames.csv on stop.
#
#   scripts/record_camera.sh               auto folder under saved_camera_recordings/auto/
#   scripts/record_camera.sh --out DIR     save to DIR/video.mp4, frames.csv, imu.csv, synced_frames.csv
#   scripts/record_camera.sh --no-display  headless recording (no window)
#   scripts/record_camera.sh --no-imu      camera only (skip IMU discovery)
source "$(dirname -- "${BASH_SOURCE[0]}")/_common.sh"
cd nemesis_dashboard
exec python record_camera.py "$@"
