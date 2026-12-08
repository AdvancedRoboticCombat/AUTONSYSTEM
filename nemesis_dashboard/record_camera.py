#!/usr/bin/env python3
"""Standalone GigE camera + IMU recorder.

Waits until a GigE camera is detected over Ethernet, applies the saved camera
settings (camera_settings.json, or defaults from camera_setup.py), immediately
starts recording H.264 .mp4 + frames.csv, automatically discovers the LoRa IMU
(direct USB serial /dev/ttyACM* or ROS 2 /nemesis/imu fallback) to record
imu.csv on the same wall clock, and writes synced_frames.csv + recording_meta.json
when finished.

Press q / Esc in the video window or Ctrl+C in the terminal to stop cleanly.
If Ethernet drops mid-recording, the current .mp4 and synced IMU logs are
finalized cleanly and the script goes back to waiting for the camera.

Usage:
    scripts/record_camera.sh                  auto folder under saved_camera_recordings/auto/
    scripts/record_camera.sh --out DIR        save to DIR/video.mp4, frames.csv, imu.csv, synced_frames.csv
    scripts/record_camera.sh --no-display     record headless (no OpenCV window)
    scripts/record_camera.sh --no-imu         record camera only (skip IMU discovery)
"""

from __future__ import annotations

import argparse
from datetime import datetime
import ipaddress
import json
import logging
import os
from pathlib import Path
import re
import signal
import subprocess
import sys
import time

import cv2

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parent / "scripts"))
from test_exports import queue_files
os.chdir(ROOT)

import camera_setup
from backend.imu_recorder import ImuRecorder
from backend.recorder import FrameRecorder

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger("nemesis.record_camera")

WINDOW_NAME = "Nemesis Camera Recorder (q to stop)"


def find_camera_ip() -> str | None:
    """Return the first GigE camera IPv4 address seen by arv-tool-0.8, or None."""
    try:
        result = subprocess.run(
            ["arv-tool-0.8"],
            capture_output=True,
            text=True,
            timeout=5,
        )
    except Exception:
        return None

    match = re.search(r"\((\d{1,3}(?:\.\d{1,3}){3})\)", result.stdout)
    if not match:
        return None
    try:
        return str(ipaddress.IPv4Address(match[1]))
    except ValueError:
        return None


def load_camera_config(ip: str) -> dict:
    """Load saved camera settings from camera_settings.json, with defaults."""
    config = {
        "CameraIP": ip,
        "Orientation": "Rotate 180",
    }
    for key, _, default, _, _, _, integer in camera_setup.CAMERA + camera_setup.SOFTWARE:
        config[key] = int(round(default)) if integer else float(default)

    settings_path = camera_setup.SETTINGS_FILE
    if settings_path.is_file():
        try:
            saved = json.loads(settings_path.read_text(encoding="utf-8"))
            if isinstance(saved, dict):
                for key in list(config.keys()):
                    if key in saved and key != "CameraIP":
                        config[key] = saved[key]
                log.info("Loaded saved camera settings from %s", settings_path.name)
        except Exception as exc:
            log.warning("Could not read %s (%s); using defaults", settings_path.name, exc)
    else:
        log.info("No %s yet; using default camera settings", settings_path.name)

    config["CameraIP"] = ip
    return config


def draw_hud(frame, elapsed_s: float, fps: float, out_path: str, imu_status: dict | None = None):
    """Draw a lightweight REC + IMU overlay on a display copy (never on recorded frames)."""
    disp = frame.copy()
    h, w = disp.shape[:2]
    # Scale display down to fit comfortably on screen if large
    max_w, max_h = 1280, 800
    scale = min(1.0, max_w / w, max_h / h)
    if scale < 1.0:
        disp = cv2.resize(disp, (int(w * scale), int(h * scale)), interpolation=cv2.INTER_AREA)

    mins, secs = divmod(int(elapsed_s), 60)
    label = f"REC  {mins:02d}:{secs:02d}  |  {fps:.1f} FPS  |  {w}x{h}  |  q / Ctrl+C to stop"
    cv2.rectangle(disp, (8, 8), (min(disp.shape[1] - 8, 720), 42), (0, 0, 0), -1)
    cv2.circle(disp, (24, 25), 7, (0, 0, 255), -1)
    cv2.putText(disp, label, (40, 31), cv2.FONT_HERSHEY_SIMPLEX, 0.58, (255, 255, 255), 2, cv2.LINE_AA)

    if imu_status is not None:
        if imu_status["live"]:
            yaw_txt = f"{imu_status['yaw_deg']:+.1f}deg" if imu_status["yaw_deg"] == imu_status["yaw_deg"] else "--"
            imu_lbl = (
                f"IMU: LIVE {imu_status['hz']:.1f} Hz ({imu_status['source']}) | "
                f"yaw={yaw_txt} gz={imu_status['gz']:+.2f} | pkts={imu_status['packets']}"
            )
            imu_col = (80, 255, 140)
        else:
            imu_lbl = f"IMU: SEARCHING ({imu_status['source']}) | pkts={imu_status['packets']}"
            imu_col = (80, 200, 255)
        cv2.rectangle(disp, (8, 46), (min(disp.shape[1] - 8, 720), 74), (0, 0, 0), -1)
        cv2.putText(disp, imu_lbl, (16, 65), cv2.FONT_HERSHEY_SIMPLEX, 0.52, imu_col, 1, cv2.LINE_AA)

    cv2.putText(disp, out_path, (12, disp.shape[0] - 12), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (200, 200, 200), 1, cv2.LINE_AA)
    return disp


def parse_args():
    parser = argparse.ArgumentParser(description="Wait for GigE camera, record .mp4 + synced IMU, and display live video.")
    parser.add_argument("--out", metavar="DIR", help="Output folder (default: saved_camera_recordings/auto/<timestamp>)")
    parser.add_argument("--scale", type=float, default=1.0, help="Recording scale (default: 1.0, full size)")
    parser.add_argument("--no-display", action="store_true", help="Record without opening a video window")
    parser.add_argument("--no-imu", action="store_true", help="Disable automatic IMU discovery and syncing")
    parser.add_argument("--imu-source", choices=("auto", "serial", "ros"), default="auto",
                        help="IMU source: auto (USB serial then ROS /nemesis/imu), serial, or ros (default: auto)")
    parser.add_argument("--imu-port", metavar="DEV", default=None, help="Explicit USB serial port for LoRa receiver")
    return parser.parse_args()


def main():
    args = parse_args()
    stop_requested = False

    def handle_sig(signum, frame):
        nonlocal stop_requested
        stop_requested = True

    signal.signal(signal.SIGINT, handle_sig)
    signal.signal(signal.SIGTERM, handle_sig)

    window_open = False
    try:
        while not stop_requested:
            log.info("Waiting for GigE camera over Ethernet...")
            ip = None
            while not stop_requested:
                ip = find_camera_ip()
                if ip:
                    break
                time.sleep(1.0)
            if stop_requested or not ip:
                break

            log.info("Camera detected at %s — applying settings...", ip)
            try:
                config = load_camera_config(ip)
                actual, _ = camera_setup.configure_camera(config, reset=True)
                # Persist applied settings so subsequent runs have them too
                try:
                    camera_setup.SETTINGS_FILE.write_text(
                        json.dumps(actual, indent=2) + "\n", encoding="utf-8"
                    )
                except OSError:
                    pass
                pipe = camera_setup.pipeline(actual)
            except Exception as exc:
                log.error("Failed to configure camera (%s); retrying in 2s...", exc)
                time.sleep(2.0)
                continue

            cap = cv2.VideoCapture(pipe, cv2.CAP_GSTREAMER)
            if not cap.isOpened():
                log.error("Could not open GStreamer pipeline; retrying in 2s...")
                time.sleep(2.0)
                continue

            if args.out:
                rec_dir = Path(args.out)
                if any((rec_dir / name).exists() for name in ("video.mp4", "frames.csv", "imu.csv")):
                    now = datetime.now()
                    segment = rec_dir / now.strftime("%Y%m%d_%H%M%S")
                    rec_dir = segment if not segment.exists() else rec_dir / now.strftime("%Y%m%d_%H%M%S_%f")
            else:
                rec_dir = ROOT / "saved_camera_recordings" / "auto" / datetime.now().strftime("%Y%m%d_%H%M%S")

            # Single shared monotonic clock anchor for both video frames and IMU packets
            # so NTP wall-clock adjustments can never desync frames.csv and imu.csv.
            t0_wall, t0_mono = time.time(), time.monotonic()
            recorder = FrameRecorder(str(rec_dir), scale=args.scale)
            imu_recorder = (
                None
                if args.no_imu
                else ImuRecorder(
                    rec_dir,
                    source=args.imu_source,
                    port=args.imu_port,
                    clock_anchor=(t0_wall, t0_mono),
                )
            )
            capture_fps = float(actual.get("AcquisitionFrameRate", 30.0))
            log.info(
                "Recording %dx%d @ %.1f FPS -> %s (IMU: %s)",
                actual["Width"], actual["Height"], capture_fps, rec_dir / "video.mp4",
                "disabled" if args.no_imu else f"auto-discover ({args.imu_source})",
            )

            if not args.no_display and not window_open:
                cv2.namedWindow(WINDOW_NAME, cv2.WINDOW_NORMAL)
                window_open = True

            t_start = time.perf_counter()
            last_frame_t = t_start
            fps_t = t_start
            fps_frames = 0
            measured_fps = 0.0
            last_display_t = 0.0

            try:
                while not stop_requested:
                    ok, frame = cap.read()
                    now = time.perf_counter()
                    if not ok or frame is None:
                        if now - last_frame_t > 3.0:
                            log.warning("Camera stream lost (>3s without frames); finalizing recording and waiting for reconnect...")
                            break
                        if window_open and (cv2.waitKey(5) & 0xFF) in (ord("q"), 27):
                            stop_requested = True
                        else:
                            time.sleep(0.005)
                        continue

                    t_grab = t0_wall + (time.monotonic() - t0_mono)
                    last_frame_t = now
                    recorder.add(frame, t_grab, capture_fps)

                    fps_frames += 1
                    if now - fps_t >= 1.0:
                        measured_fps = fps_frames / (now - fps_t)
                        fps_frames = 0
                        fps_t = now

                    # Throttle display refresh to ~30 Hz so imshow doesn't slow capture
                    if window_open and (now - last_display_t >= 1.0 / 30.0):
                        last_display_t = now
                        imu_st = imu_recorder.status_snapshot() if imu_recorder is not None else None
                        hud = draw_hud(frame, now - t_start, measured_fps, str(rec_dir / "video.mp4"), imu_status=imu_st)
                        cv2.imshow(WINDOW_NAME, hud)
                        key = cv2.waitKey(1) & 0xFF
                        if key in (ord("q"), 27):
                            stop_requested = True
                            break
                        if cv2.getWindowProperty(WINDOW_NAME, cv2.WND_PROP_VISIBLE) < 1:
                            stop_requested = True
                            break
            finally:
                cap.release()
                saved_files = recorder.close()
                try:
                    if imu_recorder is not None:
                        cam_meta = {
                            "width": int(actual["Width"]),
                            "height": int(actual["Height"]),
                            "fps": capture_fps,
                            "dropped_frames": recorder.dropped,
                            "orientation": actual.get("Orientation"),
                            "exposure_us": actual.get("ExposureTime"),
                        }
                        stats = imu_recorder.close(camera_meta=cam_meta)
                        log.info(
                            "Saved synced IMU -> %s (%d/%d frames synced [%.1f%%], %d IMU pkts @ %.1f Hz, median |dt|=%s ms)",
                            rec_dir / "synced_frames.csv",
                            stats["synced_frames"],
                            stats["video_frames"],
                            stats["sync_coverage_pct"],
                            stats["imu_packets_valid"],
                            stats["imu_hz"],
                            stats["median_abs_sync_dt_ms"],
                        )
                        saved_files.extend(rec_dir / name for name in (
                            "imu.csv", "synced_frames.csv", "recording_meta.json",
                        ) if (rec_dir / name).is_file())
                finally:
                    queue_files("camera", rec_dir, saved_files)
                log.info("Saved recording to %s", rec_dir / "video.mp4")

            if args.out and not stop_requested:
                # Avoid overwriting explicit --out on reconnect (handled above with timestamp subfolder)
                time.sleep(1.0)
    finally:
        if window_open:
            cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
