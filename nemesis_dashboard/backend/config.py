"""Settings of the dashboard backend.

The constants are the defaults; edit them here. Config carries one run's
values: main.py fills it from the command line and camera_setup.py from its
window. Nothing heavy is imported here, so scripts can read these cheaply.
"""

from __future__ import annotations

import ipaddress
import json
import os
import re
import subprocess
from dataclasses import dataclass, field
from pathlib import Path
from typing import List, Optional, Sequence, Tuple

DASHBOARD_DIR = Path(__file__).resolve().parent.parent  # nemesis_dashboard/
DIST_DIR = DASHBOARD_DIR / "dist"                       # the built page (npm run build)
LOG_DIR = Path(os.environ.get("NEMESIS_LOG_DIR") or DASHBOARD_DIR.parent / "logs")
CAMERA_SETTINGS_PATH = DASHBOARD_DIR / "camera_settings.json"

_ORIENTATION_TO_VIDEOFLIP = {
    "Normal": "none",
    "Rotate 180": "rotate-180",
    "Mirror left-right": "horizontal-flip",
    "Flip upside down": "vertical-flip",
}

# =========================
# Camera and vision
# =========================
CAPTURE_FPS = 120  # camera-dependent; should MATCH OR EXCEED target VISION_FPS
VISION_FPS = 115   # detector FPS; BEST EFFORT; SHOULD NOT EXCEED CAPTURE_FPS!!! (0 = unlimited)

VIDEO_SOURCE = (
    "aravissrc camera-name=\"169.254.211.45\" ! "
    "video/x-bayer,format=rggb ! "
    "bayer2rgb ! videoconvert ! "
    "videoflip method=rotate-180 ! "
    "video/x-raw,format=RGBA ! glupload ! "
    "glcolorconvert ! gldownload ! "
    "video/x-raw,format=BGR ! "
    "appsink max-buffers=1 drop=true sync=false"
)

_PIXEL_FORMAT_GSTREAMER = {
    "Mono8": "video/x-raw,format=GRAY8 ! ",
    "BayerRG8": "video/x-bayer,format=rggb ! bayer2rgb ! ",
    "BayerBG8": "video/x-bayer,format=bggr ! bayer2rgb ! ",
    "BayerGR8": "video/x-bayer,format=grbg ! bayer2rgb ! ",
    "BayerGB8": "video/x-bayer,format=gbrg ! bayer2rgb ! ",
    "RGB8": "video/x-raw,format=RGB ! ",
    "BGR8": "video/x-raw,format=BGR ! ",
}


def _saved_videoflip_method(default: str = "rotate-180") -> str:
    """Return GStreamer videoflip method from camera_settings.json (default rotate-180)."""
    try:
        if CAMERA_SETTINGS_PATH.is_file():
            cfg = json.loads(CAMERA_SETTINGS_PATH.read_text(encoding="utf-8"))
            orient = cfg.get("Orientation")
            if orient in _ORIENTATION_TO_VIDEOFLIP:
                return _ORIENTATION_TO_VIDEOFLIP[orient]
    except Exception:
        pass
    return default


def detect_video_source(fallback: str = VIDEO_SOURCE, orientation: Optional[str] = None) -> str:
    """Build a GStreamer pipeline for the connected GigE camera (IP + pixel format + orientation)."""
    try:
        found = subprocess.run(
            ["arv-tool-0.8"], capture_output=True, text=True, timeout=5
        )
    except Exception:
        return fallback

    match = re.search(r"\((\d{1,3}(?:\.\d{1,3}){3})\)", found.stdout)
    if not match:
        return fallback
    try:
        ip = str(ipaddress.IPv4Address(match[1]))
    except ValueError:
        return fallback

    pixel_format = "BayerRG8"
    try:
        fmt = subprocess.run(
            ["arv-tool-0.8", "--address", ip, "control", "PixelFormat"],
            capture_output=True,
            text=True,
            timeout=5,
        )
        m = re.search(r"^\s*PixelFormat\s*=\s*(\S+)", fmt.stdout, re.M)
        if m and m[1] in _PIXEL_FORMAT_GSTREAMER:
            pixel_format = m[1]
    except Exception:
        pass

    flip_method = (
        _ORIENTATION_TO_VIDEOFLIP.get(orientation, orientation)
        if orientation
        else _saved_videoflip_method(default="rotate-180")
    )
    flip_stage = f"videoflip method={flip_method} ! " if flip_method and flip_method != "none" else ""

    caps_and_convert = _PIXEL_FORMAT_GSTREAMER[pixel_format]
    return (
        f'aravissrc camera-name="{ip}" ! '
        "queue max-size-buffers=1 leaky=downstream ! "
        f"{caps_and_convert}videoconvert n-threads=4 ! "
        f"{flip_stage}"
        "video/x-raw,format=BGR ! "
        "appsink max-buffers=1 drop=true sync=false"
    )

# Detector config (passed to the selected vision method via vision.get_detector).
# Two classes (robot, nemesis), so Nemesis is told from the opponent by class, not by position.
# It is ZACVISIONQUEST's all_fixes run, trained at 1280 px. The old one-class models
# (MediumBest.pt, MAYBEGRAYWORKS.pt, 640 px) are still in YOLO_models/.
VISION_MODEL_PATH = "YOLO_models/all_fixes_1280.pt"
VISION_MODEL_IMGSZ = 1280  # the size the model was trained at
VISION_MODE = "seg"  # "seg" (mask polygons) or "box"
VISION_CONF = float(os.environ.get("NEMESIS_YOLO_CONF", "0.50"))  # detection confidence threshold for both robots
# Auto-load sibling TensorRT .engine when present and fresh (override with NEMESIS_TENSORRT=0)
YOLO_USE_TENSORRT = os.environ.get("NEMESIS_TENSORRT", "1").strip().lower() not in ("0", "false", "no")

# =========================
# Stream to the browser (independent of capture and vision)
# =========================
STREAM_FPS = 30      # most frames per second sent to the page
STREAM_WIDTH = 1280  # frames wider than this are shrunk before JPEG encoding; 0 = camera size
JPEG_QUALITY = 40

# =========================
# Fight-video mode (--fight-video, or the dashboard's "Run fight video" button):
# a recorded fight is played through the detector instead of the camera.
# =========================
FIGHT_VIDEO_PATH = "/home/arc-lab-pc/battle_gamma08_fight.mp4"
FIGHT_MODEL_PATH = "../ZACVISIONQUEST/runs/sweep/yolo26m-seg_1280_all_fixes/weights/chosen.pt"  # classes: robot, nemesis
FIGHT_MODEL_IMGSZ = 1280
# Arena points for that video: {"pixel_points": [[x, y], ...], "arena_points_ft": [[x, y], ...]}
FIGHT_HOMOGRAPHY_PATH = "fight_video_homography.json"

# =========================
# Homography (pixel <-> arena coordinates)
# Default 4 corners of a 48x48 ft BattleBox (counter-clockwise from (0, 0));
# click "Map Arena" on the dashboard to set custom corners and dimensions.
# =========================
ARENA_HOMOGRAPHY_PATH = "arena_homography.json"
DEFAULT_CLICKED_POINTS: List[Tuple[float, float]] = []  # pixel-space points seeding the default homography
HOMOG_DEST: List[Tuple[float, float]] = [(0.0, 0.0), (48.0, 0.0), (48.0, 48.0), (0.0, 48.0)]
HOMOG_DEST3D: List[Tuple[float, float]] = []            # arena-space destination points (3D pose)
NEMESIS_CENTER_HEIGHT = 1.0  # TODO

# =========================
# Arena and weapon, for the numbers derived on the page (backend/derived.py).
# Distance, speeds and wall clearance are worked out from HOMOG_DEST positions,
# so these must say what HOMOG_DEST is entered in (see the repository README and
# nemesis_policy_engine/config/saw_policy.yaml: units, origin, test floor size).
# =========================
ARENA_WIDTH_FT = 48.0   # along arena x
ARENA_HEIGHT_FT = 48.0  # along arena y
HOMOG_UNIT_FT = 1.0     # feet per unit of HOMOG_DEST (0.3048 if it is in metres)
ARENA_ORIGIN = "corner" # where HOMOG_DEST's (0, 0) is: "corner" or "center"
WEAPON_MOI_KGM2 = 0.0990301366  # moment of inertia of the spinning weapon
WEAPON_POLE_PAIRS = 7   # ERPM / this = motor RPM (assumed in transmitter.ino) TODO: confirm
WEAPON_REDUCTION = 1.0  # motor turns per weapon turn TODO: measure

# =========================
# ROS and status
# =========================
FRAME_ID = "image"
WATCHDOG_TIMEOUT = 3.0    # TODO: tune this timeout amount
OVERRIDE_PUBLISH_HZ = 20  # rate of /nemesis/override (manual/auto switch)
STATUS_PRINT_S = 5.0      # seconds between FPS / latency lines in the terminal

# =========================
# Web server
# =========================
HOST = "127.0.0.1"  # this computer only: the page carries the manual/auto switch
PORT = 8080
LOCAL_HOSTS = ("localhost", "127.0.0.1", "::1")


def resolve(path: str) -> str:
    """A path from this file, made absolute: relative ones start at nemesis_dashboard/."""
    return str(path if os.path.isabs(path) else DASHBOARD_DIR / path)


@dataclass
class Config:
    """The values of one run."""

    # Vision
    vision: str = "yolo"                         # vision method (see vision.VISION_METHODS)
    video_source: Optional[str] = VIDEO_SOURCE   # GStreamer pipeline; None = no camera
    capture_fps: float = CAPTURE_FPS
    vision_fps: float = VISION_FPS
    vision_model_path: str = VISION_MODEL_PATH
    vision_mode: str = VISION_MODE
    vision_conf: float = VISION_CONF
    yolo_imgsz: Optional[int] = VISION_MODEL_IMGSZ  # None = the detector's default
    yolo_use_tensorrt: bool = field(default_factory=lambda: YOLO_USE_TENSORRT)

    # Stream
    stream_fps: float = STREAM_FPS
    stream_width: int = STREAM_WIDTH
    jpeg_quality: int = JPEG_QUALITY

    # Fight video
    start_with_fight_video: bool = False
    fight_video_path: str = FIGHT_VIDEO_PATH
    fight_model_path: str = FIGHT_MODEL_PATH
    fight_model_imgsz: int = FIGHT_MODEL_IMGSZ
    fight_homography_path: str = FIGHT_HOMOGRAPHY_PATH

    # Recording
    record_dir: Optional[str] = None
    record_scale: float = 1.0

    # Web server
    host: str = HOST
    port: int = PORT
    allow_hosts: Tuple[str, ...] = ()            # extra host names the page may be opened under

    # Arena and weapon (backend/derived.py)
    arena_width_ft: float = ARENA_WIDTH_FT
    arena_height_ft: float = ARENA_HEIGHT_FT
    homog_unit_ft: float = HOMOG_UNIT_FT
    arena_origin: str = ARENA_ORIGIN
    weapon_moi_kgm2: float = WEAPON_MOI_KGM2
    weapon_pole_pairs: float = WEAPON_POLE_PAIRS
    weapon_reduction: float = WEAPON_REDUCTION

    # ROS; start_manual True = the driver has the robot until OVERRIDE is pressed
    # Always defaults to MANUAL (True); only NEMESIS_START_MANUAL=0 opts out (e.g. smoke tests)
    use_ros: bool = True
    start_manual: bool = field(default_factory=lambda: os.environ.get("NEMESIS_START_MANUAL", "1") != "0")

    # Homography
    arena_homography_path: str = ARENA_HOMOGRAPHY_PATH
    homog_dest: Sequence = field(default_factory=lambda: list(HOMOG_DEST))
    homog_dest_3d: Sequence = field(default_factory=lambda: list(HOMOG_DEST3D))
    default_clicked_points: Sequence = field(default_factory=lambda: list(DEFAULT_CLICKED_POINTS))
    nemesis_center_height: float = NEMESIS_CENTER_HEIGHT

    def allowed_hosts(self) -> frozenset:
        """Host names a request may be addressed to (see server.py)."""
        return frozenset(name.lower() for name in (*LOCAL_HOSTS, *self.allow_hosts))
