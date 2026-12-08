"""Dashboard: one run of the backend. Owns the settings, the threads, the
detector and the homography, and carries out what the page asks for."""

from __future__ import annotations

import json
import logging
import logging.handlers
import math
import os
import shutil
import signal
import tempfile
import sys
from pathlib import Path
import threading
from datetime import datetime
import time
from typing import Any, Dict, List, Optional, Tuple

import vision
from utils.homography import Homography

from . import derived, pipeline
from .config import LOCAL_HOSTS, LOG_DIR, WATCHDOG_TIMEOUT, Config, resolve
from .recorder import FrameRecorder
from .server import WebServer
from .state import DashboardState, FrameStore

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))
from test_exports import queue_files

log = logging.getLogger("nemesis")
audit = logging.getLogger("nemesis.audit")

STALE_VIDEO_S = 1.0  # no new frame for this long: the page's frame rates drop to 0


def _parse_image_size(value: Any) -> Optional[Tuple[int, int]]:
    """Parse a [width, height] pair into positive integer (w, h), or None."""
    if not isinstance(value, (list, tuple)) or len(value) != 2:
        return None
    try:
        w = float(value[0])
        h = float(value[1])
    except (TypeError, ValueError):
        return None
    if not (math.isfinite(w) and math.isfinite(h) and w > 0 and h > 0):
        return None
    return (int(round(w)), int(round(h)))


def _atomic_write_json(path: str, payload: Dict[str, Any]) -> None:
    """Write JSON to a temp file in the same directory and atomically replace path."""
    abs_path = os.path.abspath(path)
    parent = os.path.dirname(abs_path)
    os.makedirs(parent, exist_ok=True)
    tmp_path = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            dir=parent,
            prefix=f".{os.path.basename(abs_path)}.",
            suffix=".tmp",
            delete=False,
        ) as f:
            tmp_path = f.name
            json.dump(payload, f, indent=2)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp_path, abs_path)
        tmp_path = None
    finally:
        if tmp_path is not None and os.path.exists(tmp_path):
            try:
                os.remove(tmp_path)
            except OSError:
                pass


def _backup_arena_file(path: str) -> Optional[str]:
    """Copy an existing arena_homography.json to backups/arena_homography_<YYYYmmdd_HHMMSS>.json."""
    abs_path = os.path.abspath(path)
    if not os.path.isfile(abs_path):
        return None
    parent = os.path.dirname(abs_path)
    stem, ext = os.path.splitext(os.path.basename(abs_path))
    backups_dir = os.path.join(parent, "backups")
    os.makedirs(backups_dir, exist_ok=True)
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    backup_path = os.path.join(backups_dir, f"{stem}_{ts}{ext}")
    suffix = 1
    while os.path.exists(backup_path):
        backup_path = os.path.join(backups_dir, f"{stem}_{ts}_{suffix}{ext}")
        suffix += 1
    shutil.copy2(abs_path, backup_path)
    return backup_path


class NullRos:
    """Stands in for ros_bridge.RosBridge with --no-ros: positions go to the page only."""

    def publish_centroid(self, robot, cx, cy, coasting=False):
        pass

    def publish_flow_dyaw(self, dyaw_rad, omega_rps, dt_s, inliers):
        pass

    def publish_image(self, frame):
        pass

    def spin(self):
        """Waits for Ctrl-C (or SIGTERM)."""
        try:
            threading.Event().wait()
        except KeyboardInterrupt:
            pass

    def shutdown(self):
        pass


def setup_logging():
    """Terminal, plus logs/dashboard.log (kept: who switched OVERRIDE and when)."""
    root = logging.getLogger("nemesis")
    if root.handlers:
        return
    root.setLevel(logging.INFO)
    root.propagate = False
    console = logging.StreamHandler()
    console.setFormatter(logging.Formatter("%(asctime)s %(message)s", "%H:%M:%S"))
    root.addHandler(console)
    try:
        LOG_DIR.mkdir(parents=True, exist_ok=True)
        file = logging.handlers.RotatingFileHandler(
            LOG_DIR / "dashboard.log", maxBytes=5_000_000, backupCount=3, encoding="utf-8")
        file.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(name)s: %(message)s"))
        root.addHandler(file)
    except OSError as error:
        root.warning("Not writing %s: %s", LOG_DIR / "dashboard.log", error)


class Dashboard:
    def __init__(self, config: Config, detector=None):
        """detector: an already loaded detector (camera_setup.py hands over its
        own); None loads config.vision."""
        self.config = config
        self.stop = threading.Event()
        self.frames = FrameStore()
        self.state = DashboardState(override=config.start_manual)

        # Read by other threads without a lock: each is replaced whole, never mutated
        self.override = config.start_manual  # True = the driver has the robot
        self.swap = False                    # no-homography fallback swap flag
        self.tracker_epoch = 0               # incremented on fight-video start or arena remap
        self.swap_epoch = 0                  # incremented on swap_btn_pressed for tracker.swap_tracks()
        self.detector = detector
        self.keep_out: List[List[float]] = []  # [[x0, x1, y0, y1], ...] in arena feet
        self.arena_width_ft: float = float(config.arena_width_ft)
        self.arena_height_ft: float = float(config.arena_height_ft)
        self.arena_image_size: Optional[Tuple[int, int]] = None
        self.calibration_mode: bool = False
        self.frame_size: Optional[Tuple[int, int]] = None  # (width, height) of the frames vision sees
        self._last_mismatch_key: Optional[Tuple[Tuple[int, int], Tuple[int, int]]] = None
        # What the page's numbers are worked out from (derived.py)
        self.combat = derived.CombatTracker(config.arena_width_ft, config.arena_height_ft)
        self.robot = derived.RobotLink(WATCHDOG_TIMEOUT, config.weapon_pole_pairs, config.weapon_reduction,
                                       config.weapon_moi_kgm2)
        self.homography = self._new_homography()
        if config.default_clicked_points:
            self.homography.compute(config.default_clicked_points)
            if len(config.homog_dest) >= 4:
                xs = [float(p[0]) for p in config.homog_dest]
                ys = [float(p[1]) for p in config.homog_dest]
                if max(xs) - min(xs) > 0 and max(ys) - min(ys) > 0:
                    self.arena_width_ft = max(xs) - min(xs)
                    self.arena_height_ft = max(ys) - min(ys)
        else:
            self._load_saved_arena()

        self.state.update(
            "health",
            visionMethod=config.vision,
            homographyReady=self.homography.matrix is not None,
            homographyNeeded=len(config.homog_dest),
            homographyClicks=0,
            calibrationMode=False,
            rosConnected=False,
            fightVideoActive=False,
            swapActive=False,
            cameraActive=False,
            arenaWidthFt=round(self.arena_width_ft, 2),
            arenaHeightFt=round(self.arena_height_ft, 2),
            arenaImageSize=list(self.arena_image_size) if self.arena_image_size else None,
            frameSize=None,
            frameSizeMismatch=None,
            keepOut=[list(b) for b in self.keep_out],
            keepOutCount=len(self.keep_out),
        )

        self.fight_run = 0                   # 0 = live camera; +1 each time the fight video (re)starts

        self.recorder: Optional[FrameRecorder] = None
        self.server = WebServer(self)
        self.ros = NullRos()

        self._lock = threading.Lock()  # override, clicked points
        self._clicked_points: List[Tuple[float, float]] = []
        self._fight_lock = threading.Lock()  # one fight-video start at a time
        self._fight_thread: Optional[threading.Thread] = None
        self._threads: List[threading.Thread] = []
        self.refresh()  # every section exists before the first page connects

    # ---------- run ----------

    def run(self):
        """Runs until Ctrl-C."""
        cfg = self.config
        self._check_host()
        if cfg.record_dir:
            self.recorder = FrameRecorder(cfg.record_dir, cfg.record_scale)
        try:
            # The page first, so it shows "Link up" while the model loads
            self.server.start()
            shown = "localhost" if cfg.host in LOCAL_HOSTS else cfg.host
            log.info("✅ Dashboard: http://%s:%d", shown, cfg.port)

            if cfg.use_ros:
                from .ros_bridge import RosBridge  # rclpy only when ROS is wanted
                self.ros = RosBridge(self)
                self.state.update("health", rosConnected=True)
                self.server.push_state()
            else:
                signal.signal(signal.SIGTERM, signal.default_int_handler)
                log.info("ROS is off (--no-ros): positions go to the page only.")

            if cfg.start_with_fight_video:
                self._fight_lock.acquire()
                self._start_fight_video()
            else:
                if self.detector is None:
                    self.detector = self._load_detector()
                self._start(pipeline.capture_loop, "capture")
            log.info("✅ Vision method: %s", cfg.vision)

            self._start(pipeline.stream_loop, "stream")
            self._start(pipeline.vision_loop, "vision")
            self.ros.spin()
        except KeyboardInterrupt:
            pass
        finally:
            self.stop.set()
            try:
                # Let the threads finish their current frame before exiting.
                for thread in [*self._threads, self._fight_thread]:
                    if thread:
                        thread.join(timeout=2)
                self.ros.shutdown()
                self.server.stop()
            finally:
                if self.recorder:
                    saved_files = self.recorder.close()
                    queue_files("camera", cfg.record_dir, saved_files)

    def _check_host(self):
        cfg = self.config
        if cfg.host in LOCAL_HOSTS:
            return
        if not cfg.allow_hosts:
            raise SystemExit(
                f"--host {cfg.host} would put the dashboard, OVERRIDE button included, on the network, "
                "and it has no password. If that is really wanted, also give --allow-host NAME for each "
                "address the page will be opened under.")
        log.warning("⚠️ Listening on %s: anyone who can reach this computer as %s can press OVERRIDE.",
                    cfg.host, ", ".join(cfg.allow_hosts))

    def _start(self, loop_function, name: str):
        thread = threading.Thread(target=loop_function, args=(self,), name=name, daemon=True)
        thread.start()
        self._threads.append(thread)

    def _new_homography(self) -> Homography:
        """An empty floor mapping onto HOMOG_DEST."""
        cfg = self.config
        return Homography(cfg.homog_dest, cfg.homog_dest_3d, cfg.nemesis_center_height,
                          unit_ft=cfg.homog_unit_ft, origin=cfg.arena_origin)

    def refresh(self):
        """Brings the derived numbers of the page up to date (the web server calls
        this several times a second, whether or not anything arrives)."""
        now = time.perf_counter()
        authority, note = self.robot.authority(now, self.override, self.config.use_ros)
        self.state.update(authority=authority, authorityNote=note, floorMap=self.homography.matrix is not None,
                          **self.robot.snapshot(now),
                          **self.combat.snapshot(now, self.robot.heading(now)))
        # Frame rates are only reported while frames arrive: say 0 once they stop
        frame_age = self.frames.age(now)
        if frame_age is not None and frame_age > STALE_VIDEO_S and self.state.vision("captureFps"):
            self.state.update("vision", captureFps=0)
        vision_age = self.combat.vision_age(now)
        if vision_age is not None and vision_age > STALE_VIDEO_S:
            self.state.update("vision", fps=0, latencyMs=None, inferMs=None, nemConfidence=0, oppConfidence=0)

    def _load_detector(self):
        cfg = self.config
        options = {
            "model_path": resolve(cfg.vision_model_path),
            "mode": cfg.vision_mode,
            "conf": cfg.vision_conf,
        }
        if cfg.yolo_imgsz:
            options["imgsz"] = cfg.yolo_imgsz
        return vision.get_detector(cfg.vision, **options)

    # ---------- what the page asks for (called from the web server's thread) ----------

    def set_override(self, manual: bool, who: str):
        with self._lock:
            before = self.override
            self.override = manual
        self.state.update(override=manual)
        self.refresh()
        self.server.push_state()
        mode = "MANUAL (driver has the robot)" if manual else "AUTONOMOUS (policy has the robot)"
        if manual != before:
            audit.info("OVERRIDE -> %s, from %s", mode, who)
        else:
            audit.info("OVERRIDE pressed from %s, already %s", who, mode)

    def handle_action(self, key: str, who: str):
        if key == "swap_btn_pressed":
            with self._lock:
                self.swap = not self.swap
                self.swap_epoch += 1
                epoch = self.swap_epoch
                swap = self.swap
            self.combat.reset()  # the tracks changed owners
            self.state.update("health", swapActive=swap)
            self.server.push_state()
            audit.info("Swap tracks triggered (epoch=%d), from %s", epoch, who)
        elif key == "fight_video_btn_pressed":
            audit.info("Run fight video, from %s", who)
            self.start_fight_video()
        elif key == "clear_homog_clicks":
            with self._lock:
                self._clicked_points = []
            self.state.update("health", homographyClicks=0)
            self.server.push_state()
            audit.info("Cleared pending homography clicks, from %s", who)
        elif key == "reset_homog":
            cfg = self.config
            with self._lock:
                self._clicked_points = []
                self.tracker_epoch += 1
            self.arena_image_size = None
            self.homography = Homography(
                cfg.homog_dest, cfg.homog_dest_3d, cfg.nemesis_center_height, lens=self.homography.lens
            )
            self.state.update(
                "health",
                homographyReady=False,
                homographyClicks=0,
                arenaImageSize=None,
                frameSizeMismatch=None,
            )
            self._last_mismatch_key = None
            self.server.push_state()
            audit.info("Reset homography calibration, from %s", who)

    def set_calibration_mode(self, active: bool, who: str = ""):
        """Toggle explicit Map Arena / homography calibration mode."""
        with self._lock:
            self.calibration_mode = bool(active)
            if not self.calibration_mode:
                self._clicked_points = []
            click_count = len(self._clicked_points)
        self.state.update("health", calibrationMode=self.calibration_mode, homographyClicks=click_count)
        self.server.push_state()
        audit.info("Calibration mode -> %s, from %s", "ON" if self.calibration_mode else "OFF", who or "local")

    def update_frame_size(self, width: int, height: int):
        """Record the active camera/video frame size and warn if it mismatches arena_homography.json."""
        size = _parse_image_size((width, height))
        if size is None:
            return
        self.frame_size = size
        self._check_frame_size_mismatch()

    def _check_frame_size_mismatch(self):
        expected = self.arena_image_size
        actual = self.frame_size
        has_homog = self.homography.matrix is not None

        if has_homog and expected is not None and actual is not None and actual != expected:
            mismatch = {
                "expected": [expected[0], expected[1]],
                "actual": [actual[0], actual[1]],
                "message": (
                    f"Live frame {actual[0]}x{actual[1]} != homography image_size "
                    f"{expected[0]}x{expected[1]} — remap arena or fix camera ROI"
                ),
            }
            key = (expected, actual)
            if self._last_mismatch_key != key:
                self._last_mismatch_key = key
                log.warning(
                    "⚠️ Frame-size mismatch: live frame is %dx%d but arena_homography.json "
                    "was calibrated for %dx%d — remap arena or fix camera ROI!",
                    actual[0],
                    actual[1],
                    expected[0],
                    expected[1],
                )
            self.state.update(
                "health",
                arenaImageSize=[expected[0], expected[1]],
                frameSize=[actual[0], actual[1]],
                frameSizeMismatch=mismatch,
            )
            self.server.push_state()
        else:
            if self._last_mismatch_key is not None:
                self._last_mismatch_key = None
                log.info("✅ Arena homography frame-size mismatch cleared.")
            self.state.update(
                "health",
                arenaImageSize=[expected[0], expected[1]] if expected is not None else None,
                frameSize=[actual[0], actual[1]] if actual is not None else None,
                frameSizeMismatch=None,
            )
            self.server.push_state()

    def canvas_click(self, x: float, y: float):
        """A click on the live feed, in camera pixels: accepted ONLY in explicit calibration mode."""
        if not self.calibration_mode:
            log.warning(
                "⚠️ Canvas click ignored outside Map Arena / calibration mode: (%.0f, %.0f)",
                x,
                y,
            )
            return
        cfg = self.config
        needed = len(cfg.homog_dest)
        if needed < 4:
            log.warning("⚠️ Canvas click ignored: fill in HOMOG_DEST (arena points) in backend/config.py first.")
            return
        size = self.frame_size
        if size is None or not (0 <= x <= size[0] and 0 <= y <= size[1]):
            log.warning("Canvas click outside the camera frame ignored: (%.0f, %.0f)", x, y)
            return
        with self._lock:
            self._clicked_points.append((x, y))
            click_count = len(self._clicked_points)
            log.info("📍 Canvas clicks (%d/%d): %s", click_count, needed, self._clicked_points)
            if click_count < needed:
                self.state.update("health", homographyClicks=click_count)
                self.server.push_state()
                return
            points = self._clicked_points[:needed]
            self._clicked_points = []  # reset for next calibration
        # A new object, swapped in whole: the vision loop never sees half an update
        homography = Homography(
            cfg.homog_dest, cfg.homog_dest_3d, cfg.nemesis_center_height,
            lens=self.homography.lens, unit_ft=cfg.homog_unit_ft, origin=cfg.arena_origin,
        )
        homography.compute(points)
        if homography.matrix is not None:
            self.homography = homography
            with self._lock:
                self.tracker_epoch += 1
            xs = [float(p[0]) for p in cfg.homog_dest]
            ys = [float(p[1]) for p in cfg.homog_dest]
            w_ft = max(xs) - min(xs)
            h_ft = max(ys) - min(ys)
            if w_ft > 0 and h_ft > 0:
                self.arena_width_ft = w_ft
                self.arena_height_ft = h_ft
            self._save_arena(w_ft, h_ft, list(cfg.homog_dest), points, lens=homography.lens)
            self.state.update(
                "health",
                homographyReady=True,
                homographyClicks=0,
                arenaWidthFt=round(self.arena_width_ft, 2),
                arenaHeightFt=round(self.arena_height_ft, 2),
            )
            self._check_frame_size_mismatch()
        else:
            log.warning("No homography from those points; keeping the previous one.")
            self.state.update("health", homographyClicks=0)
        self.server.push_state()

    def set_arena(self, width_ft: float, height_ft: float, points: List[Tuple[float, float]], sync_sim2real: bool = True):
        """Set a 4-corner rectangular arena homography from clicked camera pixels."""
        cfg = self.config
        if width_ft <= 0 or height_ft <= 0 or len(points) != 4:
            log.warning("Invalid set-arena request: width=%.2f height=%.2f points=%d", width_ft, height_ft, len(points))
            return
        arena_pts = [
            (0.0, 0.0),
            (float(width_ft), 0.0),
            (float(width_ft), float(height_ft)),
            (0.0, float(height_ft)),
        ]
        homography = Homography(arena_pts, cfg.homog_dest_3d, cfg.nemesis_center_height, lens=self.homography.lens)
        homography.compute(points)
        if homography.matrix is None:
            log.warning("Could not compute homography from those 4 corners; keeping the previous one.")
            return
        self.homography = homography
        self.arena_width_ft = float(width_ft)
        self.arena_height_ft = float(height_ft)
        with self._lock:
            self._clicked_points = []
            self.tracker_epoch += 1
        self._save_arena(width_ft, height_ft, arena_pts, points, sync_sim2real=sync_sim2real, lens=homography.lens)
        self.state.update(
            "health",
            homographyReady=True,
            homographyClicks=0,
            arenaWidthFt=round(self.arena_width_ft, 2),
            arenaHeightFt=round(self.arena_height_ft, 2),
        )
        self._check_frame_size_mismatch()
        self.server.push_state()
        log.info("✅ Arena homography updated: %.1f x %.1f ft from %s", width_ft, height_ft, points)

    def set_keep_out(self, boxes: List[List[float]]):
        """Save painted wall / keep-out rectangles [[x0, x1, y0, y1], ...] to arena JSON,
        saw_policy.yaml (SafetyShield), and SIM2REAL/settings.yaml."""
        cleaned: List[List[float]] = []
        for b in boxes:
            if len(b) != 4:
                continue
            vals = [float(v) for v in b]
            if not all(math.isfinite(v) for v in vals):
                continue
            x0, x1, y0, y1 = vals
            x0, x1 = min(x0, x1), max(x0, x1)
            y0, y1 = min(y0, y1), max(y0, y1)
            if x1 - x0 > 1e-3 and y1 - y0 > 1e-3:
                cleaned.append([round(x0, 2), round(x1, 2), round(y0, 2), round(y1, 2)])
        self.keep_out = cleaned
        self._persist_keep_out(cleaned)
        self.state.update(
            "health",
            keepOut=[list(b) for b in cleaned],
            keepOutCount=len(cleaned),
        )
        self.server.push_state()
        log.info("🧱 Updated keep-out walls: %d box(es)", len(cleaned))

    def _persist_keep_out(self, boxes: List[List[float]]):
        import re

        # 1. Update arena_homography.json (preserve existing homography fields)
        arena_path = resolve(self.config.arena_homography_path)
        payload = {}
        if os.path.exists(arena_path):
            try:
                with open(arena_path) as f:
                    payload = json.load(f)
            except Exception:
                payload = {}
        payload["keep_out"] = boxes
        if _parse_image_size(payload.get("image_size")) is None:
            img_size = self._resolve_save_image_size(payload)
            if img_size is not None:
                payload["image_size"] = img_size
        try:
            _atomic_write_json(arena_path, payload)
        except Exception:
            log.exception("Failed to save keep_out to %s", arena_path)

        # 2. Sync nemesis_policy_engine/config/saw_policy.yaml (["x0,x1,y0,y1", ...] for ROS 2 params)
        repo_root = os.path.normpath(resolve(".."))
        policy_yaml = os.path.join(repo_root, "nemesis_policy_engine", "config", "saw_policy.yaml")
        if os.path.isfile(policy_yaml):
            try:
                with open(policy_yaml) as f:
                    text = f.read()
                if boxes:
                    items = ", ".join(f'"{b[0]:g},{b[1]:g},{b[2]:g},{b[3]:g}"' for b in boxes)
                    replacement = f"keep_out: [{items}]"
                else:
                    replacement = "keep_out: []"
                new_text, n = re.subn(r"^(\s*)keep_out:.*$", rf"\1{replacement}", text, count=1, flags=re.M)
                if n:
                    with open(policy_yaml, "w") as f:
                        f.write(new_text)
                    log.info("🧱 Synced saw_policy.yaml keep_out (%d boxes)", len(boxes))
            except Exception:
                log.exception("Failed to sync keep_out to %s", policy_yaml)

        # 3. Sync SIM2REAL/settings.yaml (expects [x0, y0, x1, y1])
        sim2real_cfg = os.path.join(repo_root, "SIM2REAL", "settings.yaml")
        if os.path.isfile(sim2real_cfg):
            try:
                with open(sim2real_cfg) as f:
                    text = f.read()
                if boxes:
                    items = ", ".join(f"[{b[0]:g}, {b[2]:g}, {b[1]:g}, {b[3]:g}]" for b in boxes)
                    replacement = f"keep_out: [{items}]"
                else:
                    replacement = "keep_out: []"
                new_text, n = re.subn(r"^keep_out:.*$", replacement, text, count=1, flags=re.M)
                if n:
                    with open(sim2real_cfg, "w") as f:
                        f.write(new_text)
                    log.info("🧱 Synced SIM2REAL/settings.yaml keep_out (%d boxes)", len(boxes))
            except Exception:
                log.exception("Failed to sync keep_out to %s", sim2real_cfg)

    def _load_saved_arena(self):
        path = resolve(self.config.arena_homography_path)
        if not os.path.exists(path):
            return
        try:
            with open(path) as f:
                data = json.load(f)
            if isinstance(data.get("keep_out"), list):
                cleaned = []
                for b in data["keep_out"]:
                    if isinstance(b, (list, tuple)) and len(b) == 4:
                        vals = [float(v) for v in b]
                        if all(math.isfinite(v) for v in vals):
                            cleaned.append(vals)
                self.keep_out = cleaned
            w_ft = data.get("width_ft")
            h_ft = data.get("height_ft")
            if isinstance(w_ft, (int, float)) and math.isfinite(w_ft) and float(w_ft) > 0:
                self.arena_width_ft = float(w_ft)
            if isinstance(h_ft, (int, float)) and math.isfinite(h_ft) and float(h_ft) > 0:
                self.arena_height_ft = float(h_ft)
            arena_pts = [tuple(p) for p in data["arena_points_ft"]]
            pixel_pts = [tuple(p) for p in data["pixel_points"]]
            lens = data.get("lens")
            self.arena_image_size = _parse_image_size(data.get("image_size"))
            if len(arena_pts) >= 4 and len(arena_pts) == len(pixel_pts):
                homography = Homography(arena_pts, self.config.homog_dest_3d, self.config.nemesis_center_height, lens=lens)
                homography.compute(pixel_pts)
                if homography.matrix is not None:
                    # Calibration landmarks may be interior floor squares (e.g. 16..36 ft);
                    # geofencing & wall clamping must cover the full arena (0..width_ft, 0..height_ft).
                    homography.arena_bounds = (0.0, 0.0, self.arena_width_ft, self.arena_height_ft)
                    self.homography = homography
                    log.info("📐 Loaded saved arena homography from %s (%.1f x %.1f ft%s%s)",
                             path, self.arena_width_ft, self.arena_height_ft,
                             f", {self.arena_image_size[0]}x{self.arena_image_size[1]} px" if self.arena_image_size else "",
                             f", lens k1={lens['k1']:.3f}" if lens else "")
        except Exception:
            log.exception("Failed to load saved arena homography from %s", path)

    def _resolve_save_image_size(self, existing_payload: Optional[Dict[str, Any]] = None) -> Optional[List[int]]:
        """Determine [width, height] to record in arena_homography.json:
        live camera frame -> loaded arena_image_size -> existing JSON -> camera_settings.json."""
        if self.frame_size is not None:
            parsed = _parse_image_size(self.frame_size)
            if parsed is not None:
                return [parsed[0], parsed[1]]
        if self.arena_image_size is not None:
            parsed = _parse_image_size(self.arena_image_size)
            if parsed is not None:
                return [parsed[0], parsed[1]]
        if isinstance(existing_payload, dict):
            parsed = _parse_image_size(existing_payload.get("image_size"))
            if parsed is not None:
                return [parsed[0], parsed[1]]
        cam_settings_path = resolve("camera_settings.json")
        if os.path.isfile(cam_settings_path):
            try:
                with open(cam_settings_path, encoding="utf-8") as f:
                    cam_cfg = json.load(f)
                if isinstance(cam_cfg, dict):
                    parsed = _parse_image_size((cam_cfg.get("Width"), cam_cfg.get("Height")))
                    if parsed is not None:
                        return [parsed[0], parsed[1]]
            except Exception:
                pass
        return None

    def _save_arena(self, width_ft: float, height_ft: float, arena_pts, pixel_pts, sync_sim2real: bool = False, lens=None):
        path = resolve(self.config.arena_homography_path)
        existing_payload: Dict[str, Any] = {}
        if os.path.isfile(path):
            try:
                with open(path, encoding="utf-8") as f:
                    loaded = json.load(f)
                if isinstance(loaded, dict):
                    existing_payload = loaded
            except Exception:
                existing_payload = {}

        image_size = self._resolve_save_image_size(existing_payload)
        payload: Dict[str, Any] = {
            "width_ft": float(width_ft),
            "height_ft": float(height_ft),
        }
        if image_size is not None:
            payload["image_size"] = image_size
            self.arena_image_size = (image_size[0], image_size[1])
        payload["arena_points_ft"] = [[float(x), float(y)] for x, y in arena_pts]
        payload["pixel_points"] = [[float(x), float(y)] for x, y in pixel_pts]
        if lens:
            payload["lens"] = lens
        if self.keep_out:
            payload["keep_out"] = self.keep_out
        try:
            backup_path = _backup_arena_file(path)
            if backup_path is not None:
                log.info("💾 Backed up arena homography -> %s", backup_path)
            _atomic_write_json(path, payload)
        except Exception:
            log.exception("Failed to save arena homography to %s", path)

        if sync_sim2real:
            sim2real_cfg = os.path.normpath(os.path.join(resolve(".."), "SIM2REAL", "settings.yaml"))
            if os.path.isfile(sim2real_cfg):
                try:
                    import re
                    with open(sim2real_cfg) as f:
                        text = f.read()
                    arena_val = "battlebox" if (abs(width_ft - 48.0) < 1e-3 and abs(height_ft - 48.0) < 1e-3) else f"[{width_ft:g}, {height_ft:g}]"
                    new_text, n = re.subn(r"^arena:.*$", f"arena: {arena_val}", text, count=1, flags=re.M)
                    if n:
                        with open(sim2real_cfg, "w") as f:
                            f.write(new_text)
                        log.info("📐 Synced SIM2REAL/settings.yaml arena: %s", arena_val)
                except Exception:
                    log.exception("Failed to sync SIM2REAL/settings.yaml")

    # ---------- fight video ----------

    def start_fight_video(self):
        """Play the fight video through the fight model instead of the camera.
        Calling it again restarts the video from its first frame. Loading the
        model takes seconds, so this happens in a thread of its own."""
        if not self._fight_lock.acquire(blocking=False):
            log.info("The fight video is already starting.")
            return
        threading.Thread(target=self._start_fight_video, name="fight-start", daemon=True).start()

    def _start_fight_video(self):
        """Holds _fight_lock on entry; releases it."""
        cfg = self.config
        try:
            # The two-class fight model for YOLO; another method ("none" in the
            # smoke test) runs as it is
            if self.fight_run == 0 and cfg.vision == "yolo":
                self.detector = vision.get_detector(
                    "yolo", model_path=resolve(cfg.fight_model_path), mode=cfg.vision_mode,
                    imgsz=cfg.fight_model_imgsz, conf=cfg.vision_conf,
                    use_tensorrt=cfg.yolo_use_tensorrt)
            elif self.detector is None:
                self.detector = self._load_detector()
            path = resolve(cfg.fight_homography_path)
            if os.path.exists(path):
                with open(path) as f:
                    points = json.load(f)
                w_ft = points.get("width_ft", 48.0)
                h_ft = points.get("height_ft", 48.0)
                if isinstance(w_ft, (int, float)) and math.isfinite(w_ft) and float(w_ft) > 0:
                    self.arena_width_ft = float(w_ft)
                if isinstance(h_ft, (int, float)) and math.isfinite(h_ft) and float(h_ft) > 0:
                    self.arena_height_ft = float(h_ft)
                homography = Homography(
                    points["arena_points_ft"], cfg.homog_dest_3d, cfg.nemesis_center_height,
                    lens=points.get("lens"),
                )
                homography.compute(points["pixel_points"])
                if homography.matrix is not None:
                    homography.arena_bounds = (0.0, 0.0, self.arena_width_ft, self.arena_height_ft)
                self.homography = homography
                self.keep_out = []
                self.arena_image_size = _parse_image_size(points.get("image_size"))
            else:
                self.homography = Homography([], cfg.homog_dest_3d, cfg.nemesis_center_height)
                self.keep_out = []
                self.arena_image_size = None
                log.info("No %s: playing the fight video without arena positions.", path)
            self.combat.reset()
            self.fight_run += 1
            with self._lock:
                self.tracker_epoch += 1
            self.state.update(
                "health",
                fightVideoActive=True,
                homographyReady=self.homography.matrix is not None,
                homographyClicks=0,
                arenaWidthFt=round(self.arena_width_ft, 2),
                arenaHeightFt=round(self.arena_height_ft, 2),
            )
            self._check_frame_size_mismatch()
            self.server.push_state()
            thread = threading.Thread(target=pipeline.fight_video_loop, args=(self, self.fight_run),
                                      name="fight-video", daemon=True)
            self._fight_thread = thread
            thread.start()
        except Exception:
            log.exception("❌ Could not start the fight video")
        finally:
            self._fight_lock.release()


def run(config: Config, detector=None):
    setup_logging()
    Dashboard(config, detector).run()
