"""The loops, one thread each:

    capture_loop      GigE camera (GStreamer) -> newest frame (with auto-reconnect)
    fight_video_loop  recorded fight -> newest frame, instead of the camera
    vision_loop       newest frame -> detector -> homography -> tracker -> ROS, page
    stream_loop       newest frame -> JPEG -> page, only when the page asks

Every loop takes the Dashboard (app.py) and ends when app.stop is set.
"""

from __future__ import annotations

import logging
import math
import time
from typing import TYPE_CHECKING, Any, Dict, Optional, Sequence, Tuple

import cv2
import numpy as np

from utils.geometry import adjust_center
from vision.base import Detection, suppress_nemesis_overlaps
from vision.flow_yaw import MaskOpticalFlowYaw

from . import derived
from .config import STATUS_PRINT_S
from .tracker import DualTracker, TrackDetection

if TYPE_CHECKING:
    from .app import Dashboard

log = logging.getLogger("nemesis.pipeline")

WAIT_S = 0.25                    # longest a loop sleeps before it looks at app.stop again
ARENA_GEOFENCE_MARGIN_FT = 1.5   # feet outside calibrated arena bounds still accepted
CAMERA_STALL_S = 1.5             # seconds without a valid frame before releasing & reopening camera
CAMERA_MAX_CONSEC_FAILS = 300    # consecutive failed cap.read() calls before reconnect (~1.5s at 5ms sleep)
CAMERA_BACKOFF_INIT_S = 0.5      # initial camera reconnect backoff (s)
CAMERA_BACKOFF_MAX_S = 2.0       # maximum exponential camera reconnect backoff (s)


def _extract_arena_bounds(homography: Any) -> Optional[Tuple[float, float, float, float]]:
    """Derive ``(min_x, max_x, min_y, max_y)`` arena bounds for ``DualTracker``.

    Note: ``utils.homography.Homography.arena_bounds`` stores
    ``(min_x, min_y, max_x, max_y)``; this helper converts it cleanly into
    ``(min_x, max_x, min_y, max_y)`` expected by ``RobotTrack`` clamping.
    """
    if homography is None:
        return None
    # Prefer explicit full-arena bounds (e.g. 0..48 x 0..48 ft) over calibration
    # landmark bbox (`homog_dest`), which may only cover interior floor squares.
    explicit = getattr(homography, "arena_bounds", None)
    if explicit is not None and len(explicit) == 4:
        try:
            min_x, min_y, max_x, max_y = (float(v) for v in explicit)
            if all(math.isfinite(v) for v in (min_x, min_y, max_x, max_y)):
                if max_x > min_x and max_y > min_y:
                    return (min_x, max_x, min_y, max_y)
        except (TypeError, ValueError):
            pass
    dest = getattr(homography, "homog_dest", None)
    if dest is not None:
        try:
            arr = np.asarray(dest, dtype=np.float64)
            if arr.ndim == 2 and arr.shape[0] >= 4 and arr.shape[1] >= 2 and np.all(np.isfinite(arr[:, :2])):
                min_x, min_y = float(np.min(arr[:, 0])), float(np.min(arr[:, 1]))
                max_x, max_y = float(np.max(arr[:, 0])), float(np.max(arr[:, 1]))
                if max_x > min_x and max_y > min_y:
                    return (min_x, max_x, min_y, max_y)
        except Exception:
            pass
    return None


def _project_pixel_to_arena(homography: Any, px: float, py: float) -> Optional[Tuple[float, float]]:
    """Project camera pixel -> arena coordinates (honors lens distortion / 3D pose when present)."""
    if not (math.isfinite(px) and math.isfinite(py)):
        return None
    if hasattr(homography, "pixel_to_arena"):
        res = homography.pixel_to_arena(px, py)
        if res is None:
            return None
        ax, ay = float(res[0]), float(res[1])
        return (ax, ay) if (math.isfinite(ax) and math.isfinite(ay)) else None
    matrix = getattr(homography, "matrix", None)
    if matrix is None:
        return None
    pt = np.array([[[float(px), float(py)]]], dtype=np.float32)
    res = cv2.perspectiveTransform(pt, matrix)
    ax, ay = float(res[0][0][0]), float(res[0][0][1])
    return (ax, ay) if (math.isfinite(ax) and math.isfinite(ay)) else None


def _project_arena_to_pixel(homography: Any, ax: float, ay: float) -> Optional[Tuple[float, float]]:
    """Project arena coordinates -> camera pixel (honors lens distortion / 3D pose when present)."""
    if not (math.isfinite(ax) and math.isfinite(ay)):
        return None
    if hasattr(homography, "arena_to_pixel"):
        res = homography.arena_to_pixel(ax, ay)
        if res is None:
            return None
        px, py = float(res[0]), float(res[1])
        return (px, py) if (math.isfinite(px) and math.isfinite(py)) else None
    inv_matrix = getattr(homography, "inv_matrix", None)
    if inv_matrix is None:
        return None
    pt = np.array([[[float(ax), float(ay)]]], dtype=np.float32)
    res = cv2.perspectiveTransform(pt, inv_matrix)
    px, py = float(res[0][0][0]), float(res[0][0][1])
    return (px, py) if (math.isfinite(px) and math.isfinite(py)) else None


def _set_camera_active(app: "Dashboard", active: bool):
    """Update dashboard state on camera connect/disconnect without breaking older state schemas."""
    if not active:
        app.state.update("vision", captureFps=0)
    try:
        app.state.update("health", cameraActive=active)
    except KeyError:
        pass


def _wait_capture_backoff(app: "Dashboard", seconds: float) -> bool:
    """Sleep up to ``seconds`` while remaining interruptible by app.stop or fight_run switch.
    Returns True if interrupted (loop should exit)."""
    deadline = time.perf_counter() + max(0.0, float(seconds))
    while True:
        if app.stop.is_set() or getattr(app, "fight_run", 0) != 0:
            return True
        rem = deadline - time.perf_counter()
        if rem <= 0.0:
            return False
        if app.stop.wait(min(rem, 0.1)):
            return True


def filter_arena_detections(raw_detections, homography, margin_ft: float = ARENA_GEOFENCE_MARGIN_FT):
    """Project detections to arena coordinates and reject invalid or out-of-arena detections."""
    bounds = _extract_arena_bounds(homography)
    if bounds is not None:
        min_x, max_x, min_y, max_y = bounds
        x_lo, x_hi = min_x - margin_ft, max_x + margin_ft
        y_lo, y_hi = min_y - margin_ft, max_y + margin_ft
    else:
        x_lo = y_lo = -math.inf
        x_hi = y_hi = math.inf

    geofenced = []
    for idx, det in enumerate(raw_detections):
        px, py = det["pixel"]
        arena_pos = _project_pixel_to_arena(homography, px, py)
        if arena_pos is None:
            continue
        ax, ay = arena_pos
        if not (x_lo <= ax <= x_hi and y_lo <= ay <= y_hi):
            continue
        geofenced.append(
            TrackDetection(
                arena_pos=(ax, ay),
                bbox=det.get("bbox"),
                conf=float(det["conf"]),
                cls_id=det.get("cls"),
                orig_idx=idx,
            )
        )
    return geofenced


def process_frame_detections(
    detections: Sequence[Detection],
    frame_height: int,
    nemesis_class: Optional[int],
    homography: Any,
    tracker: DualTracker,
    t_now: float,
    *,
    swap: bool = False,
) -> Dict[str, Any]:
    """Run pixel exclusion, homography projection + geofencing, and tracking for one frame.

    Enforces two layers of Nemesis/opponent isolation:
      1. Pixel/mask-space mutual exclusion (``suppress_nemesis_overlaps``) so any
         overlapping or nested non-Nemesis detection on Nemesis is dropped
         regardless of which ``Detector`` backend produced it.
      2. Arena-space mutual exclusion (>= 1.8 ft + bbox IoU), geofencing, and
         velocity-gated damped tracking inside ``DualTracker`` so one detection
         can never be assigned to both slots and an opponent track never steals
         Nemesis when solo or when the real opponent disappears.
    """
    # 1. Pixel-space cross-class / duplicate suppression (defense-in-depth)
    filtered = suppress_nemesis_overlaps(detections, nemesis_class)

    raw_detections = []  # each: {pixel, bbox, conf, seg, cls}
    for det in filtered:
        x1, y1, x2, y2 = det.bbox
        adjusted_cx, adjusted_cy = adjust_center(
            det.center[0], det.center[1], y1, y2, frame_height=frame_height
        )
        raw_detections.append(
            {
                "pixel": (adjusted_cx, adjusted_cy),
                "bbox": (float(x1), float(y1), float(x2), float(y2)),
                "conf": float(det.confidence),
                "seg": det.mask,
                "cls": det.class_id,
            }
        )

    nem = None
    opp = None
    nem_h = None
    opp_h = None
    nem_conf = None
    opp_conf = None
    nem_seg = None
    opp_seg = None
    nem_seen = False  # matched to a detection this frame (False = tracker is coasting)
    opp_seen = False

    has_homography = homography is not None and getattr(homography, "matrix", None) is not None

    if has_homography:
        # ── Homography + hard arena geofence BEFORE track assignment ──
        geofenced_dets = filter_arena_detections(raw_detections, homography)

        # ── Unified 2-slot joint tracker in arena coords ──────────────
        nem_info, opp_info = tracker.step_joint(geofenced_dets, t_now, nemesis_class=nemesis_class)

        # Belt-and-suspenders guard: never allow both slots to point to the same detection
        if (
            nem_info is not None
            and opp_info is not None
            and nem_info[1] is not None
            and opp_info[1] == nem_info[1]
        ):
            opp_info = None

        # Extract nemesis result
        if nem_info is not None:
            arena_pos, det_idx = nem_info
            if math.isfinite(arena_pos[0]) and math.isfinite(arena_pos[1]):
                nem_h = arena_pos
                if det_idx is not None:
                    det = raw_detections[det_idx]
                    nem = det["pixel"]
                    nem_conf = det["conf"]
                    nem_seg = det["seg"]
                    nem_seen = True
                else:
                    # Coasting — project damped/clamped arena pos back to pixel
                    nem = _project_arena_to_pixel(homography, arena_pos[0], arena_pos[1])

        # Extract opponent result
        if opp_info is not None:
            arena_pos, det_idx = opp_info
            if math.isfinite(arena_pos[0]) and math.isfinite(arena_pos[1]):
                opp_h = arena_pos
                if det_idx is not None:
                    det = raw_detections[det_idx]
                    opp = det["pixel"]
                    opp_conf = det["conf"]
                    opp_seg = det["seg"]
                    opp_seen = True
                else:
                    opp = _project_arena_to_pixel(homography, arena_pos[0], arena_pos[1])
    elif nemesis_class is not None:
        # ── No homography fallback (UI-only, nothing sent to ROS) ─────
        def most_confident(indices):
            return max(indices, key=lambda i: raw_detections[i]["conf"], default=None)

        nem_idx = most_confident(i for i, d in enumerate(raw_detections) if d["cls"] == nemesis_class)
        opp_idx = most_confident(i for i, d in enumerate(raw_detections) if d["cls"] != nemesis_class and i != nem_idx)
        if nem_idx is not None:
            d = raw_detections[nem_idx]
            nem, nem_conf, nem_seg, nem_seen = d["pixel"], d["conf"], d["seg"], True
        if opp_idx is not None:
            d = raw_detections[opp_idx]
            opp, opp_conf, opp_seg, opp_seen = d["pixel"], d["conf"], d["seg"], True
    else:
        raw_detections.sort(key=lambda d: d["pixel"][0])
        if len(raw_detections) >= 1:
            d = raw_detections[0]
            nem, nem_conf, nem_seg, nem_seen = d["pixel"], d["conf"], d["seg"], True
        if len(raw_detections) >= 2:
            d = raw_detections[1]
            opp, opp_conf, opp_seg, opp_seen = d["pixel"], d["conf"], d["seg"], True

    if swap:
        nem, opp = opp, nem
        nem_conf, opp_conf = opp_conf, nem_conf
        nem_h, opp_h = opp_h, nem_h
        nem_seg, opp_seg = opp_seg, nem_seg
        nem_seen, opp_seen = opp_seen, nem_seen

    return {
        "nem": nem,
        "opp": opp,
        "nem_h": nem_h,
        "opp_h": opp_h,
        "nem_conf": nem_conf,
        "opp_conf": opp_conf,
        "nem_seg": nem_seg,
        "opp_seg": opp_seg,
        "nem_seen": nem_seen,
        "opp_seen": opp_seen,
    }


def capture_loop(
    app: "Dashboard",
    *,
    open_capture=None,
    stall_s: float = CAMERA_STALL_S,
    max_consec_fails: int = CAMERA_MAX_CONSEC_FAILS,
    backoff_init_s: float = CAMERA_BACKOFF_INIT_S,
    backoff_max_s: float = CAMERA_BACKOFF_MAX_S,
    fail_sleep_s: float = 0.005,
):
    """Grab frames from the GigE camera with automatic stall/drop reconnect fallback."""
    cfg = app.config
    if cfg.video_source is None:
        log.info("No camera selected: the dashboard is running without video or detections.")
        return

    factory = open_capture or (lambda src: cv2.VideoCapture(src, cv2.CAP_GSTREAMER))
    initialized = False
    had_disconnect = False
    backoff = max(0.01, float(backoff_init_s))
    backoff_max = max(backoff, float(backoff_max_s))

    while not app.stop.is_set() and getattr(app, "fight_run", 0) == 0:
        cap = None
        try:
            cap = factory(cfg.video_source)
        except Exception as exc:
            log.warning("⚠️ Exception opening video source (%s); retrying in %.2fs", exc, backoff)
            cap = None

        if cap is None or not cap.isOpened():
            if cap is not None:
                try:
                    cap.release()
                except Exception:
                    pass
            had_disconnect = True
            _set_camera_active(app, False)
            log.warning("⚠️ Could not open video source: %s (retrying in %.2fs)", cfg.video_source, backoff)
            if _wait_capture_backoff(app, backoff):
                break
            backoff = min(backoff * 2.0, backoff_max)
            continue

        reconnect_needed = False
        try:
            frame_count = 0
            fps_timer = time.perf_counter()
            last_ok_t = fps_timer
            consec_fails = 0
            got_frame_this_cap = False

            while not app.stop.is_set() and getattr(app, "fight_run", 0) == 0:
                t0 = time.perf_counter()
                try:
                    ok, frame = cap.read()
                except Exception as exc:
                    log.warning("⚠️ Camera read raised exception (%s); reconnecting...", exc)
                    reconnect_needed = True
                    had_disconnect = True
                    _set_camera_active(app, False)
                    break

                t_grab = time.time()  # Unix time, for --record
                if not ok or frame is None:
                    consec_fails += 1
                    stalled_for = time.perf_counter() - last_ok_t
                    if (stall_s > 0.0 and stalled_for >= stall_s) or (
                        max_consec_fails > 0 and consec_fails >= max_consec_fails
                    ):
                        log.warning(
                            "⚠️ Camera stream stalled (%d failed reads over %.2fs); releasing and reconnecting...",
                            consec_fails,
                            stalled_for,
                        )
                        reconnect_needed = True
                        had_disconnect = True
                        _set_camera_active(app, False)
                        break
                    if fail_sleep_s > 0.0:
                        app.stop.wait(fail_sleep_s)
                    continue

                consec_fails = 0
                last_ok_t = time.perf_counter()
                backoff = max(0.01, float(backoff_init_s))

                if not got_frame_this_cap:
                    got_frame_this_cap = True
                    _set_camera_active(app, True)
                    if hasattr(app, "update_frame_size"):
                        app.update_frame_size(frame.shape[1], frame.shape[0])
                    if had_disconnect:
                        log.info("✅ Camera stream recovered: %dx%d", frame.shape[1], frame.shape[0])
                        had_disconnect = False
                        initialized = True
                    elif not initialized:
                        log.info("✅ Camera resolution detected: %dx%d", frame.shape[1], frame.shape[0])
                        initialized = True

                # Camera frame rate, for the dashboard and the vision loop's status line
                frame_count += 1
                if frame_count >= 30:
                    elapsed = max(time.perf_counter() - fps_timer, 1e-6)
                    app.state.update("vision", captureFps=round(frame_count / elapsed, 1))
                    frame_count = 0
                    fps_timer = time.perf_counter()

                app.frames.put(frame, t0)
                if getattr(app, "recorder", None):
                    app.recorder.add(frame, t_grab, cfg.capture_fps)
                app.ros.publish_image(frame)
        finally:
            try:
                cap.release()
            except Exception:
                pass

        if reconnect_needed and not app.stop.is_set() and getattr(app, "fight_run", 0) == 0:
            log.info("🔄 Reconnecting camera in %.2fs...", backoff)
            if _wait_capture_backoff(app, backoff):
                break
            backoff = min(backoff * 2.0, backoff_max)


def fight_video_loop(app: "Dashboard", run: int):
    """Feeds the fight video to the pipeline at its own frame rate, then holds
    the last frame. Gives way as soon as the video is started again."""
    path = app.config.fight_video_path
    cap = cv2.VideoCapture(path)
    if not cap.isOpened():
        log.error("❌ Could not open fight video: %s", path)
        return
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    app.state.update("vision", captureFps=round(fps, 1))
    log.info("▶ Fight video: %s (%.0f FPS)", path, fps)

    start = time.perf_counter()
    frame_no = 0
    while not app.stop.is_set() and run == app.fight_run:
        ok, frame = cap.read()
        if not ok:
            log.info("Fight video finished; holding the last frame.")
            break
        wait = start + frame_no / fps - time.perf_counter()  # real time, no faster
        if wait > 0:
            time.sleep(wait)
        app.frames.put(frame, time.perf_counter())
        if app.recorder:
            app.recorder.add(frame, time.time(), fps)
        if frame_no % 30 == 0:  # the page shows 0 after a stall until the rate is said again
            app.state.update("vision", captureFps=round(fps, 1))
        frame_no += 1
    cap.release()


def stream_loop(app: "Dashboard"):
    """JPEG frames for the page. One is encoded only when a page has asked for
    the next frame (server.frame_wanted), so nothing queues up behind a slow
    browser and nothing is encoded while nobody is watching."""
    cfg = app.config
    encode_params = [int(cv2.IMWRITE_JPEG_QUALITY), int(cfg.jpeg_quality)]
    period = 1.0 / float(cfg.stream_fps) if cfg.stream_fps > 0 else 0.0
    last_sent_seq = -1
    last_sent_t = 0.0

    while not app.stop.is_set():
        if not app.server.frame_wanted.wait(WAIT_S):
            continue
        frame, _, seq = app.frames.wait_newer(last_sent_seq, WAIT_S)
        if frame is None:
            continue

        # No faster than stream_fps; after the pause, send what is newest by then
        pause = last_sent_t + period - time.perf_counter()
        if pause > 0:
            if app.stop.wait(pause):
                break
            frame, _, seq = app.frames.get()
        last_sent_seq = seq
        last_sent_t = time.perf_counter()

        height, width = frame.shape[:2]
        if cfg.stream_width and width > cfg.stream_width:
            size = (int(cfg.stream_width), max(1, round(height * cfg.stream_width / width)))
            frame = cv2.resize(frame, size, interpolation=cv2.INTER_LINEAR)

        ok, buf = cv2.imencode(".jpg", frame, encode_params)
        if ok:
            app.server.frame_wanted.clear()
            app.server.publish_frame(buf.tobytes())


def mapping_view(app: "Dashboard", homography):
    """How the floor mapping's axes sit on the picture (None without one)."""
    if homography.inv_matrix is None:
        return None
    cfg = app.config
    unit = homography.unit_ft
    centre = (0.0, 0.0) if homography.origin == "center" else (
        cfg.arena_width_ft / 2 / unit, cfg.arena_height_ft / 2 / unit)
    return derived.view_axes(homography.inv_matrix, centre)


def arena_feet(app: "Dashboard", homography, pos):
    """A position in HOMOG_DEST units as feet from the arena corner (None stays None)."""
    if pos is None or homography is None:
        return None
    cfg = app.config
    unit_ft = getattr(homography, "unit_ft", 1.0)
    origin = getattr(homography, "origin", "corner")
    width_ft = getattr(cfg, "arena_width_ft", 48.0)
    height_ft = getattr(cfg, "arena_height_ft", 48.0)
    return derived.to_feet(pos, unit_ft, origin, width_ft, height_ft)


def vision_loop(app: "Dashboard"):
    cfg = app.config
    period = 1.0 / float(cfg.vision_fps) if cfg.vision_fps > 0 else 0.0
    last_frame_seq = -1
    tracker = DualTracker(
        units=getattr(cfg, "arena_units", "ft"),
        arena_bounds=_extract_arena_bounds(app.homography),
    )
    flow_yaw = MaskOpticalFlowYaw()
    last_homography = app.homography
    last_fight_run = getattr(app, "fight_run", 0)
    last_tracker_epoch = getattr(app, "tracker_epoch", 0)
    last_swap_epoch = getattr(app, "swap_epoch", 0)

    vision_frame_count = 0
    vision_fps_timer = time.perf_counter()
    skipped_frames = 0  # frames produced by the capture loop but never seen by the detector
    latency_acc = 0.0   # accumulated capture→output latency over current batch
    infer_acc = 0.0     # accumulated detector time over current batch
    mapped = None       # the floor mapping app.combat was last told about
    last_status_print = 0.0
    last_error_print = 0.0

    while not app.stop.is_set():
        # Sleeps until the next frame lands, then starts on it at once
        frame, frame_ts, seq = app.frames.wait_newer(last_frame_seq, WAIT_S)
        if frame is None:
            continue
        t0 = time.perf_counter()

        # Track skipped frames (seq jumped by more than 1)
        if last_frame_seq != -1 and seq > last_frame_seq + 1:
            skipped_frames += seq - last_frame_seq - 1

        last_frame_seq = seq

        # ── Run pluggable detector, collect raw detections ─────────────
        current_detector = app.detector  # read once: the fight-video button can swap it
        homography = app.homography      # likewise
        fight_run = getattr(app, "fight_run", 0)
        cur_tracker_epoch = getattr(app, "tracker_epoch", 0)
        if homography is not mapped and hasattr(app, "combat") and homography is not None:
            app.combat.set_view(mapping_view(app, homography))
            mapped = homography
        if homography is not last_homography or fight_run != last_fight_run or cur_tracker_epoch != last_tracker_epoch:
            tracker.reset()
            flow_yaw.reset()
            tracker.set_arena_bounds(_extract_arena_bounds(homography))
            last_homography = homography
            last_fight_run = fight_run
            last_tracker_epoch = cur_tracker_epoch
            last_swap_epoch = getattr(app, "swap_epoch", 0)
            log.info("🔄 Tracker reset (epoch %d)", cur_tracker_epoch)

        cur_swap_epoch = getattr(app, "swap_epoch", 0)
        if cur_swap_epoch != last_swap_epoch:
            if (cur_swap_epoch - last_swap_epoch) % 2 == 1:
                tracker.swap_tracks()
                flow_yaw.reset()
                log.info("🔀 Tracker tracks swapped (epoch %d)", cur_swap_epoch)
            last_swap_epoch = cur_swap_epoch
        if current_detector is None:     # the fight model failed to load
            continue
        infer_start = time.perf_counter()
        try:
            detections = current_detector.detect(frame)
        except Exception:
            # One bad frame must not end vision for the rest of the match
            now = time.perf_counter()
            if now - last_error_print >= STATUS_PRINT_S:
                last_error_print = now
                log.exception("❌ Detector failed on a frame")
            continue

        infer_acc += (time.perf_counter() - infer_start) * 1000
        has_homography = homography is not None and getattr(homography, "matrix", None) is not None
        # With homography active, swap_epoch already swapped the tracker slots atomically;
        # only use app.swap for the no-homography fallback (or callers without swap_epoch).
        apply_swap = (not has_homography or not hasattr(app, "swap_epoch")) and bool(getattr(app, "swap", False))

        result = process_frame_detections(
            detections,
            frame_height=frame.shape[0],
            nemesis_class=current_detector.nemesis_class,
            homography=homography,
            tracker=tracker,
            t_now=t0,
            swap=apply_swap,
        )
        nem = result["nem"]
        opp = result["opp"]
        nem_h = result["nem_h"]
        opp_h = result["opp_h"]
        nem_conf = result["nem_conf"]
        opp_conf = result["opp_conf"]
        nem_seg = result["nem_seg"]
        opp_seg = result["opp_seg"]
        nem_seen = result["nem_seen"]
        opp_seen = result["opp_seen"]

        # The robot first: centroids + masked optical-flow dyaw to ROS before anything for the page
        if nem_h is not None:
            app.ros.publish_centroid("nemesis", nem_h[0], nem_h[1], coasting=not nem_seen)
        if nem_seen and nem_seg is not None and has_homography:
            fl = flow_yaw.update(frame, nem_seg, homography, frame_ts)
            if fl.valid:
                app.ros.publish_flow_dyaw(fl.dyaw_rad, fl.omega_rps, fl.dt_s, fl.inliers)
        else:
            flow_yaw.reset()
        if opp_h is not None:
            app.ros.publish_centroid("opponent", opp_h[0], opp_h[1], coasting=not opp_seen)

        # For the page's numbers (after the swap, so labels match). A confidence
        # exists only for a robot the detector found in this frame.
        nem_ft = arena_feet(app, homography, nem_h)
        opp_ft = arena_feet(app, homography, opp_h)
        if hasattr(app, "combat"):
            app.combat.update(frame_ts, {"nemesis": (nem_ft, nem_conf is not None),
                                         "opponent": (opp_ft, opp_conf is not None)})
        app.state.update(
            "vision",
            nemConfidence=round(nem_conf * 100, 1) if nem_conf is not None else 0,
            oppConfidence=round(opp_conf * 100, 1) if opp_conf is not None else 0,
        )

        # Positions and outlines for the page, in pixels of the camera frame
        if hasattr(app, "update_frame_size"):
            app.update_frame_size(frame.shape[1], frame.shape[0])
        else:
            app.frame_size = (frame.shape[1], frame.shape[0])
        app.server.publish_vision({
            "detW": frame.shape[1],
            "detH": frame.shape[0],
            "nemesis": None if nem is None else {"cx": nem[0], "cy": nem[1]},
            "opponent": None if opp is None else {"cx": opp[0], "cy": opp[1]},
            "nemesisHomog": None if nem_h is None else {"x": nem_h[0], "y": nem_h[1]},
            "opponentHomog": None if opp_h is None else {"x": opp_h[0], "y": opp_h[1]},
            "nemesisSegment": nem_seg,
            "opponentSegment": opp_seg,
            "homog": homography.matrix.flatten().tolist() if has_homography else None,
            "invHomog": homography.inv_matrix.flatten().tolist() if (homography is not None and getattr(homography, "inv_matrix", None) is not None) else None,
            "lens": getattr(homography, "lens", None),
            "keepOut": getattr(app, "keep_out", []),
            "nemesisConf": nem_conf,        # None: not found in this frame (coasting, if positioned)
            "opponentConf": opp_conf,
            "distanceFt": derived.number(math.dist(nem_ft, opp_ft), 1) if nem_ft and opp_ft else None,
            "ts": t0,
        })

        latency_acc += (time.perf_counter() - frame_ts) * 1000
        vision_frame_count += 1
        if vision_frame_count >= 20:
            now = time.perf_counter()
            vision_fps = vision_frame_count / (now - vision_fps_timer)
            avg_latency = latency_acc / vision_frame_count
            # latencyMs: frame grabbed -> positions published; inferMs: the detector alone
            app.state.update("vision", fps=round(vision_fps, 1), latencyMs=round(avg_latency, 1),
                             inferMs=round(infer_acc / vision_frame_count, 1))
            # One status line every few seconds instead of one per batch of frames
            if now - last_status_print >= STATUS_PRINT_S:
                last_status_print = now
                log.info("Camera %.1f FPS | Vision %.1f FPS | grab-to-result %.1f ms | skipped %d frames",
                         app.state.capture_fps(), vision_fps, avg_latency, skipped_frames)
            vision_frame_count = 0
            vision_fps_timer = now
            skipped_frames = 0
            latency_acc = 0.0
            infer_acc = 0.0

        elapsed = time.perf_counter() - t0
        sleep_for = period - elapsed
        if sleep_for > 0:
            time.sleep(sleep_for)
