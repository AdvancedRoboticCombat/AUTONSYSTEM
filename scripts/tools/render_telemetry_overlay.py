#!/usr/bin/env python3
"""
Render a broadcast-style telemetry overlay MP4 combining:
  - Raw camera recording (video.mp4 + frames.csv)
  - Arena homography + lens distortion (nemesis_dashboard/arena_homography.json)
  - Synced SIM2REAL run folders (commands.csv, imu.csv, position.csv, opponent.csv, waypoints.json)

Overlays on the video:
  - Projected keep-out walls, waypoint circuit, active target + 3.5 ft reach ring
  - Nemesis live position, heading arrow, and speed-colored 3s trail
  - Top-left HUD: run title, speed, distance, position, IMU gyro & accel
  - Top-right PPM panel: live Left/Right tread throttle bars + weapon safety lock
  - Bottom-left 2D BattleBox mini-radar
  - Bottom-right 5s rolling sparklines (speed, gyro_z, L/R PPM commands)
"""
from __future__ import annotations

import argparse
import bisect
import csv
import json
import math
import subprocess
import sys
from pathlib import Path
from typing import Any

import cv2
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "scripts"))
from test_exports import queue_files
sys.path.insert(0, str(REPO_ROOT / "nemesis_dashboard"))
from utils.homography import Homography  # noqa: E402


def load_homography(path: Path) -> tuple[Homography, dict[str, Any]]:
    raw = json.loads(path.read_text())
    H = Homography(
        [tuple(p) for p in raw["arena_points_ft"]],
        [],
        0.0,
        lens=raw.get("lens"),
    )
    H.compute([tuple(p) for p in raw["pixel_points"]])
    return H, raw


def load_frames_csv(path: Path) -> tuple[list[int], list[float]]:
    fids: list[int] = []
    ts: list[float] = []
    with open(path, newline="") as f:
        r = csv.reader(f)
        hdr = next(r, None)
        for row in r:
            if len(row) >= 2:
                try:
                    fids.append(int(row[0]))
                    ts.append(float(row[1]))
                except ValueError:
                    continue
    return fids, ts


def load_csv_series(path: Path) -> tuple[list[float], list[dict[str, float]]]:
    ts: list[float] = []
    rows: list[dict[str, float]] = []
    if not path.is_file():
        return ts, rows
    with open(path, newline="") as f:
        r = csv.DictReader(f)
        for row in r:
            try:
                t = float(row["t"])
            except (KeyError, ValueError, TypeError):
                continue
            parsed = {}
            for k, v in row.items():
                try:
                    parsed[k] = float(v)
                except (ValueError, TypeError):
                    parsed[k] = math.nan
            ts.append(t)
            rows.append(parsed)
    return ts, rows


def lookup_nearest(ts: list[float], rows: list[dict[str, float]], t: float, max_age: float = 0.5):
    if not ts:
        return None, math.inf
    idx = bisect.bisect_left(ts, t)
    best_i = None
    best_dt = math.inf
    for cand in (idx - 1, idx):
        if 0 <= cand < len(ts):
            dt = abs(ts[cand] - t)
            if dt < best_dt:
                best_dt = dt
                best_i = cand
    if best_i is None or best_dt > max_age:
        return None, best_dt
    return rows[best_i], best_dt


def speed_color_bgr(speed_fps: float) -> tuple[int, int, int]:
    """Map 0..12 ft/s -> blue -> cyan -> yellow -> red (BGR)."""
    u = max(0.0, min(1.0, speed_fps / 12.0))
    if u < 0.33:
        k = u / 0.33
        return (255, int(120 + 135 * k), int(40 * (1 - k)))
    elif u < 0.66:
        k = (u - 0.33) / 0.33
        return (int(255 * (1 - k)), 255, int(255 * k))
    else:
        k = (u - 0.66) / 0.34
        return (0, int(255 * (1 - k)), 255)


def proj_pt(H: Homography, x: float, y: float, sx: float, sy: float) -> tuple[int, int] | None:
    try:
        px, py = H.arena_to_pixel(x, y)
        if math.isfinite(px) and math.isfinite(py):
            return (int(round(px * sx)), int(round(py * sy)))
    except Exception:
        pass
    return None


def draw_floor_circle(
    img: np.ndarray,
    H: Homography,
    cx: float,
    cy: float,
    radius_ft: float,
    sx: float,
    sy: float,
    color: tuple[int, int, int],
    thickness: int = 2,
    segments: int = 36,
):
    pts = []
    for i in range(segments):
        a = 2.0 * math.pi * i / segments
        p = proj_pt(H, cx + radius_ft * math.cos(a), cy + radius_ft * math.sin(a), sx, sy)
        if p is not None:
            pts.append(p)
    if len(pts) >= 3:
        arr = np.array(pts, dtype=np.int32).reshape((-1, 1, 2))
        cv2.polylines(img, [arr], True, color, thickness, cv2.LINE_AA)


def draw_dashed_line(img, p1, p2, color, thickness=2, dash=12):
    x1, y1 = p1
    x2, y2 = p2
    dist = math.hypot(x2 - x1, y2 - y1)
    if dist < 1:
        return
    steps = max(1, int(dist / dash))
    for i in range(0, steps, 2):
        t0 = i / steps
        t1 = min(1.0, (i + 1) / steps)
        a = (int(x1 + (x2 - x1) * t0), int(y1 + (y2 - y1) * t0))
        b = (int(x1 + (x2 - x1) * t1), int(y1 + (y2 - y1) * t1))
        cv2.line(img, a, b, color, thickness, cv2.LINE_AA)


def draw_alpha_rect(img, x0, y0, x1, y1, color=(15, 18, 24), alpha=0.72, border=(70, 80, 95)):
    overlay = img.copy()
    cv2.rectangle(overlay, (x0, y0), (x1, y1), color, -1)
    cv2.addWeighted(overlay, alpha, img, 1.0 - alpha, 0, img)
    if border is not None:
        cv2.rectangle(img, (x0, y0), (x1, y1), border, 1, cv2.LINE_AA)


def draw_tread_bar(img, cx, y_top, h, w, val, label):
    y_mid = y_top + h // 2
    x0 = cx - w // 2
    x1 = cx + w // 2
    cv2.rectangle(img, (x0, y_top), (x1, y_top + h), (40, 44, 52), -1)
    cv2.rectangle(img, (x0, y_top), (x1, y_top + h), (110, 120, 135), 1)
    cv2.line(img, (x0 - 3, y_mid), (x1 + 3, y_mid), (180, 185, 195), 1)
    if math.isfinite(val):
        v = max(-1.0, min(1.0, val))
        bar_h = int(abs(v) * (h // 2 - 2))
        if v >= 0:
            col = (80, 230, 110)
            cv2.rectangle(img, (x0 + 2, y_mid - bar_h), (x1 - 2, y_mid), col, -1)
        else:
            col = (70, 90, 245)
            cv2.rectangle(img, (x0 + 2, y_mid), (x1 - 2, y_mid + bar_h), col, -1)
        val_txt = f"{val:+.2f}"
    else:
        val_txt = " -- "
    cv2.putText(img, label, (x0 - 2, y_top - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (220, 225, 235), 1, cv2.LINE_AA)
    cv2.putText(img, val_txt, (x0 - 12, y_top + h + 20), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (240, 245, 255), 1, cv2.LINE_AA)


def draw_mini_radar(
    img: np.ndarray,
    x0: int,
    y0: int,
    size: int,
    width_ft: float,
    height_ft: float,
    keep_out: list[list[float]],
    waypoints: list[tuple[float, float]],
    trail: list[tuple[float, float, float]],
    nem_xy: tuple[float, float] | None,
    hdg_rad: float | None,
    opp_xy: tuple[float, float] | None,
):
    draw_alpha_rect(img, x0, y0, x0 + size, y0 + size + 24, (14, 17, 22), 0.80, (80, 95, 115))
    cv2.putText(img, "ARENA RADAR (48x48 ft)", (x0 + 10, y0 + 18), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (190, 210, 230), 1, cv2.LINE_AA)
    ry0 = y0 + 24
    pad = 8
    inner = size - 2 * pad

    def to_r(ax, ay):
        rx = x0 + pad + int(round((ax / width_ft) * inner))
        # y_down=False: y=48 at top, y=0 at bottom
        ry = ry0 + pad + int(round(((height_ft - ay) / height_ft) * inner))
        return (rx, ry)

    # Grid lines every 8 ft
    for g in range(0, int(width_ft) + 1, 8):
        cv2.line(img, to_r(g, 0), to_r(g, height_ft), (36, 42, 52), 1)
        cv2.line(img, to_r(0, g), to_r(width_ft, g), (36, 42, 52), 1)

    # Keep-out boxes
    for box in keep_out:
        if len(box) == 4:
            bx0, bx1, by0, by1 = box
            p1 = to_r(bx0, by1)
            p2 = to_r(bx1, by0)
            cv2.rectangle(img, p1, p2, (40, 40, 120), -1)
            cv2.rectangle(img, p1, p2, (70, 70, 190), 1)

    # Waypoints
    for idx, (wx, wy) in enumerate(waypoints):
        wp = to_r(wx, wy)
        cv2.circle(img, wp, 3, (170, 220, 255), -1)
        if idx + 1 < len(waypoints):
            cv2.line(img, wp, to_r(*waypoints[idx + 1]), (70, 100, 120), 1, cv2.LINE_AA)

    # Trail
    for i in range(1, len(trail)):
        p_prev = to_r(trail[i - 1][0], trail[i - 1][1])
        p_curr = to_r(trail[i][0], trail[i][1])
        cv2.line(img, p_prev, p_curr, speed_color_bgr(trail[i][2]), 2, cv2.LINE_AA)

    # Target
    if opp_xy is not None:
        op = to_r(*opp_xy)
        cv2.circle(img, op, 6, (255, 220, 40), 2, cv2.LINE_AA)
        cv2.circle(img, op, 2, (255, 255, 255), -1)

    # Nemesis
    if nem_xy is not None:
        np_pt = to_r(*nem_xy)
        cv2.circle(img, np_pt, 5, (80, 255, 110), -1, cv2.LINE_AA)
        if hdg_rad is not None and math.isfinite(hdg_rad):
            ax = nem_xy[0] + 3.2 * math.cos(hdg_rad)
            ay = nem_xy[1] + 3.2 * math.sin(hdg_rad)
            cv2.arrowedLine(img, np_pt, to_r(ax, ay), (255, 255, 255), 2, cv2.LINE_AA, tipLength=0.35)


def draw_sparklines(
    img: np.ndarray,
    x0: int,
    y0: int,
    w: int,
    h: int,
    hist: list[tuple[float, float, float, float, float]],
):
    """hist entries: (t, speed, gyro_z, left, right) over last 5s."""
    draw_alpha_rect(img, x0, y0, x0 + w, y0 + h, (14, 17, 22), 0.80, (80, 95, 115))
    cv2.putText(img, "LIVE TELEMETRY (5s)", (x0 + 10, y0 + 18), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (190, 210, 230), 1, cv2.LINE_AA)
    if len(hist) < 2:
        return
    t_end = hist[-1][0]
    t_win = 5.0

    # 3 stacked strips: Speed (0..15), Gyro (-6..6), PPM L/R (-1..1)
    strips = [
        ("SPD ft/s", 0.0, 14.0, [(1, (255, 220, 50))]),
        ("GYRO r/s", -5.0, 5.0, [(2, (60, 190, 255))]),
        ("PPM L/R", -1.05, 1.05, [(3, (90, 240, 120)), (4, (240, 110, 245))]),
    ]
    top = y0 + 26
    sh = (h - 34) // 3
    for s_idx, (name, vmin, vmax, series) in enumerate(strips):
        sy0 = top + s_idx * sh
        sy1 = sy0 + sh - 6
        cv2.rectangle(img, (x0 + 82, sy0), (x0 + w - 10, sy1), (26, 30, 38), -1)
        cv2.rectangle(img, (x0 + 82, sy0), (x0 + w - 10, sy1), (55, 62, 74), 1)
        if vmin < 0 < vmax:
            z_y = int(sy1 - ((0.0 - vmin) / (vmax - vmin)) * (sy1 - sy0))
            cv2.line(img, (x0 + 82, z_y), (x0 + w - 10, z_y), (70, 76, 88), 1)
        cv2.putText(img, name, (x0 + 8, sy0 + (sh // 2)), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (200, 210, 220), 1, cv2.LINE_AA)
        plot_w = (x0 + w - 10) - (x0 + 82)
        for col_idx, color in series:
            pts = []
            for row in hist:
                dt = row[0] - (t_end - t_win)
                if dt < 0:
                    continue
                v = row[col_idx]
                if not math.isfinite(v):
                    continue
                px = x0 + 82 + int((dt / t_win) * plot_w)
                u = max(0.0, min(1.0, (v - vmin) / (vmax - vmin)))
                py = int(sy1 - u * (sy1 - sy0))
                pts.append((px, py))
            if len(pts) >= 2:
                arr = np.array(pts, dtype=np.int32).reshape((-1, 1, 2))
                cv2.polylines(img, [arr], False, color, 2, cv2.LINE_AA)


def render_runs(
    video_dir: Path,
    homography_path: Path,
    run_specs: list[tuple[Path, str, list[tuple[float, float]]]],
    out_mp4: Path,
    out_fps: float = 30.0,
    out_w: int = 1920,
):
    H, H_raw = load_homography(homography_path)
    width_ft = float(H_raw.get("width_ft", 48.0))
    height_ft = float(H_raw.get("height_ft", 48.0))
    keep_out = H_raw.get("keep_out", [])

    fids, fts = load_frames_csv(video_dir / "frames.csv")
    cap = cv2.VideoCapture(str(video_dir / "video.mp4"))
    src_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    src_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    sx = out_w / float(src_w)
    out_h = int(round(src_h * sx))
    if out_h % 2 == 1:
        out_h += 1
    sy = out_h / float(src_h)

    out_mp4.parent.mkdir(parents=True, exist_ok=True)
    # Pipe raw BGR frames directly into ffmpeg H.264 for universal playback
    ffmpeg_cmd = [
        "ffmpeg", "-y",
        "-f", "rawvideo",
        "-vcodec", "rawvideo",
        "-pix_fmt", "bgr24",
        "-s", f"{out_w}x{out_h}",
        "-r", f"{out_fps:.3f}",
        "-i", "-",
        "-c:v", "libx264",
        "-preset", "fast",
        "-crf", "20",
        "-pix_fmt", "yuv420p",
        "-movflags", "+faststart",
        str(out_mp4),
    ]
    proc = subprocess.Popen(ffmpeg_cmd, stdin=subprocess.PIPE, stderr=subprocess.DEVNULL)

    # Pre-project keep-out polygons once
    ko_polys = []
    for box in keep_out:
        if len(box) != 4:
            continue
        bx0, bx1, by0, by1 = box
        corners = [
            proj_pt(H, bx0, by0, sx, sy),
            proj_pt(H, bx1, by0, sx, sy),
            proj_pt(H, bx1, by1, sx, sy),
            proj_pt(H, bx0, by1, sx, sy),
        ]
        if all(c is not None for c in corners):
            ko_polys.append(np.array(corners, dtype=np.int32).reshape((-1, 1, 2)))

    total_written = 0
    for run_dir, label, default_wps in run_specs:
        cmd_t, cmd_rows = load_csv_series(run_dir / "commands.csv")
        imu_t, imu_rows = load_csv_series(run_dir / "imu.csv")
        pos_t, pos_rows = load_csv_series(run_dir / "position.csv")
        opp_t, opp_rows = load_csv_series(run_dir / "opponent.csv")

        wps = list(default_wps)
        wp_json = run_dir / "waypoints.json"
        if wp_json.is_file():
            try:
                wd = json.loads(wp_json.read_text())
                wps = [(float(w["x"]), float(w["y"])) for w in wd.get("waypoints", [])]
            except Exception:
                pass

        if not cmd_t:
            print(f"[skip] {run_dir.name}: no commands.csv rows")
            continue
        t_start = max(fts[0], cmd_t[0] - 0.5)
        t_end = min(fts[-1], cmd_t[-1] + 0.8)
        dur = t_end - t_start
        n_out = max(1, int(math.ceil(dur * out_fps)))
        print(f"[render] {label} ({run_dir.name}): {dur:.1f}s -> {n_out} frames @ {out_fps:.0f}fps")

        # Estimate heading & speed smoothly from position.csv + imu.csv
        trail: list[tuple[float, float, float]] = []
        hist: list[tuple[float, float, float, float, float]] = []
        peak_spd = 0.0
        cur_frame_idx = -1
        cur_frame_img = None
        prev_pos = None
        vel_hdg = None

        for k in range(n_out):
            t_cur = t_start + k / out_fps
            fi = bisect.bisect_left(fts, t_cur)
            fi = max(0, min(len(fids) - 1, fi))
            target_fid = fids[fi]

            if target_fid != cur_frame_idx:
                if cur_frame_idx < 0 or target_fid < cur_frame_idx or (target_fid - cur_frame_idx) > 25:
                    cap.set(cv2.CAP_PROP_POS_FRAMES, target_fid)
                    ok, raw_img = cap.read()
                    cur_frame_idx = target_fid
                else:
                    raw_img = None
                    while cur_frame_idx < target_fid:
                        ok, raw_img = cap.read()
                        cur_frame_idx += 1
                if raw_img is not None:
                    cur_frame_img = cv2.resize(raw_img, (out_w, out_h), interpolation=cv2.INTER_AREA)

            if cur_frame_img is None:
                continue
            frame = cur_frame_img.copy()

            # Subtle keep-out wall tint
            ko_ov = frame.copy()
            for poly in ko_polys:
                cv2.fillPoly(ko_ov, [poly], (30, 30, 140))
            cv2.addWeighted(ko_ov, 0.14, frame, 0.86, 0, frame)
            for poly in ko_polys:
                cv2.polylines(frame, [poly], True, (60, 60, 180), 1, cv2.LINE_AA)

            # Lookup synced telemetry
            pos_row, dt_pos = lookup_nearest(pos_t, pos_rows, t_cur, max_age=0.4)
            opp_row, dt_opp = lookup_nearest(opp_t, opp_rows, t_cur, max_age=0.6)
            imu_row, dt_imu = lookup_nearest(imu_t, imu_rows, t_cur, max_age=0.5)
            cmd_row, dt_cmd = lookup_nearest(cmd_t, cmd_rows, t_cur, max_age=0.35)

            nem_xy = (pos_row["x_ft"], pos_row["y_ft"]) if pos_row else None
            opp_xy = (opp_row["x_ft"], opp_row["y_ft"]) if opp_row else None

            # Velocity (ft/s) over ~0.12s window from position.csv
            spd = 0.0
            if nem_xy is not None:
                p_back, _ = lookup_nearest(pos_t, pos_rows, t_cur - 0.12, max_age=0.25)
                if p_back is not None:
                    dt_v = pos_row["t"] - p_back["t"]
                    if dt_v > 0.02:
                        vx = (nem_xy[0] - p_back["x_ft"]) / dt_v
                        vy = (nem_xy[1] - p_back["y_ft"]) / dt_v
                        spd = math.hypot(vx, vy)
                        if spd > 1.8:
                            vel_hdg = math.atan2(vy, vx)
                peak_spd = max(peak_spd, spd)
                trail.append((nem_xy[0], nem_xy[1], spd))
                if len(trail) > int(out_fps * 3.0):
                    trail.pop(0)

            gyro_z = imu_row["gyro_z"] if imu_row else math.nan
            ax = imu_row["accel_x"] if imu_row else math.nan
            ay = imu_row["accel_y"] if imu_row else math.nan
            az = imu_row["accel_z"] if imu_row else math.nan
            accel_g = math.sqrt(ax * ax + ay * ay + az * az) / 9.81 if (imu_row and math.isfinite(ax)) else math.nan
            left_cmd = cmd_row["left"] if cmd_row else math.nan
            right_cmd = cmd_row["right"] if cmd_row else math.nan
            blade_cmd = cmd_row["blade"] if cmd_row else -1.0
            arm_cmd = cmd_row["arm"] if cmd_row else 0.0

            hist.append((t_cur, spd, gyro_z, left_cmd, right_cmd))
            while hist and (t_cur - hist[0][0]) > 5.2:
                hist.pop(0)

            # Draw waypoint circuit on floor
            wp_pxs = []
            for idx, (wx, wy) in enumerate(wps):
                wp_px = proj_pt(H, wx, wy, sx, sy)
                wp_pxs.append(wp_px)
            for idx in range(len(wp_pxs) - 1):
                if wp_pxs[idx] and wp_pxs[idx + 1]:
                    draw_dashed_line(frame, wp_pxs[idx], wp_pxs[idx + 1], (110, 150, 180), 1, dash=14)
            for idx, wp_px in enumerate(wp_pxs):
                if wp_px is None:
                    continue
                is_active = opp_xy is not None and math.hypot(wps[idx][0] - opp_xy[0], wps[idx][1] - opp_xy[1]) < 0.8
                col = (255, 230, 50) if is_active else (160, 195, 225)
                cv2.circle(frame, wp_px, 8 if is_active else 5, col, 2, cv2.LINE_AA)
                cv2.putText(frame, f"WP{idx+1}", (wp_px[0] + 10, wp_px[1] - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.55, col, 2, cv2.LINE_AA)

            # Draw active target / fake enemy + 3.5 ft reach ring
            opp_px = proj_pt(H, opp_xy[0], opp_xy[1], sx, sy) if opp_xy else None
            if opp_xy is not None and opp_px is not None:
                pulse = 3.5 + 0.18 * math.sin(k * 0.35)
                draw_floor_circle(frame, H, opp_xy[0], opp_xy[1], pulse, sx, sy, (255, 220, 40), 2)
                cx_p, cy_p = opp_px
                cv2.line(frame, (cx_p - 16, cy_p), (cx_p + 16, cy_p), (255, 230, 50), 2, cv2.LINE_AA)
                cv2.line(frame, (cx_p, cy_p - 16), (cx_p, cy_p + 16), (255, 230, 50), 2, cv2.LINE_AA)
                cv2.circle(frame, opp_px, 10, (255, 230, 50), 2, cv2.LINE_AA)
                tgt_lbl = f"TARGET ({opp_xy[0]:.1f}, {opp_xy[1]:.1f}) ft"
                cv2.putText(frame, tgt_lbl, (cx_p + 16, cy_p + 20), cv2.FONT_HERSHEY_SIMPLEX, 0.58, (255, 235, 90), 2, cv2.LINE_AA)

            # Draw Nemesis 3s speed-colored trail
            for i in range(1, len(trail)):
                p0 = proj_pt(H, trail[i - 1][0], trail[i - 1][1], sx, sy)
                p1 = proj_pt(H, trail[i][0], trail[i][1], sx, sy)
                if p0 and p1:
                    cv2.line(frame, p0, p1, speed_color_bgr(trail[i][2]), 3, cv2.LINE_AA)

            # Draw Nemesis marker + heading arrow + sightline to target
            nem_px = proj_pt(H, nem_xy[0], nem_xy[1], sx, sy) if nem_xy else None
            dist_ft = math.hypot(opp_xy[0] - nem_xy[0], opp_xy[1] - nem_xy[1]) if (nem_xy and opp_xy) else math.nan
            if nem_xy is not None and nem_px is not None:
                if opp_px is not None:
                    draw_dashed_line(frame, nem_px, opp_px, (120, 255, 200), 2, dash=10)
                    mid = ((nem_px[0] + opp_px[0]) // 2, (nem_px[1] + opp_px[1]) // 2)
                    cv2.putText(frame, f"{dist_ft:.1f} ft", (mid[0] + 6, mid[1] - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (140, 255, 210), 2, cv2.LINE_AA)
                cv2.circle(frame, nem_px, 14, (80, 255, 110), 3, cv2.LINE_AA)
                cv2.circle(frame, nem_px, 4, (255, 255, 255), -1)
                if vel_hdg is not None:
                    tip = proj_pt(H, nem_xy[0] + 3.0 * math.cos(vel_hdg), nem_xy[1] + 3.0 * math.sin(vel_hdg), sx, sy)
                    if tip is not None:
                        cv2.arrowedLine(frame, nem_px, tip, (80, 255, 110), 3, cv2.LINE_AA, tipLength=0.35)
                cv2.putText(frame, f"NEMESIS {spd:.1f} ft/s", (nem_px[0] + 18, nem_px[1] - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.62, (110, 255, 130), 2, cv2.LINE_AA)

            # === TOP-LEFT HUD PANEL ===
            draw_alpha_rect(frame, 18, 18, 455, 222, (14, 17, 22), 0.78, (80, 95, 115))
            cv2.putText(frame, f"NEMESIS AUTON  |  {label}", (30, 44), cv2.FONT_HERSHEY_SIMPLEX, 0.62, (110, 255, 150), 2, cv2.LINE_AA)
            cv2.putText(frame, f"t = {t_cur - t_start:5.1f}s / {dur:4.1f}s   (drive_scale=1.00)", (30, 68), cv2.FONT_HERSHEY_SIMPLEX, 0.50, (190, 205, 220), 1, cv2.LINE_AA)
            cv2.line(frame, (28, 78), (445, 78), (65, 75, 90), 1)
            nem_str = f"({nem_xy[0]:5.1f}, {nem_xy[1]:5.1f}) ft" if nem_xy else "(  --,   --)"
            opp_str = f"({opp_xy[0]:5.1f}, {opp_xy[1]:5.1f}) ft" if opp_xy else "(  --,   --)"
            dist_str = f"{dist_ft:5.2f} ft" if math.isfinite(dist_ft) else "  --  "
            gz_str = f"{gyro_z:+5.2f} rad/s" if math.isfinite(gyro_z) else "   --   "
            ag_str = f"{accel_g:4.2f} g" if math.isfinite(accel_g) else "  -- "
            cv2.putText(frame, f"Speed : {spd:5.1f} ft/s  (peak {peak_spd:4.1f})", (30, 104), cv2.FONT_HERSHEY_SIMPLEX, 0.56, (255, 230, 80), 2, cv2.LINE_AA)
            cv2.putText(frame, f"Nem   : {nem_str}", (30, 128), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (220, 235, 245), 1, cv2.LINE_AA)
            cv2.putText(frame, f"Target: {opp_str}  d={dist_str}", (30, 152), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (255, 235, 110), 1, cv2.LINE_AA)
            cv2.putText(frame, f"IMU   : gyro_z={gz_str}  |a|={ag_str}", (30, 176), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (90, 205, 255), 1, cv2.LINE_AA)
            sync_ms = max(dt_pos, dt_imu if dt_imu < 1 else 0, dt_cmd if dt_cmd < 1 else 0) * 1000.0
            cv2.putText(frame, f"Sync  : cam/imu/ppm max dt={sync_ms:4.1f} ms", (30, 202), cv2.FONT_HERSHEY_SIMPLEX, 0.46, (150, 165, 180), 1, cv2.LINE_AA)

            # === TOP-RIGHT PPM TREAD + WEAPON PANEL ===
            px0 = out_w - 240
            draw_alpha_rect(frame, px0, 18, out_w - 18, 222, (14, 17, 22), 0.78, (80, 95, 115))
            cv2.putText(frame, "PPM COMMANDS", (px0 + 38, 42), cv2.FONT_HERSHEY_SIMPLEX, 0.56, (210, 225, 240), 2, cv2.LINE_AA)
            draw_tread_bar(frame, px0 + 62, 68, 102, 28, left_cmd, "LEFT")
            draw_tread_bar(frame, px0 + 160, 68, 102, 28, right_cmd, "RIGHT")
            wpn_ok = (blade_cmd <= -0.9) and (abs(arm_cmd) <= 0.1)
            wpn_col = (90, 235, 130) if wpn_ok else (70, 80, 255)
            wpn_txt = "WPN LOCKED OFF" if wpn_ok else f"WPN B={blade_cmd:+.1f} A={arm_cmd:+.1f}"
            cv2.putText(frame, wpn_txt, (px0 + 36, 212), cv2.FONT_HERSHEY_SIMPLEX, 0.48, wpn_col, 1, cv2.LINE_AA)

            # === BOTTOM-LEFT 2D ARENA RADAR ===
            radar_sz = 220
            draw_mini_radar(
                frame, 18, out_h - radar_sz - 42, radar_sz,
                width_ft, height_ft, keep_out, wps, trail, nem_xy, vel_hdg, opp_xy,
            )

            # === BOTTOM-RIGHT LIVE SPARKLINES ===
            draw_sparklines(frame, out_w - 430, out_h - 198, 412, 180, hist)

            proc.stdin.write(frame.tobytes())
            total_written += 1

    cap.release()
    proc.stdin.close()
    if proc.wait() != 0 or not total_written:
        raise RuntimeError(f"Encoder did not finish a video at {out_mp4}")
    print(f"[done] Wrote {total_written} frames ({total_written / out_fps:.1f}s) -> {out_mp4} ({out_mp4.stat().st_size / 1e6:.1f} MB)")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--video-dir", type=Path, default=REPO_ROOT / "nemesis_dashboard/saved_camera_recordings/auto/20261206_104526")
    ap.add_argument("--homography", type=Path, default=REPO_ROOT / "nemesis_dashboard/arena_homography.json")
    ap.add_argument("--out", type=Path, default=REPO_ROOT / "logs/nemesis_20261206_telemetry_overlay.mp4")
    ap.add_argument("--fps", type=float, default=30.0)
    args = ap.parse_args()

    runs_root = REPO_ROOT / "SIM2REAL/runs"
    run_specs = [
        (
            runs_root / "20261206_105930_rl_fullspeed",
            "5-WAYPOINT FULL SPEED",
            [(16.0, 24.0), (28.0, 24.0), (28.0, 32.0), (16.0, 32.0), (22.0, 26.0)],
        ),
        (
            runs_root / "20261206_110021_rl_waypoints_everywhere",
            "12-WAYPOINT ARENA TOUR",
            [],
        ),
        (
            runs_root / "20261206_110050_rl_center_enemy",
            "CENTER ENEMY (20, 24) FULL SPEED",
            [(20.0, 24.0)],
        ),
    ]
    render_runs(args.video_dir, args.homography, run_specs, args.out, out_fps=args.fps)
    queue_files("camera", args.video_dir, [args.out])


if __name__ == "__main__":
    main()
