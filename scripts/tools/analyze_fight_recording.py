#!/usr/bin/env python3
"""Full post-fight analysis: TensorRT YOLO + Homography + Synced IMU physics & vision audit.

Analyzes a recording folder produced by scripts/record_camera.sh (containing video.mp4,
frames.csv, imu.csv, synced_frames.csv) and outputs:
  - <rec_dir>/fight_tracks.csv      Frame-by-frame arena tracks + synced IMU + YOLO scores
  - <rec_dir>/fight_analysis.json   Full physics, vision, and LoRa telemetry metrics
  - <plot_out>                      Multi-panel combat telemetry & arena trajectory figure
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

os.environ.setdefault("YOLO_OFFLINE", "1")
os.environ.setdefault("YOLO_AUTOINSTALL", "false")

import cv2
import numpy as np
from scipy.signal import savgol_filter

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "scripts"))
from test_exports import queue_files
DASH_DIR = REPO_ROOT / "nemesis_dashboard"
for p in (str(DASH_DIR), str(REPO_ROOT / "auton_training")):
    if p not in sys.path:
        sys.path.insert(0, p)

from utils.homography import Homography  # noqa: E402
from vision.yolo import YoloDetector  # noqa: E402

FT_TO_M = 0.3048
FT_TO_MPH = 3600.0 / 5280.0
M_TO_FT = 1.0 / 0.3048
G_MPS2 = 9.80665
G_FTS2 = G_MPS2 * M_TO_FT


def load_sane_imu(imu_csv: Path, t0: float) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    rows = list(csv.DictReader(imu_csv.open("r", encoding="utf-8")))
    sane: List[Dict[str, Any]] = []
    corrupt = 0
    imu_fault = 0
    reboots = 0
    prev_dev: Optional[int] = None
    for r in rows:
        try:
            t_rel = float(r["t"]) - t0
            dev = int(r["dev_ts_ms"])
            ok = int(r["imu_ok"]) == 1
            qw, qx, qy, qz = float(r["qw"]), float(r["qx"]), float(r["qy"]), float(r["qz"])
            gx, gy, gz = float(r["gx"]), float(r["gy"]), float(r["gz"])
            ax, ay, az = float(r["ax"]), float(r["ay"]), float(r["az"])
            yaw_deg = float(r["yaw_deg"])
        except Exception:
            corrupt += 1
            continue
        if not ok:
            imu_fault += 1
            continue
        vals = (t_rel, qw, qx, qy, qz, gx, gy, gz, ax, ay, az, yaw_deg)
        qn = math.sqrt(qw * qw + qx * qx + qy * qy + qz * qz)
        if (
            not all(math.isfinite(v) for v in vals)
            or abs(qn - 1.0) > 0.15
            or abs(gz) > 30.0
            or abs(gx) > 30.0
            or abs(gy) > 30.0
            or abs(ax) > 200.0
            or abs(ay) > 200.0
            or abs(az) > 200.0
        ):
            corrupt += 1
            continue
        if prev_dev is not None and dev < prev_dev - 100:
            reboots += 1
        prev_dev = dev
        sane.append({
            "t": t_rel,
            "dev_ms": dev,
            "yaw_deg": yaw_deg,
            "gz": gz,
            "ax": ax,
            "ay": ay,
            "az": az,
            "a_xy_mps2": math.hypot(ax, ay),
            "a_xyz_g": math.sqrt(ax * ax + ay * ay + az * az) / G_MPS2,
        })
    sane.sort(key=lambda x: x["t"])
    meta = {
        "total_rows": len(rows),
        "sane_rows": len(sane),
        "corrupt_rf_rows": corrupt,
        "imu_fault_rows": imu_fault,
        "corrupt_pct": round(100.0 * corrupt / max(1, len(rows)), 2),
        "dev_ts_resets": reboots,
    }
    return sane, meta


def detect_lights_on_window(
    cap: cv2.VideoCapture,
    frames_t: np.ndarray,
    imu_sane: List[Dict[str, Any]],
) -> Tuple[float, float]:
    """Find the exact start/end of the live match (bright BattleBox lights + active motion)."""
    n = len(frames_t)
    # Sample frame brightness every 1.0 s from t=350s to end to find exact stage-lights-on moment
    bright: List[Tuple[float, float]] = []
    step = max(1, int(round(n / max(1.0, float(frames_t[-1] - frames_t[0])))))
    for i in range(0, n, step):
        t_rel = float(frames_t[i])
        if t_rel < 350.0:
            continue
        cap.set(cv2.CAP_PROP_POS_FRAMES, i)
        ok, frame = cap.read()
        if not ok:
            continue
        # Center floor ROI mean brightness
        h, w = frame.shape[:2]
        roi = frame[int(h * 0.25):int(h * 0.85), int(w * 0.20):int(w * 0.80)]
        bright.append((t_rel, float(roi.mean())))

    # Find when floor brightness jumps above 70% of peak (match lights ON)
    if bright:
        max_b = max(b for _, b in bright)
        min_b = min(b for _, b in bright)
        thresh = min_b + 0.55 * (max_b - min_b)
        on_times = [t for t, b in bright if b >= thresh]
        t_start = max(0.0, (on_times[0] - 5.0) if on_times else 460.0)
    else:
        t_start = 460.0

    # End when IMU/fight wraps up (last active IMU + 10s, capped at video end)
    active_imu = [r["t"] for r in imu_sane if r["t"] >= t_start and (abs(r["gz"]) > 0.4 or r["a_xy_mps2"] > 3.0)]
    t_end = min(float(frames_t[-1]), (max(active_imu) + 12.0) if active_imu else float(frames_t[-1]))
    return t_start, t_end


def run_analysis(rec_dir: Path, stride: int = 2, plot_out: Optional[Path] = None) -> Dict[str, Any]:
    frames_rows = list(csv.DictReader((rec_dir / "frames.csv").open("r", encoding="utf-8")))
    t0 = float(frames_rows[0]["t"])
    frames_t = np.array([float(r["t"]) - t0 for r in frames_rows], dtype=np.float64)

    imu_sane, imu_global_meta = load_sane_imu(rec_dir / "imu.csv", t0)

    ah = json.loads((DASH_DIR / "arena_homography.json").read_text(encoding="utf-8"))
    H = Homography([tuple(p) for p in ah["arena_points_ft"]], [], 0.0, lens=ah.get("lens"))
    H.compute([tuple(p) for p in ah["pixel_points"]])
    keep_out = ah.get("keep_out", [])

    cap = cv2.VideoCapture(str(rec_dir / "video.mp4"))
    t_start, t_end = detect_lights_on_window(cap, frames_t, imu_sane)
    i_start = int(np.searchsorted(frames_t, t_start))
    i_end = int(np.searchsorted(frames_t, t_end))
    print(f"[fight] Detected live match window: t={t_start:.1f}s .. {t_end:.1f}s ({t_end - t_start:.1f}s, frames {i_start}..{i_end})", flush=True)

    # Load newly fine-tuned TensorRT FP16 model at conf=0.25 so we can evaluate both 0.25 and 0.50!
    det = YoloDetector(
        model_path=str(DASH_DIR / "YOLO_models" / "all_fixes_1280.pt"),
        imgsz=1280,
        conf=0.25,
        use_tensorrt=True,
    )

    # Track 2 robots class-agnostically via nearest-neighbor Hungarian matching inside [0..48]^2
    # Track 0 initialized to the lower-Y (top-of-image) robot, Track 1 to the higher-Y (bottom-of-image) robot.
    # Later we verify which track is Nemesis by matching motion vs IMU!
    track_pos: List[Optional[Tuple[float, float]]] = [None, None]
    track_last_t: List[float] = [-999.0, -999.0]

    records: List[Dict[str, Any]] = []
    cap.set(cv2.CAP_PROP_POS_FRAMES, i_start)
    t_bench = time.perf_counter()
    processed = 0
    for fidx in range(i_start, min(i_end + 1, len(frames_t))):
        ok = cap.grab()
        if not ok:
            break
        if (fidx - i_start) % stride != 0:
            continue
        ok2, frame = cap.retrieve()
        if not ok2 or frame is None:
            continue

        t_rel = float(frames_t[fidx])
        raw_dets = det.detect(frame)
        # Project valid detections into arena [0..48] x [0..48]
        cands = []
        for d in raw_dets:
            p = H.pixel_to_arena(*d.center)
            if p is None:
                continue
            ax_ft, ay_ft = float(p[0]), float(p[1])
            if -2.0 <= ax_ft <= 50.0 and -2.0 <= ay_ft <= 50.0:
                cands.append((ax_ft, ay_ft, int(d.class_id), float(d.confidence)))

        # Deduplicate overlapping detections within 1.8 ft (keep highest conf)
        cands.sort(key=lambda c: -c[3])
        dedup = []
        for c in cands:
            if all(math.hypot(c[0] - k[0], c[1] - k[1]) >= 1.8 for k in dedup):
                dedup.append(c)

        # Initialize the two tracks on the first frame where 2 robots are cleanly separated (>= 4 ft)
        assigned: List[Optional[Tuple[float, float, int, float]]] = [None, None]
        if track_pos[0] is None and track_pos[1] is None:
            if len(dedup) >= 2:
                pair = sorted(dedup[:2], key=lambda c: c[1])  # [0]=smaller y (top of img), [1]=larger y (bottom of img)
                if math.hypot(pair[0][0] - pair[1][0], pair[0][1] - pair[1][1]) >= 4.0:
                    for k in (0, 1):
                        assigned[k] = pair[k]
                        track_pos[k] = (pair[k][0], pair[k][1])
                        track_last_t[k] = t_rel
        else:
            # Optimal 2-slot assignment (minimizing total distance, gated by max_jump)
            best_cost = 1e9
            best_pair: Tuple[Optional[int], Optional[int]] = (None, None)
            opts = [None] + list(range(min(len(dedup), 4)))
            for i0 in opts:
                for i1 in opts:
                    if i0 is not None and i0 == i1:
                        continue
                    cost = 0.0
                    ok_pair = True
                    for k, idx_c in ((0, i0), (1, i1)):
                        if idx_c is None:
                            cost += 12.0  # miss penalty
                        else:
                            dt = max(0.02, t_rel - track_last_t[k])
                            max_jump = min(14.0, 2.5 + 28.0 * dt)
                            dist = math.hypot(dedup[idx_c][0] - track_pos[k][0], dedup[idx_c][1] - track_pos[k][1])
                            if dist > max_jump:
                                ok_pair = False
                                break
                            cost += dist
                    if ok_pair and cost < best_cost:
                        best_cost = cost
                        best_pair = (i0, i1)
            for k in (0, 1):
                ic = best_pair[k]
                if ic is not None:
                    assigned[k] = dedup[ic]
                    track_pos[k] = (dedup[ic][0], dedup[ic][1])
                    track_last_t[k] = t_rel

        records.append({
            "frame": fidx,
            "t": t_rel,
            "n_raw": len(raw_dets),
            "n_dedup": len(dedup),
            "t0": assigned[0],
            "t1": assigned[1],
        })
        processed += 1

    cap.release()
    elapsed = time.perf_counter() - t_bench
    print(f"[fight] Processed {processed} frames in {elapsed:.1f}s ({processed/elapsed:.1f} FPS incl. decode)", flush=True)

    # Interpolate each track on uniform 30 Hz grid to compute smooth velocity & acceleration
    t_arr = np.array([r["t"] for r in records], dtype=np.float64)

    def _extract_kinematics(slot_key: str) -> Dict[str, Any]:
        ts, xs, ys, clss, confs = [], [], [], [], []
        for r in records:
            v = r[slot_key]
            if v is not None:
                ts.append(r["t"])
                xs.append(v[0])
                ys.append(v[1])
                clss.append(v[2])
                confs.append(v[3])
        ts_a = np.asarray(ts, dtype=np.float64)
        xs_a = np.asarray(xs, dtype=np.float64)
        ys_a = np.asarray(ys, dtype=np.float64)
        dt_g = 1.0 / 30.0
        tg = np.arange(float(ts_a[0]), float(ts_a[-1]), dt_g) if len(ts_a) >= 10 else np.array([])
        if len(tg) >= 15:
            xg = np.interp(tg, ts_a, xs_a)
            yg = np.interp(tg, ts_a, ys_a)
            # Reject long interpolation gaps (>0.35s) from speed/accel stats
            valid_g = np.zeros(len(tg), dtype=bool)
            for j in range(len(ts_a) - 1):
                if ts_a[j + 1] - ts_a[j] <= 0.35:
                    valid_g |= (tg >= ts_a[j]) & (tg <= ts_a[j + 1])
            vx = savgol_filter(xg, 9, 2, deriv=1, delta=dt_g)
            vy = savgol_filter(yg, 9, 2, deriv=1, delta=dt_g)
            ax = savgol_filter(xg, 11, 2, deriv=2, delta=dt_g)
            ay = savgol_filter(yg, 11, 2, deriv=2, delta=dt_g)
            spd = np.hypot(vx, vy)
            acc = np.hypot(ax, ay)
            # Signed tangential acceleration (positive = accelerating, negative = braking)
            tang_a = np.where(spd > 1.0, (vx * ax + vy * ay) / np.maximum(spd, 1e-6), 0.0)
            # Filter crazy teleport glitches (> 35 ft/s or > 150 ft/s^2)
            ok_v = valid_g & (spd < 35.0)
            ok_a = valid_g & (spd < 35.0) & (acc < 150.0)
        else:
            xg = yg = vx = vy = spd = acc = tang_a = np.array([])
            ok_v = ok_a = np.array([], dtype=bool)
        return {
            "ts": ts_a, "xs": xs_a, "ys": ys_a, "clss": np.asarray(clss), "confs": np.asarray(confs),
            "tg": tg, "xg": xg, "yg": yg, "spd": spd, "acc": acc, "tang_a": tang_a,
            "ok_v": ok_v, "ok_a": ok_a,
            "start_xy": (float(xs_a[0]), float(ys_a[0])) if len(xs_a) else None,
        }

    k0 = _extract_kinematics("t0")
    k1 = _extract_kinematics("t1")

    # Identify which track is Nemesis by correlating camera acceleration magnitude against IMU |a_xy|!
    imu_fight = [r for r in imu_sane if t_start <= r["t"] <= t_end]
    imu_t = np.array([r["t"] for r in imu_fight], dtype=np.float64)
    imu_axy_ft = np.array([r["a_xy_mps2"] * M_TO_FT for r in imu_fight], dtype=np.float64)
    imu_gz = np.array([r["gz"] for r in imu_fight], dtype=np.float64)

    def _imu_corr(kin: Dict[str, Any]) -> float:
        if len(imu_t) < 20 or len(kin["tg"]) < 20:
            return 0.0
        a_cam_at_imu = np.interp(imu_t, kin["tg"], kin["acc"])
        ok = np.isfinite(a_cam_at_imu) & (imu_axy_ft < 120.0) & (a_cam_at_imu < 120.0)
        if ok.sum() < 20 or np.std(a_cam_at_imu[ok]) < 1e-3 or np.std(imu_axy_ft[ok]) < 1e-3:
            return 0.0
        return float(np.corrcoef(a_cam_at_imu[ok], imu_axy_ft[ok])[0, 1])

    c0 = _imu_corr(k0)
    c1 = _imu_corr(k1)
    # Also check class-1 votes on each track
    cls1_0 = int(np.sum(k0["clss"] == 1))
    cls1_1 = int(np.sum(k1["clss"] == 1))
    print(f"[fight] Track 0 (start {k0['start_xy']}): IMU accel corr={c0:+.3f}, YOLO cls1 votes={cls1_0}/{len(k0['clss'])}", flush=True)
    print(f"[fight] Track 1 (start {k1['start_xy']}): IMU accel corr={c1:+.3f}, YOLO cls1 votes={cls1_1}/{len(k1['clss'])}", flush=True)

    # Bottom-start (larger y, Track 1) is Nemesis visually from fight_sample_grid.jpg; confirm with IMU corr / cls1
    nem_slot = "t1" if (c1 >= c0 or cls1_1 > cls1_0) else "t0"
    opp_slot = "t0" if nem_slot == "t1" else "t1"
    kn = k1 if nem_slot == "t1" else k0
    ko = k0 if nem_slot == "t1" else k1
    print(f"[fight] Identified Nemesis = {nem_slot} (start={kn['start_xy']}), Opponent = {opp_slot} (start={ko['start_xy']})", flush=True)

    # Compute comprehensive statistics
    def _kin_stats(kin: Dict[str, Any], name: str) -> Dict[str, Any]:
        sp = kin["spd"][kin["ok_v"]] if len(kin["spd"]) else np.array([])
        ac = kin["acc"][kin["ok_a"]] if len(kin["acc"]) else np.array([])
        ta = kin["tang_a"][kin["ok_a"]] if len(kin["tang_a"]) else np.array([])
        pos_ta = ta[ta > 1.0]
        neg_ta = -ta[ta < -1.0]
        confs = kin["confs"]
        clss = kin["clss"]
        n_tot = len(records)
        # Longest gap between detections
        gaps = np.diff(kin["ts"]) if len(kin["ts"]) >= 2 else np.array([0.0])
        travel = float(np.sum(np.hypot(np.diff(kin["xs"]), np.diff(kin["ys"])))) if len(kin["xs"]) >= 2 else 0.0
        return {
            "name": name,
            "start_xy_ft": [round(v, 2) for v in kin["start_xy"]] if kin["start_xy"] else None,
            "detected_frames_conf25": len(confs),
            "detect_rate_conf25_pct": round(100.0 * len(confs) / max(1, n_tot), 1),
            "detect_rate_conf50_pct": round(100.0 * int(np.sum(confs >= 0.50)) / max(1, n_tot), 1),
            "cls1_nemesis_pct": round(100.0 * float(np.mean(clss == 1)), 1) if len(clss) else 0.0,
            "cls0_robot_pct": round(100.0 * float(np.mean(clss == 0)), 1) if len(clss) else 0.0,
            "median_conf": round(float(np.median(confs)), 3) if len(confs) else 0.0,
            "max_dropout_s": round(float(np.max(gaps)), 3) if len(gaps) else 0.0,
            "total_travel_ft": round(travel, 1),
            "speed_peak_fts": round(float(np.percentile(sp, 99.5)), 2) if len(sp) else 0.0,
            "speed_max_fts": round(float(np.max(sp)), 2) if len(sp) else 0.0,
            "speed_p95_fts": round(float(np.percentile(sp, 95)), 2) if len(sp) else 0.0,
            "speed_mean_fts": round(float(np.mean(sp)), 2) if len(sp) else 0.0,
            "speed_peak_mps": round(float(np.percentile(sp, 99.5)) * FT_TO_M, 2) if len(sp) else 0.0,
            "speed_peak_mph": round(float(np.percentile(sp, 99.5)) * FT_TO_MPH, 1) if len(sp) else 0.0,
            "accel_peak_fts2": round(float(np.percentile(pos_ta, 98)), 1) if len(pos_ta) else 0.0,
            "accel_peak_g": round(float(np.percentile(pos_ta, 98)) / G_FTS2, 2) if len(pos_ta) else 0.0,
            "brake_peak_fts2": round(float(np.percentile(neg_ta, 98)), 1) if len(neg_ta) else 0.0,
            "brake_peak_g": round(float(np.percentile(neg_ta, 98)) / G_FTS2, 2) if len(neg_ta) else 0.0,
            "total_accel_p99_fts2": round(float(np.percentile(ac, 99)), 1) if len(ac) else 0.0,
        }

    nem_stats = _kin_stats(kn, "nemesis")
    opp_stats = _kin_stats(ko, "opponent")

    # IMU combat stats (inside fight window)
    imu_gaps = np.diff(imu_t) if len(imu_t) >= 2 else np.array([])
    # Angular accel from consecutive clean IMU samples (dt <= 0.15s)
    alphas = []
    for j in range(1, len(imu_fight)):
        dt = imu_fight[j]["t"] - imu_fight[j - 1]["t"]
        if 0.02 <= dt <= 0.12:
            alphas.append(abs(imu_fight[j]["gz"] - imu_fight[j - 1]["gz"]) / dt)
    alphas_a = np.asarray(alphas, dtype=np.float64)

    # Top impact spikes (distinct > 1.5s apart)
    impacts = []
    if len(imu_fight):
        ordered_imp = sorted(imu_fight, key=lambda r: -r["a_xyz_g"])
        for r in ordered_imp:
            if r["a_xyz_g"] < 2.5:
                break
            if all(abs(r["t"] - ex["t_s"]) >= 2.0 for ex in impacts):
                # Estimate robot separation at impact time
                sep = None
                if len(kn["tg"]) and len(ko["tg"]):
                    nx = float(np.interp(r["t"], kn["tg"], kn["xg"]))
                    ny = float(np.interp(r["t"], kn["tg"], kn["yg"]))
                    ox = float(np.interp(r["t"], ko["tg"], ko["xg"]))
                    oy = float(np.interp(r["t"], ko["tg"], ko["yg"]))
                    sep = round(math.hypot(nx - ox, ny - oy), 2)
                impacts.append({
                    "t_s": round(r["t"], 2),
                    "a_xyz_g": round(r["a_xyz_g"], 2),
                    "a_xy_g": round(r["a_xy_mps2"] / G_MPS2, 2),
                    "gz_rps": round(r["gz"], 2),
                    "sep_ft": sep,
                })
                if len(impacts) >= 8:
                    break
        impacts.sort(key=lambda x: x["t_s"])

    imu_combat_stats = {
        "packets_in_fight": len(imu_fight),
        "effective_hz": round(len(imu_fight) / max(1.0, t_end - t_start), 2),
        "max_gap_s": round(float(np.max(imu_gaps)), 2) if len(imu_gaps) else 0.0,
        "gaps_over_0_3s": int(np.sum(imu_gaps > 0.30)) if len(imu_gaps) else 0,
        "gaps_over_1_0s": int(np.sum(imu_gaps > 1.00)) if len(imu_gaps) else 0,
        "turn_rate_max_rps": round(float(np.max(np.abs(imu_gz))), 2) if len(imu_gz) else 0.0,
        "turn_rate_p99_rps": round(float(np.percentile(np.abs(imu_gz), 99)), 2) if len(imu_gz) else 0.0,
        "turn_rate_p95_rps": round(float(np.percentile(np.abs(imu_gz), 95)), 2) if len(imu_gz) else 0.0,
        "turn_rate_p99_dps": round(math.degrees(float(np.percentile(np.abs(imu_gz), 99))), 1) if len(imu_gz) else 0.0,
        "alpha_p95_rps2": round(float(np.percentile(alphas_a, 95)), 1) if len(alphas_a) else 0.0,
        "alpha_p99_rps2": round(float(np.percentile(alphas_a, 99)), 1) if len(alphas_a) else 0.0,
        "peak_impact_g": round(float(max((r["a_xyz_g"] for r in imu_fight), default=0.0)), 2),
        "imu_cam_accel_corr": round(max(c0, c1), 3),
        "top_impacts": impacts,
    }

    # Compare vs RL simulator training ranges (auton_training/config.py)
    import config as sim_cfg
    v_sim_lo = sim_cfg.V_MAX_FT * sim_cfg.SAW_DR["v_max"][0]
    v_sim_hi = sim_cfg.V_MAX_FT * sim_cfg.SAW_DR["v_max"][1]
    yaw_sim_lo = sim_cfg.YAW_RATE_MAX * sim_cfg.SAW_DR["yaw"][0]
    yaw_sim_hi = sim_cfg.YAW_RATE_MAX * sim_cfg.SAW_DR["yaw"][1]
    acc_sim_lo = sim_cfg.A_LONG_MAX_FT * sim_cfg.SAW_DR["grip"][0]
    acc_sim_hi = sim_cfg.A_LONG_MAX_FT * sim_cfg.SAW_DR["grip"][1]
    alp_sim_lo = sim_cfg.ALPHA_MAX_RPS2 * sim_cfg.SAW_DR["alpha"][0]
    alp_sim_hi = sim_cfg.ALPHA_MAX_RPS2 * sim_cfg.SAW_DR["alpha"][1]
    sim_compare = {
        "v_max_ft_s": {"real_peak": nem_stats["speed_peak_fts"], "sim_range": [round(v_sim_lo, 1), round(v_sim_hi, 1)]},
        "yaw_rate_rps": {"real_p99": imu_combat_stats["turn_rate_p99_rps"], "real_max": imu_combat_stats["turn_rate_max_rps"], "sim_range": [round(yaw_sim_lo, 2), round(yaw_sim_hi, 2)]},
        "accel_ft_s2": {"real_p98": nem_stats["accel_peak_fts2"], "sim_range": [round(acc_sim_lo, 1), round(acc_sim_hi, 1)]},
        "alpha_rps2": {"real_p95": imu_combat_stats["alpha_p95_rps2"], "sim_range": [round(alp_sim_lo, 1), round(alp_sim_hi, 1)]},
    }

    # Write fight_tracks.csv (ready to join with Zorro CSV whenever recorded)
    tracks_csv = rec_dir / "fight_tracks.csv"
    with tracks_csv.open("w", encoding="utf-8", newline="") as fh:
        w = csv.writer(fh)
        w.writerow([
            "frame", "t_rel_s", "nem_x_ft", "nem_y_ft", "nem_cls", "nem_conf",
            "opp_x_ft", "opp_y_ft", "opp_cls", "opp_conf", "sep_ft",
            "imu_gz_rps", "imu_yaw_deg", "imu_axy_g",
        ])
        for r in records:
            tn = r[nem_slot]
            to = r[opp_slot]
            sep = math.hypot(tn[0] - to[0], tn[1] - to[1]) if (tn and to) else float("nan")
            gz_v = float(np.interp(r["t"], imu_t, imu_gz)) if len(imu_t) else float("nan")
            ax_v = float(np.interp(r["t"], imu_t, imu_axy_ft / G_FTS2)) if len(imu_t) else float("nan")
            yw_v = float(np.interp(r["t"], imu_t, [x["yaw_deg"] for x in imu_fight])) if len(imu_t) else float("nan")
            w.writerow([
                r["frame"], f"{r['t']:.4f}",
                f"{tn[0]:.3f}" if tn else "", f"{tn[1]:.3f}" if tn else "", tn[2] if tn else "", f"{tn[3]:.3f}" if tn else "",
                f"{to[0]:.3f}" if to else "", f"{to[1]:.3f}" if to else "", to[2] if to else "", f"{to[3]:.3f}" if to else "",
                f"{sep:.3f}" if math.isfinite(sep) else "",
                f"{gz_v:.4f}" if math.isfinite(gz_v) else "",
                f"{yw_v:.2f}" if math.isfinite(yw_v) else "",
                f"{ax_v:.3f}" if math.isfinite(ax_v) else "",
            ])

    summary = {
        "recording_dir": str(rec_dir),
        "fight_window_s": [round(t_start, 2), round(t_end, 2)],
        "fight_duration_s": round(t_end - t_start, 1),
        "frames_analyzed": processed,
        "stride": stride,
        "nemesis": nem_stats,
        "opponent": opp_stats,
        "imu_global": imu_global_meta,
        "imu_combat": imu_combat_stats,
        "sim_comparison": sim_compare,
    }
    (rec_dir / "fight_analysis.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")

    # Generate high-res 4-panel visual telemetry plot
    if plot_out is not None:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        from matplotlib.patches import Rectangle

        plt.rcParams.update({
            "figure.facecolor": "#0b0e14",
            "axes.facecolor": "#121722",
            "axes.edgecolor": "#2a3548",
            "axes.labelcolor": "#cbd5e1",
            "xtick.color": "#94a3b8",
            "ytick.color": "#94a3b8",
            "text.color": "#e2e8f0",
            "grid.color": "#1e293b",
        })
        fig, axes = plt.subplots(2, 2, figsize=(16, 10))
        ax_map, ax_spd, ax_imu, ax_vis = axes[0, 0], axes[0, 1], axes[1, 0], axes[1, 1]

        # Panel 1: 2D BattleBox Arena Trajectory + Painted Keep-Out Walls
        for x0, x1, y0, y1 in keep_out:
            ax_map.add_patch(Rectangle((x0, y0), x1 - x0, y1 - y0, facecolor="#ef4444", alpha=0.22, edgecolor="#f87171", lw=0.6))
        if len(ko["xs"]):
            ax_map.plot(ko["xs"], ko["ys"], color="#ff6b2b", lw=1.2, alpha=0.75, label=f"Opponent ({opp_stats['total_travel_ft']:.0f} ft)")
            ax_map.scatter([ko["xs"][0]], [ko["ys"][0]], color="#ff6b2b", s=70, marker="s", zorder=5)
        if len(kn["xs"]):
            ax_map.plot(kn["xs"], kn["ys"], color="#00f5a0", lw=1.6, alpha=0.9, label=f"Nemesis ({nem_stats['total_travel_ft']:.0f} ft)")
            ax_map.scatter([kn["xs"][0]], [kn["ys"][0]], color="#00f5a0", s=80, marker="^", zorder=5)
        ax_map.set_xlim(0, 48); ax_map.set_ylim(0, 48); ax_map.set_aspect("equal")
        ax_map.set_xlabel("Arena X (ft)"); ax_map.set_ylabel("Arena Y (ft)")
        ax_map.set_title("1. BattleBox Trajectories & Painted Walls (0.069 ft Homography)")
        ax_map.grid(True, alpha=0.5); ax_map.legend(loc="upper right", facecolor="#0b0e14", edgecolor="#334155")

        # Panel 2: Linear Speed Timeline (Nemesis vs Opponent + Sim Range)
        if len(kn["tg"]):
            ax_spd.plot(kn["tg"] - t_start, np.where(kn["ok_v"], kn["spd"], np.nan), color="#00f5a0", lw=1.4, label=f"Nemesis (peak {nem_stats['speed_peak_fts']} ft/s)")
        if len(ko["tg"]):
            ax_spd.plot(ko["tg"] - t_start, np.where(ko["ok_v"], ko["spd"], np.nan), color="#ff6b2b", lw=1.1, alpha=0.75, label=f"Opponent (peak {opp_stats['speed_peak_fts']} ft/s)")
        ax_spd.axhspan(v_sim_lo, v_sim_hi, color="#38bdf8", alpha=0.10, label=f"Sim v_max DR [{v_sim_lo:.1f}–{v_sim_hi:.1f}]")
        ax_spd.set_xlabel("Fight Time (s)"); ax_spd.set_ylabel("Linear Speed (ft/s)")
        ax_spd.set_title("2. Combat Speed Profile (Homography)")
        ax_spd.set_ylim(0, max(25.0, nem_stats["speed_peak_fts"] + 3.0))
        ax_spd.grid(True, alpha=0.5); ax_spd.legend(loc="upper right", facecolor="#0b0e14", edgecolor="#334155")

        # Panel 3: IMU Turn Rate & Impact Acceleration + LoRa Dropout Gaps
        if len(imu_t):
            ax_imu.plot(imu_t - t_start, imu_gz, color="#38bdf8", lw=1.1, label=f"IMU gyro_z (p99={imu_combat_stats['turn_rate_p99_rps']} rad/s)")
            ax_imu2 = ax_imu.twinx()
            ax_imu2.plot(imu_t - t_start, [r["a_xyz_g"] for r in imu_fight], color="#f59e0b", lw=0.9, alpha=0.75, label=f"Impact |a| (peak {imu_combat_stats['peak_impact_g']} g)")
            ax_imu2.set_ylabel("Linear Accel |a| (g)", color="#f59e0b")
            ax_imu2.tick_params(axis="y", colors="#f59e0b")
            # Shade LoRa dropout gaps > 0.5 s
            for j in range(1, len(imu_t)):
                if imu_t[j] - imu_t[j - 1] > 0.5:
                    ax_imu.axvspan(imu_t[j - 1] - t_start, imu_t[j] - t_start, color="#ef4444", alpha=0.22)
        ax_imu.set_xlabel("Fight Time (s)"); ax_imu.set_ylabel("Yaw Rate gz (rad/s)", color="#38bdf8")
        ax_imu.set_title(f"3. Live IMU Turn Rate, Impacts & LoRa Dropouts ({imu_combat_stats['effective_hz']} Hz, red = >0.5s gap)")
        ax_imu.grid(True, alpha=0.5)
        ax_imu.legend(loc="upper left", facecolor="#0b0e14", edgecolor="#334155")

        # Panel 4: YOLO Detection Confidence & Class ID on Nemesis vs Opponent
        if len(kn["ts"]):
            is_nem = kn["clss"] == 1
            ax_vis.scatter(kn["ts"][is_nem] - t_start, kn["confs"][is_nem], s=10, color="#00f5a0", alpha=0.8, label=f"Nemesis -> cls1 ({nem_stats['cls1_nemesis_pct']}%)")
            ax_vis.scatter(kn["ts"][~is_nem] - t_start, kn["confs"][~is_nem], s=10, color="#f43f5e", alpha=0.65, label=f"Nemesis -> cls0 ({nem_stats['cls0_robot_pct']}%)")
        if len(ko["ts"]):
            ax_vis.scatter(ko["ts"] - t_start, ko["confs"], s=6, color="#ff6b2b", alpha=0.35, label=f"Opponent det ({opp_stats['detect_rate_conf50_pct']}% @ 0.50)")
        ax_vis.axhline(0.50, color="#94a3b8", ls="--", lw=1.0, label="Dashboard conf=0.50")
        ax_vis.set_xlabel("Fight Time (s)"); ax_vis.set_ylabel("YOLO Confidence")
        ax_vis.set_ylim(0.2, 1.02)
        ax_vis.set_title("4. Live Match Vision Audit (Black-Wedge Armor Domain Shift)")
        ax_vis.grid(True, alpha=0.5); ax_vis.legend(loc="lower right", facecolor="#0b0e14", edgecolor="#334155", fontsize=8)

        fig.suptitle(
            f"Nemesis Real BattleBox Fight Analysis — {rec_dir.name}  ({t_end - t_start:.0f}s active match | "
            f"Nemesis peak {nem_stats['speed_peak_fts']} ft/s, {imu_combat_stats['turn_rate_p99_rps']} rad/s, {imu_combat_stats['peak_impact_g']}g impact)",
            fontsize=13, fontweight="bold", y=0.98,
        )
        fig.tight_layout(rect=(0, 0, 1, 0.95))
        plot_out.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(str(plot_out), dpi=130)
        plt.close(fig)
        print(f"[fight] Saved plot -> {plot_out}", flush=True)

    return summary


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("rec_dir", type=Path)
    ap.add_argument("--stride", type=int, default=2, help="Process every Nth frame (default 2 = ~47 Hz)")
    ap.add_argument("--plot", type=Path, default=None, help="Output PNG plot path")
    args = ap.parse_args()
    summary = run_analysis(args.rec_dir, stride=args.stride, plot_out=args.plot)
    files = [args.rec_dir / "fight_tracks.csv", args.rec_dir / "fight_analysis.json"]
    if args.plot is not None:
        files.append(args.plot)
    queue_files("camera", args.rec_dir, files)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
