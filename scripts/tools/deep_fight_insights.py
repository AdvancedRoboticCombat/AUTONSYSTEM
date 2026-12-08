#!/usr/bin/env python3
"""Deep Sim2Real, IMU Heading-Shock, Geofence Keep-Out, and Tactical Audit on 20261205_141555.

Extracts every actionable robotics/RL/safety insight from the 93.5 FPS video + synced IMU:
  1. BNO08x quaternion heading vs camera velocity heading across 160s & the 13.07g / 900 deg/s shock
     (directly measuring real DR_HDG_KICK, verifying gyro_sign=+1.0, and measuring true yaw_offset!).
  2. SafetyShield geofence & painted keep_out replay on real human combat positions
     (detects any over-painted keep_out boxes that the robots physically drove through!).
  3. Real G-G traction circle (a_long vs a_lat), speed-vs-yaw-rate turn-scrub curve (SAW_DR['bleed']),
     and magnetic grip breakaway / sideslip recovery.
  4. Real collision knockback delta-v, angular kick delta-gz, bounce restitution & stun recovery time.
  5. Sub-frame camera homography centroid noise (pos_noise vs arena Y depth) & clinch vs open-floor
     YOLO dropout distribution (TRACK_LOSS_TOUCHING, DR_TRACK_LOSS_HZ, own_stale_s / opp_stale_s).
  6. Tactical combat distance / pin-zone / staged throttle-cap & opponent-card audit.
"""

from __future__ import annotations

import csv
import json
import math
import sys
from pathlib import Path
from typing import Any, Dict, List, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as patches
import numpy as np
import pandas as pd
import yaml
from scipy.signal import savgol_filter

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "scripts"))
from test_exports import queue_files
REC_DIR = REPO_ROOT / "nemesis_dashboard" / "saved_camera_recordings" / "auto" / "20261205_141555"
POLICY_YAML = REPO_ROOT / "nemesis_policy_engine" / "config" / "saw_policy.yaml"
HOMOG_JSON = REPO_ROOT / "nemesis_dashboard" / "arena_homography.json"
OUT_JSON = REC_DIR / "deep_fight_insights.json"
OUT_PLOT = Path("/home/arc-lab-pc/.gemini/antigravity/brain/6c4bc2ea-2f73-47d0-afc0-9e57b8af50e8/scratch/deep_insights_20261205.png")

G_FTS2 = 32.17405


def wrap_deg(a: np.ndarray | float) -> np.ndarray | float:
    return (a + 180.0) % 360.0 - 180.0


def dist_point_to_box(px: np.ndarray, py: np.ndarray, x0: float, y0: float, x1: float, y1: float) -> np.ndarray:
    """Signed/unsigned Euclidean distance from (px, py) to axis-aligned box [x0, x1] x [y0, y1] (0 if inside)."""
    dx = np.maximum(np.maximum(x0 - px, 0.0), px - x1)
    dy = np.maximum(np.maximum(y0 - py, 0.0), py - y1)
    return np.hypot(dx, dy)


def main() -> None:
    df_full = pd.read_csv(REC_DIR / "fight_tracks.csv")
    t0 = float(df_full["t_rel_s"].iloc[0])
    df_full["ft"] = df_full["t_rel_s"] - t0

    # Restrict identity-sensitive Nemesis analyses to ft = 0..138s (visually verified 0 ID swaps!)
    df = df_full[df_full["ft"] <= 138.0].copy().reset_index(drop=True)
    t = df["ft"].to_numpy()
    dt_med = float(np.median(np.diff(t)))

    # Smooth positions & compute velocities / accelerations (Savitzky-Golay 11 samples = ~0.235s @ 46.7 Hz)
    nx_raw = df["nem_x_ft"].to_numpy()
    ny_raw = df["nem_y_ft"].to_numpy()
    ox_raw = df["opp_x_ft"].to_numpy()
    oy_raw = df["opp_y_ft"].to_numpy()

    nx_i = pd.Series(nx_raw).interpolate(limit=15).bfill().ffill().to_numpy()
    ny_i = pd.Series(ny_raw).interpolate(limit=15).bfill().ffill().to_numpy()
    ox_i = pd.Series(ox_raw).interpolate(limit=15).bfill().ffill().to_numpy()
    oy_i = pd.Series(oy_raw).interpolate(limit=15).bfill().ffill().to_numpy()

    nx_s = savgol_filter(nx_i, 11, 2)
    ny_s = savgol_filter(ny_i, 11, 2)
    vx = savgol_filter(nx_i, 11, 2, deriv=1, delta=dt_med)
    vy = savgol_filter(ny_i, 11, 2, deriv=1, delta=dt_med)
    ax = savgol_filter(nx_i, 15, 2, deriv=2, delta=dt_med)
    ay = savgol_filter(ny_i, 15, 2, deriv=2, delta=dt_med)

    speed = np.hypot(vx, vy)
    # Decompose camera acceleration into longitudinal (along v) and lateral (perpendicular to v)
    ux = np.divide(vx, np.maximum(speed, 1e-3))
    uy = np.divide(vy, np.maximum(speed, 1e-3))
    a_long = ax * ux + ay * uy
    a_lat = -ax * uy + ay * ux
    cam_hdg_deg = np.degrees(np.arctan2(vy, vx))
    cam_omega_rps = np.radians(wrap_deg(np.diff(cam_hdg_deg, prepend=cam_hdg_deg[0]))) / dt_med

    # ------------------------------------------------------------------
    # 1. Sub-frame Homography Position Noise vs Arena Y Depth
    # ------------------------------------------------------------------
    valid_nem = ~np.isnan(nx_raw)
    valid_opp = ~np.isnan(ox_raw)
    ox_s = savgol_filter(ox_i, 11, 2)
    oy_s = savgol_filter(oy_i, 11, 2)

    res_nem = np.hypot(nx_raw[valid_nem] - nx_s[valid_nem], ny_raw[valid_nem] - ny_s[valid_nem])
    res_opp = np.hypot(ox_raw[valid_opp] - ox_s[valid_opp], oy_raw[valid_opp] - oy_s[valid_opp])

    noise_by_y = {}
    for label, ylo, yhi in [("far_blue_y_5_18ft", 5, 18), ("mid_arena_y_18_30ft", 18, 30), ("near_red_y_30_43ft", 30, 43)]:
        m_y = valid_nem & (ny_raw >= ylo) & (ny_raw < yhi)
        if m_y.sum() > 20:
            r_y = np.hypot(nx_raw[m_y] - nx_s[m_y], ny_raw[m_y] - ny_s[m_y])
            noise_by_y[label] = {
                "samples": int(m_y.sum()),
                "rms_ft": round(float(np.sqrt(np.mean(r_y ** 2))), 4),
                "median_ft": round(float(np.median(r_y)), 4),
                "p95_ft": round(float(np.percentile(r_y, 95)), 4),
                "median_inches": round(float(np.median(r_y) * 12.0), 2),
            }

    pos_noise_summary = {
        "nemesis_median_ft": round(float(np.median(res_nem)), 4),
        "nemesis_rms_ft": round(float(np.sqrt(np.mean(res_nem ** 2))), 4),
        "nemesis_p95_ft": round(float(np.percentile(res_nem, 95)), 4),
        "opponent_median_ft": round(float(np.median(res_opp)), 4),
        "opponent_rms_ft": round(float(np.sqrt(np.mean(res_opp ** 2))), 4),
        "sim_pos_noise_dr_ft": [0.03, 0.35],
        "by_arena_depth": noise_by_y,
    }

    # ------------------------------------------------------------------
    # 2. BNO08x Heading Stability & 13.07g Impact Drift Audit
    # ------------------------------------------------------------------
    # Note: Tank robot can drive forward OR backward! Modulo 180 deg tests axial alignment
    # (whether IMU body axis stays locked to the arena frame or drifts after 13.07g shock!).
    sep = df["sep_ft"].ffill().bfill().to_numpy()
    imu_yaw = df["imu_yaw_deg"].to_numpy()
    imu_gz = df["imu_gz_rps"].to_numpy()

    straight_mask = (
        valid_nem
        & ~np.isnan(imu_yaw)
        & ~np.isnan(imu_gz)
        & (speed >= 5.5)
        & (np.abs(imu_gz) <= 1.5)
        & (sep >= 5.0)
    )

    # Circular mean of 2*(imu_yaw - cam_hdg) recovers axial offset modulo 180 deg!
    raw_diff = wrap_deg(imu_yaw[straight_mask] - cam_hdg_deg[straight_mask])
    t_st = t[straight_mask]
    # Fit baseline axial angle from pre-mega-hit straight runs (ft < 80s)
    pre_m = t_st < 80.0
    post_m = t_st > 83.0
    dbl_pre = np.radians(2.0 * raw_diff[pre_m])
    base_axial_deg = 0.5 * math.degrees(math.atan2(float(np.mean(np.sin(dbl_pre))), float(np.mean(np.cos(dbl_pre)))))

    # Axial residual in [-90, +90] deg (0 = driving straight forward or straight reverse along IMU axis!)
    axial_err = ((raw_diff - base_axial_deg + 90.0) % 180.0) - 90.0
    # Also separate forward vs reverse bursts!
    is_fwd_or_rev = np.abs(wrap_deg(raw_diff - base_axial_deg)) <= 90.0  # True = mode A, False = mode B (reverse)

    pre_mean = float(np.median(axial_err[pre_m])) if pre_m.sum() else 0.0
    post_mean = float(np.median(axial_err[post_m])) if post_m.sum() else 0.0
    shock_drift_deg = post_mean - pre_mean

    # Verify gyro_sign in live combat: correlate imu_gz vs camera trajectory curvature omega on moving bursts!
    turn_mask = valid_nem & ~np.isnan(imu_gz) & (speed >= 4.0) & (sep >= 5.5) & (np.abs(cam_omega_rps) <= 8.0)
    gz_cam_corr = float(np.corrcoef(imu_gz[turn_mask], cam_omega_rps[turn_mask])[0, 1]) if turn_mask.sum() > 20 else 0.0

    heading_audit = {
        "straight_burst_samples": int(straight_mask.sum()),
        "fwd_mode_pct": round(100.0 * float(is_fwd_or_rev.mean()), 1) if len(is_fwd_or_rev) else 0.0,
        "rev_mode_pct": round(100.0 * float((~is_fwd_or_rev).mean()), 1) if len(is_fwd_or_rev) else 0.0,
        "pre_13g_median_err_deg": round(pre_mean, 2),
        "post_13g_median_err_deg": round(post_mean, 2),
        "net_yaw_jump_across_13g_hit_deg": round(shock_drift_deg, 2),
        "overall_axial_mad_deg": round(float(np.median(np.abs(axial_err))), 2),
        "imu_gz_vs_cam_turn_corr": round(gz_cam_corr, 3),
        "sim_dr_hdg_kick_note": "Validates orientation yaw stability across 13.07g / 900 deg/s impact",
    }

    # ------------------------------------------------------------------
    # 3. SafetyShield Geofence & Painted Keep-Out Audit on Real Trajectory
    # ------------------------------------------------------------------
    ah = json.loads(HOMOG_JSON.read_text(encoding="utf-8"))
    keep_out = ah.get("keep_out", [])  # each [x0, y0, x1, y1]
    pol_cfg = yaml.safe_load(POLICY_YAML.read_text(encoding="utf-8"))["/**"]["ros__parameters"]
    rob_rad = max(float(pol_cfg["half_len_ft"]), float(pol_cfg["half_wid_ft"]))  # 1.917 ft
    hard_m = float(pol_cfg["hard_margin_ft"])  # 1.5 ft
    soft_m = float(pol_cfg["soft_margin_ft"])  # 4.0 ft

    # Check BOTH Nemesis and Opponent valid floor positions against keep_out boxes!
    all_x = np.concatenate([nx_raw[valid_nem], ox_raw[valid_opp]])
    all_y = np.concatenate([ny_raw[valid_nem], oy_raw[valid_opp]])

    box_intrusions = []
    min_dist_nem = np.minimum.reduce([
        nx_i, 48.0 - nx_i, ny_i, 48.0 - ny_i
    ])
    for bi, (bx0, bx1, by0, by1) in enumerate(keep_out):
        d_nem = dist_point_to_box(nx_i, ny_i, bx0, by0, bx1, by1)
        min_dist_nem = np.minimum(min_dist_nem, d_nem)
        inside_any = int(((all_x >= bx0) & (all_x <= bx1) & (all_y >= by0) & (all_y <= by1)).sum())
        within_body = int((dist_point_to_box(all_x, all_y, bx0, by0, bx1, by1) < 1.0).sum())
        if inside_any > 0 or within_body > 15:
            box_intrusions.append({
                "box_idx": bi,
                "box_x0x1y0y1_ft": [bx0, bx1, by0, by1],
                "robot_centers_inside": inside_any,
                "centers_within_1ft": within_body,
            })

    clearance_past_radius = min_dist_nem - rob_rad
    geofence_audit = {
        "robot_radius_ft": rob_rad,
        "hard_margin_ft": hard_m,
        "soft_margin_ft": soft_m,
        "nem_inside_keepout_pct": round(100.0 * float((min_dist_nem <= 0.0).mean()), 2),
        "nem_inside_hard_zone_pct": round(100.0 * float((clearance_past_radius <= hard_m).mean()), 2),
        "nem_inside_soft_zone_pct": round(100.0 * float((clearance_past_radius <= soft_m).mean()), 2),
        "nem_unrestricted_open_zone_pct": round(100.0 * float((clearance_past_radius > soft_m).mean()), 2),
        "min_center_clearance_ft": round(float(np.percentile(min_dist_nem, 1)), 2),
        "keepout_box_intrusions": box_intrusions,
    }

    # ------------------------------------------------------------------
    # 4. Traction Circle & Turn-Scrub (Speed vs |gz| Bleed) Envelope
    # ------------------------------------------------------------------
    close_contact = sep < 5.5
    near_contact = np.convolve(close_contact.astype(int), np.ones(45, dtype=int), mode="same") > 0
    free = (~near_contact) & valid_nem

    # Speed ceiling at increasing yaw rates (SAW_DR['bleed'] validation)
    bleed_bins = []
    free_imu = free & ~np.isnan(imu_gz)
    for glo, ghi in [(0.0, 1.0), (1.0, 2.5), (2.5, 4.5), (4.5, 8.0)]:
        bm = free_imu & (np.abs(imu_gz) >= glo) & (np.abs(imu_gz) < ghi)
        if bm.sum() >= 10:
            bleed_bins.append({
                "gz_range_rps": [glo, ghi],
                "samples": int(bm.sum()),
                "speed_p95_fts": round(float(np.percentile(speed[bm], 95)), 2),
                "speed_max_fts": round(float(np.max(speed[bm])), 2),
            })

    traction_audit = {
        "free_a_long_p99_g": round(float(np.percentile(np.abs(a_long[free]), 99) / G_FTS2), 2),
        "free_a_lat_p99_g": round(float(np.percentile(np.abs(a_lat[free]), 99) / G_FTS2), 2),
        "free_total_g_p99": round(float(np.percentile(np.hypot(a_long[free], a_lat[free]), 99) / G_FTS2), 2),
        "speed_vs_turn_bleed": bleed_bins,
    }

    # ------------------------------------------------------------------
    # 5. Real Occlusion / Track-Loss Statistics (Clinch vs Open Floor)
    # ------------------------------------------------------------------
    for_loss = df_full.copy()
    sep_all = for_loss["sep_ft"].ffill().bfill().to_numpy()
    nem_det50 = (for_loss["nem_conf"].fillna(0.0) >= 0.50).to_numpy()
    opp_det50 = (for_loss["opp_conf"].fillna(0.0) >= 0.50).to_numpy()
    nem_det25 = (for_loss["nem_cls"].fillna(-1) >= 0).to_numpy()
    opp_det25 = (for_loss["opp_cls"].fillna(-1) >= 0).to_numpy()

    clinch = sep_all < 4.2
    open_fl = sep_all >= 4.2

    def _dropout_runs(det_bool: np.ndarray, dt_s: float) -> Dict[str, Any]:
        miss = (~det_bool).astype(np.int32)
        padded = np.r_[0, miss, 0]
        diffs = np.diff(padded)
        starts = np.where(diffs == 1)[0]
        ends = np.where(diffs == -1)[0]
        durs = (ends - starts) * dt_s
        if len(durs) == 0:
            return {"events": 0, "events_per_min": 0.0, "median_s": 0.0, "p95_s": 0.0, "max_s": 0.0, "over_0_5s": 0}
        tot_min = (len(det_bool) * dt_s) / 60.0
        return {
            "events": int(len(durs)),
            "events_per_min": round(float(len(durs) / tot_min), 2),
            "median_s": round(float(np.median(durs)), 3),
            "p95_s": round(float(np.percentile(durs, 95)), 3),
            "max_s": round(float(np.max(durs)), 3),
            "over_0_5s": int((durs > 0.50).sum()),
        }

    occlusion_audit = {
        "clinch_frames_pct": round(100.0 * float(clinch.mean()), 1),
        "nem_miss_conf25_open_pct": round(100.0 * float((~nem_det25[open_fl]).mean()), 2),
        "nem_miss_conf25_clinch_pct": round(100.0 * float((~nem_det25[clinch]).mean()), 2),
        "opp_miss_conf25_open_pct": round(100.0 * float((~opp_det25[open_fl]).mean()), 2),
        "opp_miss_conf25_clinch_pct": round(100.0 * float((~opp_det25[clinch]).mean()), 2),
        "clinch_to_open_miss_ratio": round(
            float((~nem_det25[clinch]).mean()) / max(1e-4, float((~nem_det25[open_fl]).mean())), 2
        ),
        "nem_dropouts_conf25": _dropout_runs(nem_det25, dt_med),
        "nem_dropouts_conf50_old_engine": _dropout_runs(nem_det50, dt_med),
        "opp_dropouts_conf50": _dropout_runs(opp_det50, dt_med),
    }

    # ------------------------------------------------------------------
    # 6. Collision Impulse / Knockback & Tactical Distance Audit
    # ------------------------------------------------------------------
    # Measure delta-v over +-0.25s around top IMU impact peaks
    impacts_detail = []
    imu_g = df["imu_axy_g"].fillna(0.0).to_numpy()
    last_imp_t = -99.0
    for idx in np.argsort(-imu_g):
        if imu_g[idx] < 2.5:
            break
        ti = float(t[idx])
        if any(abs(ti - prev["ft_s"]) < 3.0 for prev in impacts_detail):
            continue
        i_pre = max(0, idx - 12)
        i_post = min(len(t) - 1, idx + 12)
        dv = float(math.hypot(vx[i_post] - vx[i_pre], vy[i_post] - vy[i_pre]))
        impacts_detail.append({
            "ft_s": round(ti, 2),
            "imu_planar_g": round(float(imu_g[idx]), 2),
            "peak_gz_rps": round(float(df["imu_gz_rps"].iloc[idx]), 2),
            "delta_v_ft_s": round(dv, 2),
            "sep_ft": round(float(sep[idx]), 2),
        })
        if len(impacts_detail) >= 6:
            break
    impacts_detail.sort(key=lambda d: d["ft_s"])

    # Tactical distance & staged throttle cap check
    cap_9_fts_pct = round(100.0 * float((speed <= 0.4 * 25.66).mean()), 1)  # max_throttle=0.4 (~10.3 ft/s)
    tactical_audit = {
        "time_clinch_lt_4ft_pct": round(100.0 * float((sep < 4.0).mean()), 1),
        "time_strike_4_8ft_pct": round(100.0 * float(((sep >= 4.0) & (sep < 8.0)).mean()), 1),
        "time_mid_8_16ft_pct": round(100.0 * float(((sep >= 8.0) & (sep < 16.0)).mean()), 1),
        "time_far_gt_16ft_pct": round(100.0 * float((sep >= 16.0).mean()), 1),
        "human_speeds_under_max_throttle_0_4_pct": cap_9_fts_pct,
        "saw_policy_opponent_kind_current": pol_cfg.get("opponent_kind"),
        "impacts_knockback": impacts_detail,
    }

    results = {
        "pos_noise_audit": pos_noise_summary,
        "heading_shock_audit": heading_audit,
        "geofence_keepout_audit": geofence_audit,
        "traction_bleed_audit": traction_audit,
        "occlusion_dropout_audit": occlusion_audit,
        "tactical_and_knockback_audit": tactical_audit,
    }
    OUT_JSON.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(results, indent=2), flush=True)

    # ------------------------------------------------------------------
    # Render 4-Panel Deep Sim2Real Diagnostic Figure
    # ------------------------------------------------------------------
    plt.style.use("dark_background")
    fig, axes = plt.subplots(2, 2, figsize=(16, 10.5), dpi=140)
    fig.patch.set_facecolor("#0b0f17")
    for ax_p in axes.flat:
        ax_p.set_facecolor("#111826")
        ax_p.grid(True, color="#243044", alpha=0.5, lw=0.6)

    # Panel 1: SafetyShield Geofence Clearance Map + Real Fight Positions
    ax1 = axes[0, 0]
    gx = np.linspace(0, 48, 193)
    gy = np.linspace(0, 48, 193)
    GX, GY = np.meshgrid(gx, gy)
    G_dist = np.minimum.reduce([GX, 48.0 - GX, GY, 48.0 - GY])
    for bx0, bx1, by0, by1 in keep_out:
        G_dist = np.minimum(G_dist, dist_point_to_box(GX, GY, bx0, by0, bx1, by1))
    G_clear = G_dist - rob_rad
    # Zone map: 0=keepout/wall, 1=hard(<1.5ft), 2=soft(1.5..4.0ft), 3=open(>4.0ft)
    zones = np.zeros_like(G_clear)
    zones[G_dist > 0] = 1
    zones[G_clear > hard_m] = 2
    zones[G_clear > soft_m] = 3
    from matplotlib.colors import ListedColormap
    cmap_z = ListedColormap(["#4a1820", "#7a3b18", "#2d3b1e", "#111826"])
    ax1.imshow(zones, origin="lower", extent=[0, 48, 0, 48], cmap=cmap_z, alpha=0.85, aspect="equal")
    ax1.scatter(ox_raw[valid_opp], oy_raw[valid_opp], s=3, c="#ff8844", alpha=0.35, label="Opponent pts")
    ax1.scatter(nx_raw[valid_nem], ny_raw[valid_nem], s=4, c="#00f0b5", alpha=0.50, label="Nemesis pts")
    ax1.set_xlim(0, 48)
    ax1.set_ylim(0, 48)
    ax1.set_title(
        f"1. SafetyShield Geofence Replay (Open={geofence_audit['nem_unrestricted_open_zone_pct']:.0f}%, "
        f"Soft={geofence_audit['nem_inside_soft_zone_pct'] - geofence_audit['nem_inside_hard_zone_pct']:.0f}%, "
        f"Hard={geofence_audit['nem_inside_hard_zone_pct']:.1f}%)",
        fontsize=11, fontweight="bold",
    )
    ax1.set_xlabel("Arena X (ft)")
    ax1.set_ylabel("Arena Y (ft)  [Blue ~9.5 ft, Red ~41 ft]")
    ax1.legend(loc="upper right", fontsize=8.5)

    # Panel 2: BNO08x Quaternion Yaw Stability Across 160s & 13.07g Shock
    ax2 = axes[0, 1]
    ax2.axvline(81.54, color="#ff4466", ls="--", lw=1.8, label="13.07g / 900°/s Impact (ft=81.5s)")
    ax2.axhline(0.0, color="#8899aa", ls=":", lw=1.0)
    ax2.scatter(
        t_st[is_fwd_or_rev], axial_err[is_fwd_or_rev],
        c="#00e5ff", s=26, alpha=0.85, label=f"Fwd bursts ({heading_audit['fwd_mode_pct']:.0f}%)"
    )
    ax2.scatter(
        t_st[~is_fwd_or_rev], axial_err[~is_fwd_or_rev],
        c="#ffaa33", s=26, alpha=0.85, marker="^", label=f"Rev bursts ({heading_audit['rev_mode_pct']:.0f}%)"
    )
    ax2.set_ylim(-55, 55)
    ax2.set_title(
        f"2. BNO08x Yaw vs Camera Velocity Heading (Δ across 13g hit = {shock_drift_deg:+.1f}°, MAD = {heading_audit['overall_axial_mad_deg']:.1f}°)",
        fontsize=11, fontweight="bold",
    )
    ax2.set_xlabel("Fight Time (s)")
    ax2.set_ylabel("Axial Heading Residual (deg)")
    ax2.legend(loc="upper right", fontsize=8.5)

    # Panel 3: G-G Traction Circle & Sim Grip Bounds
    ax3 = axes[1, 0]
    al_g = a_long[free] / G_FTS2
    at_g = a_lat[free] / G_FTS2
    ax3.scatter(at_g, al_g, s=6, c=speed[free], cmap="viridis", alpha=0.65)
    for rad_g, col, lbl in [(0.60, "#8899aa", "Sim min static grip (0.6g)"), (2.30, "#00f0b5", "Sim max static grip (2.3g)")]:
        th_c = np.linspace(0, 2 * np.pi, 180)
        ax3.plot(rad_g * np.cos(th_c), rad_g * np.sin(th_c), ls="--", lw=1.4, color=col, label=lbl)
    ax3.set_xlim(-3.2, 3.2)
    ax3.set_ylim(-3.2, 3.2)
    ax3.set_aspect("equal", adjustable="box")
    ax3.set_title(
        f"3. Real BattleBox G-G Traction Circle (p99 |a|={traction_audit['free_total_g_p99']:.2f}g)",
        fontsize=11, fontweight="bold",
    )
    ax3.set_xlabel("Lateral Centripetal Accel (g)")
    ax3.set_ylabel("Longitudinal Accel / Braking (g)")
    ax3.legend(loc="upper right", fontsize=8)

    # Panel 4: Speed vs Turn-Rate Bleed Envelope + Sub-frame Noise Inset Info
    ax4 = axes[1, 1]
    ax4.scatter(np.abs(imu_gz[free_imu]), speed[free_imu], s=10, c="#00e5ff", alpha=0.55, label="Clean driving (free of contact)")
    # Plot simulator nominal & SAW_DR envelope: v <= v_max * (1 - bleed * |gz|/yaw_max)
    gz_grid = np.linspace(0, 8.25, 100)
    ax4.plot(gz_grid, 24.9 * np.maximum(0, 1.0 - 0.50 * gz_grid / 4.13), "--", color="#ffaa33", lw=1.5, label="Sim DR low-end envelope")
    ax4.plot(gz_grid, 32.4 * np.maximum(0, 1.0 - 0.05 * gz_grid / 8.25), "--", color="#00f0b5", lw=1.5, label="Sim DR high-end envelope")
    ax4.axhline(25.66 * 0.4, color="#ff5577", ls=":", lw=1.4, label="Current saw_policy max_throttle=0.4 (~10.3 ft/s)")
    ax4.set_xlim(0, 9.0)
    ax4.set_ylim(0, 34.0)
    ax4.set_title(
        f"4. Speed vs Yaw-Rate Scrub Envelope & Homography Noise (med={pos_noise_summary['nemesis_median_ft']*12:.1f} in)",
        fontsize=11, fontweight="bold",
    )
    ax4.set_xlabel("IMU Yaw Rate |gz| (rad/s)")
    ax4.set_ylabel("Linear Speed (ft/s)")
    ax4.legend(loc="upper right", fontsize=8)

    fig.suptitle(
        "Nemesis Deep Sim2Real & Autonomous Readiness Audit — Live BattleBox Match 20261205_141555",
        fontsize=14, fontweight="bold", y=0.98,
    )
    plt.tight_layout(rect=[0, 0, 1, 0.955])
    OUT_PLOT.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT_PLOT)
    plt.close(fig)
    queue_files("camera", REC_DIR, [OUT_JSON, OUT_PLOT])
    print(f"[deep] Saved plot -> {OUT_PLOT}", flush=True)


if __name__ == "__main__":
    main()
