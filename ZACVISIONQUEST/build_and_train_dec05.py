#!/usr/bin/env python3
"""Build SAM 2.1 live-match dataset from 20261205_141555 (black anti-horizontal wedge +
green/warm live BattleBox lighting) and fine-tune + benchmark + TensorRT-export YOLO seg.

Stages:
  --stage build   Extract zero-leak train/valid/test real 2-robot frames + train-only
                  diverse-opponent composites + visual QA contact sheets.
  --stage train   Fine-tune from all_fixes_1280_finetune_dec04.pt on balanced zero-leak mix
                  (Dec 5 live match + Dec 4 gold-forks + base replay), select best checkpoint
                  strictly on (WD_valid + Dec04_valid + Dec05_valid), benchmark on all 3
                  held-out test sets, install winning weights, and export TensorRT FP16.
  --stage all     Run build then train end-to-end.
"""

from __future__ import annotations

import argparse
import csv
import gc
import json
import math
import os
import random
import shutil
import subprocess
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

os.environ.setdefault("YOLO_OFFLINE", "1")
os.environ.setdefault("YOLO_AUTOINSTALL", "false")

import cv2
import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
ZVQ = REPO_ROOT / "ZACVISIONQUEST"
DASH_DIR = REPO_ROOT / "nemesis_dashboard"
for p in (str(ZVQ), str(DASH_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

from utils.homography import Homography  # noqa: E402
from paste_fights import polygon as mask_to_polygon  # noqa: E402
from USETHISFORFINETUNE import opponents as load_tv_unity_opponents  # noqa: E402
from build_dec04_dataset import (  # noqa: E402
    compute_motion,
    cut_disk_item,
    iou,
    mask_bbox,
    mask_centroid,
    paste_cutout,
    poly_mask,
    sam_crop_segment,
    smooth_for_diff,
    write_yolo_sample,
)
from train_and_compare_dec04 import (  # noqa: E402
    ARCHIVE_DIR,
    BASELINE_PT,
    CONF,
    DATA,
    DEC04,
    FOUND_IOU,
    IMGSZ,
    NEMESIS,
    ROBOT,
    RUNS_DIR,
    _cleanup_cuda,
    _predict_files,
    centre,
    polygons,
    raster,
    score_fight,
)
import train_and_compare_dec04 as t4  # noqa: E402

REC_DEC05 = DASH_DIR / "saved_camera_recordings" / "auto" / "20261205_141555"
DEC05_DIR = DATA / "dec05_live"
SAM_WEIGHTS = ZVQ / "weights" / "sam2.1_b.pt"
PREV_DEPLOYED_PT = ARCHIVE_DIR / "all_fixes_1280_finetune_dec04.pt"
DEPLOY_PT = DASH_DIR / "YOLO_models" / "all_fixes_1280.pt"
DEPLOY_ENGINE = DASH_DIR / "YOLO_models" / "all_fixes_1280.engine"
FINETUNE_DEC05_DIR = RUNS_DIR / "finetune" / "finetune_dec05"

SCRATCH_DIR = Path("/home/arc-lab-pc/.gemini/antigravity/brain/6c4bc2ea-2f73-47d0-afc0-9e57b8af50e8/scratch")

# Strictly disjoint fight-time windows (seconds from fight window start t0=460.87s)
# Verified 0 ID swaps across ft = 0..138s; >= 3.0s temporal buffer between every split!
TRAIN_WINDOWS_FT = [
    (10.5, 38.0),   # 27.5s: starting squares, 25.7 ft/s box rush, early sweeps & hits
    (56.0, 94.0),   # 38.0s: mid-fight circling, Upper Deck corners, 13.07g hit & spin
    (112.0, 122.0), # 10.0s: late-fight exchanges
]
VALID_WINDOWS_FT = [
    (41.0, 53.0),   # 12.0s: held-out mid-early exchanges
    (97.0, 109.0),  # 12.0s: held-out mid-late exchanges incl. massive spark shower @ 104.1s
]
TEST_WINDOWS_FT = [
    (125.0, 135.5), # 10.5s: strictly untouched held-out test segment
]


def build_homography_and_floor_mask(img_shape: Tuple[int, int]) -> Tuple[Homography, np.ndarray, np.ndarray]:
    """Build exact Homography and binary floor masks (detect + safe paste) for 2448x1258."""
    ah = json.loads((DASH_DIR / "arena_homography.json").read_text(encoding="utf-8"))
    H_cal = Homography([tuple(p) for p in ah["arena_points_ft"]], [], 0.0, lens=ah.get("lens"))
    H_cal.compute([tuple(p) for p in ah["pixel_points"]])

    H, W = img_shape[:2]
    step = 8
    ys = np.arange(0, H, step)
    xs = np.arange(0, W, step)
    det_small = np.zeros((len(ys), len(xs)), np.uint8)
    paste_small = np.zeros((len(ys), len(xs)), np.uint8)
    for iy, py in enumerate(ys):
        for ix, px in enumerate(xs):
            p = H_cal.pixel_to_arena(float(px), float(py))
            if p is None:
                continue
            ax, ay = float(p[0]), float(p[1])
            if -1.0 <= ax <= 49.0 and -1.0 <= ay <= 49.0:
                det_small[iy, ix] = 1
            if 5.0 <= ax <= 35.0 and 7.0 <= ay <= 41.0:
                paste_small[iy, ix] = 1

    fm_detect = cv2.resize(det_small, (W, H), interpolation=cv2.INTER_NEAREST)
    fm_paste = cv2.resize(paste_small, (W, H), interpolation=cv2.INTER_NEAREST)
    return H_cal, fm_detect, fm_paste


def render_contact_sheet(pairs: List[Tuple[Path, Path, str]], out_path: Path, cols: int = 4) -> None:
    """Render annotated contact sheet showing class 1 (nemesis=CYAN/RED) and class 0 (robot=GREEN/ORANGE)."""
    if not pairs:
        return
    tiles = []
    tw, th = 640, 330
    for img_p, lbl_p, title in pairs:
        img = cv2.imread(str(img_p))
        if img is None:
            continue
        H, W = img.shape[:2]
        overlay = img.copy()
        polys = polygons(lbl_p)
        for cls_id, poly_norm in polys:
            pts = (poly_norm * np.array([W, H], np.float32)).astype(np.int32)
            color = (0, 230, 255) if cls_id == NEMESIS else (60, 255, 80)  # yellow-cyan=NEMESIS(1), green=ROBOT(0)
            tag = "NEM(1)" if cls_id == NEMESIS else "OPP(0)"
            cv2.fillPoly(overlay, [pts], color)
            cv2.polylines(img, [pts], True, color, 4, cv2.LINE_AA)
            cx, cy = int(pts[:, 0].mean()), int(pts[:, 1].mean())
            cv2.putText(img, tag, (max(10, cx - 55), max(35, cy - 25)),
                        cv2.FONT_HERSHEY_SIMPLEX, 1.05, color, 3, cv2.LINE_AA)
        vis = cv2.addWeighted(overlay, 0.28, img, 0.72, 0)
        vis = cv2.resize(vis, (tw, th), interpolation=cv2.INTER_AREA)
        cv2.rectangle(vis, (0, 0), (tw, 32), (15, 20, 28), -1)
        cv2.putText(vis, title[:48], (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.60, (240, 245, 255), 2, cv2.LINE_AA)
        tiles.append(vis)

    while len(tiles) % cols != 0:
        tiles.append(np.zeros((th, tw, 3), np.uint8))
    rows = [np.hstack(tiles[i:i + cols]) for i in range(0, len(tiles), cols)]
    out_path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out_path), np.vstack(rows), [int(cv2.IMWRITE_JPEG_QUALITY), 88])


def build_dec05_dataset() -> Dict[str, Any]:
    from ultralytics import SAM, YOLO

    print("[dec05] Building SAM 2.1 live-match dataset from 20261205_141555...", flush=True)
    if DEC05_DIR.exists():
        shutil.rmtree(DEC05_DIR)
    for sp in ("train", "valid", "test"):
        (DEC05_DIR / sp / "images").mkdir(parents=True, exist_ok=True)
        (DEC05_DIR / sp / "labels").mkdir(parents=True, exist_ok=True)

    tracks_rows = list(csv.DictReader((REC_DEC05 / "fight_tracks.csv").open("r", encoding="utf-8")))
    t0_fight = float(tracks_rows[0]["t_rel_s"])
    for r in tracks_rows:
        r["ft"] = float(r["t_rel_s"]) - t0_fight

    cap = cv2.VideoCapture(str(REC_DEC05 / "video.mp4"))
    ok, first_frame = cap.read()
    if not ok:
        raise RuntimeError("Could not read video.mp4")
    H, W = first_frame.shape[:2]
    H_cal, fm_detect, fm_paste = build_homography_and_floor_mask((H, W))

    # 1. Compute spotless live-match green-lit empty BattleBox background via temporal median
    print("[dec05] 1/4 Computing median live-match BattleBox background (75 frames across ft=11..135s)...", flush=True)
    bg_samples = []
    for target_ft in np.linspace(11.0, 135.0, 75):
        best_r = min(tracks_rows, key=lambda r: abs(r["ft"] - target_ft))
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(best_r["frame"]))
        ok_b, frm = cap.read()
        if ok_b and frm is not None:
            bg_samples.append(frm)
    bg_dec05 = np.median(np.stack(bg_samples, axis=0), axis=0).astype(np.uint8)
    bg_s = smooth_for_diff(bg_dec05)
    bg_med = float(np.median(bg_dec05[fm_detect > 0]))
    SCRATCH_DIR.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(SCRATCH_DIR / "dec05_median_bg.jpg"), bg_dec05, [int(cv2.IMWRITE_JPEG_QUALITY), 90])

    # 2. Load YOLO (class-agnostic proposal) + SAM 2.1 (pixel-tight mask refinement)
    yolo_src = PREV_DEPLOYED_PT if PREV_DEPLOYED_PT.is_file() else DEPLOY_PT
    print(f"[dec05] 2/4 Loading YOLO ({yolo_src.name}) + SAM 2.1 ({SAM_WEIGHTS.name})...", flush=True)
    yolo_net = YOLO(str(yolo_src))
    sam_net = SAM(str(SAM_WEIGHTS))

    split_specs = [
        ("train", TRAIN_WINDOWS_FT, 0.19),
        ("valid", VALID_WINDOWS_FT, 0.24),
        ("test", TEST_WINDOWS_FT, 0.20),
    ]

    manifest_rows = []
    audit_rows = []
    nem_train_cutouts = []
    nem_ys, nem_sides = [], []
    real_counts = Counter()

    for split_name, windows, step_s in split_specs:
        selected_rows = []
        for w_start, w_end in windows:
            last_ft = -999.0
            for r in tracks_rows:
                ft = r["ft"]
                if w_start <= ft <= w_end and (ft - last_ft) >= step_s:
                    if r["nem_x_ft"] and r["opp_x_ft"] and r["sep_ft"]:
                        sep = float(r["sep_ft"])
                        if sep >= 3.6:
                            selected_rows.append(r)
                            last_ft = ft

        print(f"[dec05] Extracting {split_name}: {len(selected_rows)} candidate frames...", flush=True)
        for r in selected_rows:
            fidx = int(r["frame"])
            ft = r["ft"]
            nx_gt, ny_gt = float(r["nem_x_ft"]), float(r["nem_y_ft"])
            ox_gt, oy_gt = float(r["opp_x_ft"]), float(r["opp_y_ft"])
            sep = float(r["sep_ft"])
            stem = f"dec05_f{fidx:06d}"

            cap.set(cv2.CAP_PROP_POS_FRAMES, fidx)
            ok_f, img = cap.read()
            if not ok_f or img is None:
                continue

            move, thr, diff_map = compute_motion(img, bg_s, bg_med, fm_detect)
            pred = yolo_net.predict(img, imgsz=1280, conf=0.18, half=True, verbose=False)[0]
            if pred.masks is None or pred.boxes is None:
                audit_rows.append((split_name, fidx, f"{ft:.2f}", "rejected", "no_yolo_masks"))
                continue

            # Class-agnostic floor masks merged on overlap
            raw_masks = []
            for p_xy, c_val in zip(pred.masks.xy, pred.boxes.conf.tolist()):
                if len(p_xy) < 3:
                    continue
                m = poly_mask((H, W), p_xy)
                if m.sum() < 220:
                    continue
                cx, cy = mask_centroid(m)
                if 0 <= int(cy) < H and 0 <= int(cx) < W and fm_detect[int(cy), int(cx)] > 0:
                    raw_masks.append((float(c_val), m))
            raw_masks.sort(key=lambda x: -x[0])
            merged: List[Tuple[float, np.ndarray]] = []
            for c_val, m in raw_masks:
                for i, (oc, om) in enumerate(merged):
                    if (m & om).sum() > 0.25 * min(m.sum(), om.sum()):
                        merged[i] = (max(oc, c_val), m | om)
                        break
                else:
                    merged.append((c_val, m))

            # Map each merged mask centroid to arena (ft) and match to verified Track 0 (Nemesis) & Track 1 (Opponent)
            nem_matches = []
            opp_matches = []
            unmatched_high = 0
            for c_val, m in merged:
                cx, cy = mask_centroid(m)
                ap = H_cal.pixel_to_arena(cx, cy)
                if ap is None:
                    continue
                ax, ay = float(ap[0]), float(ap[1])
                dn = math.hypot(ax - nx_gt, ay - ny_gt)
                do = math.hypot(ax - ox_gt, ay - oy_gt)
                if dn <= 2.2 and dn < do - 0.6:
                    nem_matches.append((dn, c_val, m))
                elif do <= 2.2 and do < dn - 0.6:
                    opp_matches.append((do, c_val, m))
                elif c_val >= 0.42:
                    unmatched_high += 1

            if len(nem_matches) != 1 or len(opp_matches) != 1 or unmatched_high > 0:
                audit_rows.append((
                    split_name, fidx, f"{ft:.2f}", "rejected",
                    f"match_ambig(nem={len(nem_matches)},opp={len(opp_matches)},ext={unmatched_high})"
                ))
                continue

            _, _, ym_nem = nem_matches[0]
            _, _, ym_opp = opp_matches[0]
            if (ym_nem & ym_opp).sum() > 0:
                audit_rows.append((split_name, fidx, f"{ft:.2f}", "rejected", "yolo_overlap"))
                continue

            # Refine both masks with SAM 2.1 + motion bleed suppression
            cand_nem = ym_nem | (move & cv2.dilate(ym_nem, np.ones((21, 21), np.uint8)) & (1 - cv2.dilate(ym_opp, np.ones((15, 15), np.uint8))))
            cand_opp = ym_opp | (move & cv2.dilate(ym_opp, np.ones((21, 21), np.uint8)) & (1 - cv2.dilate(ym_nem, np.ones((15, 15), np.uint8))))

            sm_nem, bt_nem, rb_nem = sam_crop_segment(
                sam_net, img, cand_nem, yolo_mask=ym_nem, move_mask=move, diff_map=diff_map, diff_thr=thr
            )
            sm_opp, bt_opp, rb_opp = sam_crop_segment(
                sam_net, img, cand_opp, yolo_mask=ym_opp, move_mask=move, diff_map=diff_map, diff_thr=thr
            )
            if sm_nem is None or sm_opp is None:
                audit_rows.append((split_name, fidx, f"{ft:.2f}", "rejected", "sam_none"))
                continue
            if not (280 <= sm_nem.sum() <= 90000 and 280 <= sm_opp.sum() <= 90000):
                audit_rows.append((split_name, fidx, f"{ft:.2f}", "rejected", f"sam_area({sm_nem.sum()},{sm_opp.sum()})"))
                continue
            if bt_nem > 16 or bt_opp > 16:
                audit_rows.append((split_name, fidx, f"{ft:.2f}", "rejected", f"sam_border({bt_nem},{bt_opp})"))
                continue
            if iou(sm_nem, ym_nem) < 0.48 or iou(sm_opp, ym_opp) < 0.48:
                audit_rows.append((
                    split_name, fidx, f"{ft:.2f}", "rejected",
                    f"sam_yolo_iou({iou(sm_nem, ym_nem):.2f},{iou(sm_opp, ym_opp):.2f})"
                ))
                continue
            if (sm_nem & sm_opp).sum() > 0:
                audit_rows.append((split_name, fidx, f"{ft:.2f}", "rejected", "sam_overlap"))
                continue

            poly_nem = mask_to_polygon(sm_nem)
            poly_opp = mask_to_polygon(sm_opp)
            if len(poly_nem) < 4 or len(poly_opp) < 4:
                audit_rows.append((split_name, fidx, f"{ft:.2f}", "rejected", "poly_degenerate"))
                continue

            img_path = write_yolo_sample(
                DEC05_DIR / split_name,
                f"real_{stem}",
                img,
                [(NEMESIS, poly_nem), (ROBOT, poly_opp)],
            )
            real_counts[split_name] += 1
            manifest_rows.append((split_name, "real_live_2robot", f"real_{stem}", f"ft={ft:.2f}s,sep={sep:.1f}ft"))
            audit_rows.append((split_name, fidx, f"{ft:.2f}", "accepted", f"sep={sep:.1f}ft"))

            if split_name == "train":
                _, cy_n = mask_centroid(sm_nem)
                nem_ys.append(cy_n)
                nem_sides.append(float(np.sqrt(sm_nem.sum())))
                if sep >= 5.5:
                    x0, y0 = poly_nem.min(0)
                    x1, y1 = poly_nem.max(0)
                    if x0 >= 8 and y0 >= 8 and x1 <= W - 8 and y1 <= H - 8:
                        f_med = float(np.median(img[fm_detect > 0]))
                        nem_train_cutouts.append((str(img_path), poly_nem, f_med))

        print(f"[dec05]   {split_name}: accepted {real_counts[split_name]}/{len(selected_rows)} real 2-robot frames", flush=True)

    cap.release()
    del yolo_net, sam_net
    _cleanup_cuda()

    # Fit perspective scale side(py) on 2448x1258 BattleBox
    fit_dec05 = np.polyfit(np.asarray(nem_ys), np.asarray(nem_sides), 1) if len(nem_ys) >= 10 else np.array([0.11, 45.0])
    print(f"[dec05] Fitted scale curve: side(y) = {fit_dec05[0]:.4f}*y + {fit_dec05[1]:.1f} ({len(nem_train_cutouts)} clean Nemesis cutouts)", flush=True)

    # 3. Generate TRAIN-ONLY diverse-opponent composites on green-lit BattleBox background + empty hard negatives
    print("[dec05] 3/4 Generating 200 diverse-opponent composites + 25 empty green-lit BattleBox frames (TRAIN ONLY)...", flush=True)
    tv_unity_raw = load_tv_unity_opponents(limit_sim=1500)
    opp_pool = [(str(p), poly, None) for p, poly in tv_unity_raw]

    # Collect valid paste pixel coordinates
    paste_ys, paste_xs = np.nonzero(fm_paste)
    rng = np.random.default_rng(20261205)

    comp_done = 0
    attempts = 0
    while comp_done < 200 and attempts < 800 and nem_train_cutouts and opp_pool:
        attempts += 1
        canvas = bg_dec05.copy()
        # Mild live-lighting brightness/tint jitter on empty floor
        gains = rng.uniform([0.88, 0.90, 0.88], [1.14, 1.14, 1.14]).astype(np.float32)
        canvas = np.clip(canvas.astype(np.float32) * gains[None, None, :], 0, 255).astype(np.uint8)
        dst_med = float(np.median(canvas[fm_detect > 0]))

        i1 = int(rng.integers(len(paste_xs)))
        nx, ny = float(paste_xs[i1]), float(paste_ys[i1])
        # Place opponent either nearby (40%) or open floor (60%)
        for _ in range(40):
            if rng.random() < 0.40:
                ang = float(rng.uniform(0, 2 * np.pi))
                dist_px = max(float(np.polyval(fit_dec05, ny)), 36.0) * float(rng.uniform(0.95, 2.2))
                ox = int(np.clip(round(nx + dist_px * math.cos(ang)), 0, W - 1))
                oy = int(np.clip(round(ny + dist_px * math.sin(ang)), 0, H - 1))
                if fm_paste[oy, ox] > 0:
                    ox, oy = float(ox), float(oy)
                    break
            else:
                i2 = int(rng.integers(len(paste_xs)))
                cand_ox, cand_oy = float(paste_xs[i2]), float(paste_ys[i2])
                if math.hypot(cand_ox - nx, cand_oy - ny) >= 90.0:
                    ox, oy = cand_ox, cand_oy
                    break
        else:
            continue

        nem_item = nem_train_cutouts[int(rng.integers(len(nem_train_cutouts)))]
        opp_item = opp_pool[int(rng.integers(len(opp_pool)))]
        ncrop, nmask, nmed = cut_disk_item(nem_item)
        ocrop, omask, omed = cut_disk_item(opp_item)

        nside = max(float(np.polyval(fit_dec05, ny)) * float(rng.uniform(0.90, 1.12)), 28.0)
        oside = max(float(np.polyval(fit_dec05, oy)) * float(rng.uniform(0.78, 1.28)), 28.0)

        m_nem, w_nem = paste_cutout(canvas, ncrop, nmask, nx, ny, nside, rng, src_med=nmed, dst_med=dst_med)
        m_opp, w_opp = paste_cutout(canvas, ocrop, omask, ox, oy, oside, rng, src_med=omed, dst_med=None)
        m_nem_vis = m_nem & (1 - m_opp)
        if w_nem < 220 or w_opp < 220 or m_nem_vis.sum() < 0.65 * w_nem:
            continue

        p_nem = mask_to_polygon(m_nem_vis)
        p_opp = mask_to_polygon(m_opp)
        if len(p_nem) < 4 or len(p_opp) < 4:
            continue

        cname = f"comp_dec05_diverse_{comp_done:04d}"
        write_yolo_sample(DEC05_DIR / "train", cname, canvas, [(NEMESIS, p_nem), (ROBOT, p_opp)])
        manifest_rows.append(("train", "comp_diverse_opp", cname, f"nem:{Path(nem_item[0]).name}+opp:{Path(opp_item[0]).name}"))
        comp_done += 1

    # 25 empty green-lit BattleBox floor negatives (train only)
    for k in range(25):
        canvas = bg_dec05.copy()
        gains = rng.uniform([0.82, 0.85, 0.82], [1.18, 1.18, 1.18]).astype(np.float32)
        canvas = np.clip(canvas.astype(np.float32) * gains[None, None, :], 0, 255).astype(np.uint8)
        ename = f"empty_dec05_green_{k:03d}"
        write_yolo_sample(DEC05_DIR / "train", ename, canvas, [])
        manifest_rows.append(("train", "empty_green_bg", ename, "median_bg_jitter"))

    # Save YAMLs & manifests
    for sp_key, folder in (("valid", "valid"), ("test", "test")):
        (DEC05_DIR / f"data_dec05_{sp_key}.yaml").write_text(
            f"# Dec 5, 2026 live BattleBox match ({sp_key} split, 100% real 2-robot frames, zero leak)\n"
            f"path: {DEC05_DIR}\n"
            f"train: train/images\n"
            f"val: {folder}/images\n"
            "names:\n"
            "  0: robot\n"
            "  1: nemesis\n",
            encoding="utf-8",
        )

    with (DEC05_DIR / "audit_frames.csv").open("w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["split", "frame_idx", "ft_s", "status", "detail"])
        w.writerows(audit_rows)

    with (DEC05_DIR / "manifest_sources.csv").open("w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["split", "category", "stem", "source"])
        w.writerows(manifest_rows)

    # 4. Render visual QA preview sheets
    print("[dec05] 4/4 Rendering visual QA contact sheets...", flush=True)
    py_rng = random.Random(7)
    real_tr = [r[2] for r in manifest_rows if r[0] == "train" and r[1] == "real_live_2robot"]
    comp_tr = [r[2] for r in manifest_rows if r[0] == "train" and r[1] == "comp_diverse_opp"]
    real_va = [r[2] for r in manifest_rows if r[0] == "valid"]

    def _sample_pairs(split: str, stems: List[str], k: int) -> List[Tuple[Path, Path, str]]:
        picks = py_rng.sample(stems, min(k, len(stems)))
        return [(DEC05_DIR / split / "images" / f"{s}.jpg", DEC05_DIR / split / "labels" / f"{s}.txt", s) for s in picks]

    render_contact_sheet(_sample_pairs("train", real_tr, 16), SCRATCH_DIR / "dec05_preview_real_train.jpg")
    render_contact_sheet(_sample_pairs("train", comp_tr, 16), SCRATCH_DIR / "dec05_preview_composites.jpg")
    render_contact_sheet(_sample_pairs("valid", real_va, 16), SCRATCH_DIR / "dec05_preview_valid.jpg")

    summary = {
        "real_train": real_counts["train"],
        "comp_train": comp_done,
        "empty_train": 25,
        "total_train_unique": real_counts["train"] + comp_done + 25,
        "real_valid": real_counts["valid"],
        "real_test": real_counts["test"],
        "nemesis_cutouts": len(nem_train_cutouts),
        "previews": [
            str(SCRATCH_DIR / "dec05_preview_real_train.jpg"),
            str(SCRATCH_DIR / "dec05_preview_composites.jpg"),
            str(SCRATCH_DIR / "dec05_preview_valid.jpg"),
        ],
    }
    (DEC05_DIR / "build_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print("[dec05] BUILD SUMMARY:", json.dumps(summary, indent=2), flush=True)
    return summary


def score_two_robot_dir(weights: Path, split_dir: Path, imgsz: int = IMGSZ, conf: float = CONF, net: Any = None) -> Dict[str, Any]:
    """Exact sweep.fight() 2-robot scoring on a directory of images+labels (e.g. dec05_live/valid or test)."""
    from ultralytics import YOLO

    is_engine = str(weights).endswith(".engine")
    if net is None:
        net = YOLO(str(weights), task="segment") if is_engine else YOLO(str(weights))

    files = sorted((split_dir / "images").glob("*.jpg"))
    preds = _predict_files(net, files, imgsz=imgsz, conf=conf, is_engine=is_engine)

    tally: Counter = Counter()
    off: List[float] = []
    for f, r in zip(files, preds):
        H_sh, W_sh = (720, 1400)  # proportional to 2448x1258 for fast IoU raster
        truth = {cls: raster(p, shape=(H_sh, W_sh)) for cls, p in polygons(split_dir / "labels" / f"{f.stem}.txt")}
        dets = []
        if r.masks is not None and r.boxes is not None:
            for poly, cls, c in zip(r.masks.xyn, r.boxes.cls.tolist(), r.boxes.conf.tolist()):
                if len(poly) >= 3:
                    dets.append((float(c), int(cls), raster(np.asarray(poly, np.float32), shape=(H_sh, W_sh))))
        match: Dict[int, Tuple[int, np.ndarray]] = {}
        extra = 0
        for c, cls, mask in sorted(dets, key=lambda d: -d[0]):
            hit = [
                k for k, t in truth.items()
                if k not in match and (mask & t).sum() >= FOUND_IOU * (mask | t).sum() and t.any()
            ]
            if hit:
                match[hit[0]] = (cls, mask)
            else:
                extra += 1
        right = {k: k in match and match[k][0] == k for k in (NEMESIS, ROBOT)}
        mixed = any(k in match and not right[k] for k in (NEMESIS, ROBOT))
        tally["frames"] += 1
        tally["nemesis"] += int(right[NEMESIS])
        tally["opponent"] += int(right[ROBOT])
        tally["seen_both"] += int(len(match) == 2)
        tally["mixed_up"] += int(mixed)
        tally["extra"] += extra
        tally["fight"] += int(right[NEMESIS] and right[ROBOT] and extra == 0)
        off += [float(np.linalg.norm(centre(match[k][1]) - centre(truth[k]))) for k in match]

    n = max(1, tally["frames"])
    return {
        "frames": tally["frames"],
        "fight": round(tally["fight"] / n, 4),
        "nemesis": round(tally["nemesis"] / n, 4),
        "opponent": round(tally["opponent"] / n, 4),
        "seen_both": round(tally["seen_both"] / n, 4),
        "mixed_up": round(tally["mixed_up"] / n, 4),
        "extra_dets": round(tally["extra"] / n, 4),
        "off_px": round(float(np.mean(off)) if off else 0.0, 2),
    }


def train_and_export_dec05(epochs: int = 8, batch: int = 8, workers: int = 6) -> Dict[str, Any]:
    from ultralytics import YOLO
    from ultralytics.utils.torch_utils import strip_optimizer

    # 1. Verify strict zero-leak training list combining Dec05 (2x) + Dec04 (1,600) + Base replay (1,600)
    own_val = {Path(l).name for l in (DATA / "own_camera_valid.txt").read_text().split() if l.strip()}
    own_tst = {Path(l).name for l in (DATA / "own_camera_test.txt").read_text().split() if l.strip()}
    d4_val = {p.name for p in (DEC04 / "valid" / "images").iterdir() if p.is_file()}
    d5_val = {p.name for p in (DEC05_DIR / "valid" / "images").iterdir() if p.is_file()}
    d5_tst = {p.name for p in (DEC05_DIR / "test" / "images").iterdir() if p.is_file()}
    all_val = {p.name for p in (DATA / "valid" / "images").iterdir() if p.is_file()}
    forbidden = own_val | own_tst | d4_val | d5_val | d5_tst | all_val

    base_pool = []
    for d in (DATA / "train" / "images", DATA / "sim" / "images", DATA / "paste" / "images"):
        for p in sorted(d.iterdir()):
            if p.is_file() and p.suffix.lower() in {".jpg", ".jpeg", ".png"}:
                if p.name in forbidden:
                    raise RuntimeError(f"LEAK in {d}: {p.name}")
                base_pool.append(p)

    d4_train = [
        p for p in sorted((DEC04 / "train" / "images").iterdir())
        if p.is_file() and p.suffix.lower() in {".jpg", ".jpeg", ".png"}
    ]
    d5_train = [
        p for p in sorted((DEC05_DIR / "train" / "images").iterdir())
        if p.is_file() and p.suffix.lower() in {".jpg", ".jpeg", ".png"}
    ]
    for p in d4_train + d5_train:
        if p.name in forbidden:
            raise RuntimeError(f"LEAK in train: {p.name}")

    rng = random.Random(20261205)
    pick_base = sorted(rng.sample(base_pool, min(1400, len(base_pool))))
    pick_d4 = sorted(rng.sample(d4_train, min(1400, len(d4_train))))
    # Balanced 1/3 : 1/3 : 1/3 mix across Dec 5 Black Wedge (3x433=1299), Dec 4 Gold Forks (1400), Base WD/Diverse (1400)
    train_list = sorted(d5_train) * 3 + pick_d4 + pick_base

    train_txt = DEC05_DIR / "train_dec05_mix.txt"
    train_txt.write_text("\n".join(str(p) for p in train_list) + "\n", encoding="utf-8")

    data_yaml = DEC05_DIR / "data_finetune_dec05.yaml"
    data_yaml.write_text(
        f"# Zero-leak multi-armor/multi-lighting fine-tune: 3x Dec05 ({3*len(d5_train)}) + Dec04 ({len(pick_d4)}) + Base ({len(pick_base)})\n"
        f"path: {DEC05_DIR}\n"
        f"train: {train_txt}\n"
        "val: valid/images\n"
        "names:\n"
        "  0: robot\n"
        "  1: nemesis\n",
        encoding="utf-8",
    )
    print(
        f"[train_dec05] Verified zero-leak mix: 3x Dec05 ({3*len(d5_train)}) + Dec04 ({len(pick_d4)}) + "
        f"Base ({len(pick_base)}) = {len(train_list)} images/epoch",
        flush=True,
    )

    if FINETUNE_DEC05_DIR.exists():
        shutil.rmtree(FINETUNE_DEC05_DIR)

    start_weights = PREV_DEPLOYED_PT if PREV_DEPLOYED_PT.is_file() else BASELINE_PT
    train_kwargs = dict(
        data=str(data_yaml),
        imgsz=IMGSZ,
        epochs=epochs,
        batch=batch,
        nbs=64,
        cache=False,
        optimizer="MuSGD",
        lr0=0.0012,
        lrf=0.01,
        momentum=0.9,
        warmup_epochs=1,
        warmup_bias_lr=0.0,
        close_mosaic=2,
        patience=0,
        save_period=1,
        seed=0,
        workers=workers,
        amp=True,
        plots=False,
        hsv_h=0.020,
        hsv_s=0.7,
        hsv_v=0.6,
        degrees=10.0,
        translate=0.15,
        scale=0.6,
        perspective=0.0004,
        flipud=0.5,
        fliplr=0.5,
        mosaic=1.0,
        mixup=0.0,
        copy_paste=0.0,
        project=str(RUNS_DIR / "finetune"),
        name="finetune_dec05",
        exist_ok=True,
        verbose=False,
    )

    train_min = t4._train_with_oom_fallback(start_weights, train_kwargs)
    _cleanup_cuda()

    # 2. Epoch selection strictly on 3 held-out VALID sets (WD_valid + Dec04_valid + Dec05_valid)
    ckpts = t4._collect_checkpoints(FINETUNE_DEC05_DIR, min_epoch_1based=1, include_best_last=True)
    print(f"\n[select_dec05] Scoring {len(ckpts)} checkpoints across ALL 3 VALIDATION DOMAINS (zero test leakage):", flush=True)
    rows = []
    for label, ep1, ck_path in ckpts:
        net = YOLO(str(ck_path))
        wd_v = score_fight(ck_path, imgsz=IMGSZ, split="valid", net=net)
        d4_v = t4.score_dec04_valid(ck_path, imgsz=IMGSZ, net=net)
        d5_v = score_two_robot_dir(ck_path, DEC05_DIR / "valid", imgsz=IMGSZ, net=net)
        tri_score = round((wd_v["fight"] + d4_v["dec04_clean"] + d5_v["fight"]) / 3.0, 4)
        row = {
            "label": label,
            "epoch": ep1,
            "tri_score": tri_score,
            "wd_valid_fight": wd_v["fight"],
            "wd_valid_extra": wd_v["extra_dets"],
            "dec04_valid_clean": d4_v["dec04_clean"],
            "dec05_valid_fight": d5_v["fight"],
            "dec05_valid_nem": d5_v["nemesis"],
            "dec05_valid_opp": d5_v["opponent"],
            "dec05_valid_mixed": d5_v["mixed_up"],
            "dec05_valid_extra": d5_v["extra_dets"],
            "file": str(ck_path),
        }
        rows.append(row)
        print(
            f"  {label:10s} | tri={tri_score:.4f} | WD_val={wd_v['fight']:.4f} (ext={wd_v['extra_dets']:.3f}) | "
            f"Dec4_val={d4_v['dec04_clean']:.4f} | Dec5_val={d5_v['fight']:.4f} "
            f"(nem={d5_v['nemesis']:.4f} opp={d5_v['opponent']:.4f} mix={d5_v['mixed_up']:.4f} ext={d5_v['extra_dets']:.3f})",
            flush=True,
        )
        del net
        _cleanup_cuda()

    best = max(
        rows,
        key=lambda r: (
            r["tri_score"],
            r["dec05_valid_fight"],
            r["dec04_valid_clean"],
            r["wd_valid_fight"],
            -r["dec05_valid_extra"] - r["wd_valid_extra"],
        ),
    )
    chosen_pt = FINETUNE_DEC05_DIR / "weights" / "chosen.pt"
    strip_optimizer(best["file"], str(chosen_pt))
    for ep_file in (FINETUNE_DEC05_DIR / "weights").glob("epoch*.pt"):
        ep_file.unlink()
    print(f"[select_dec05] WINNER: {best['label']} (tri_score={best['tri_score']:.4f}) -> {chosen_pt}", flush=True)

    # 3. Final Head-to-Head on HELD-OUT TEST SETS (WD_test + Dec04_valid + Dec05_test + Dec05_valid)
    print("\n[eval_dec05] Running final 3-domain head-to-head benchmark...", flush=True)
    eval_models = [
        ("baseline", BASELINE_PT),
        ("finetune_dec04", PREV_DEPLOYED_PT),
        ("finetune_dec05", chosen_pt),
    ]
    comparison = {}
    for name, wpath in eval_models:
        if not wpath.is_file():
            continue
        net = YOLO(str(wpath))
        wd_test = score_fight(wpath, imgsz=IMGSZ, split="test", net=net)
        d4_val_res = t4.score_dec04_valid(wpath, imgsz=IMGSZ, net=net)
        d5_val_res = score_two_robot_dir(wpath, DEC05_DIR / "valid", imgsz=IMGSZ, net=net)
        d5_tst_res = score_two_robot_dir(wpath, DEC05_DIR / "test", imgsz=IMGSZ, net=net)
        comparison[name] = {
            "wd_test": wd_test,
            "dec04_gold_forks_valid": d4_val_res,
            "dec05_black_wedge_valid": d5_val_res,
            "dec05_black_wedge_test": d5_tst_res,
        }
        print(
            f"  {name:16s} | WD_TEST={wd_test['fight']:.4f} (ext={wd_test['extra_dets']:.3f}) | "
            f"Dec04_Forks={d4_val_res['dec04_clean']:.4f} | "
            f"Dec05_Wedge_TEST={d5_tst_res['fight']:.4f} (nem={d5_tst_res['nemesis']:.4f}, opp={d5_tst_res['opponent']:.4f}, ext={d5_tst_res['extra_dets']:.3f}) | "
            f"Dec05_Wedge_VAL={d5_val_res['fight']:.4f}",
            flush=True,
        )
        del net
        _cleanup_cuda()

    # 4. Archive & deploy chosen.pt + export TensorRT FP16 engine
    ARCHIVE_DIR.mkdir(parents=True, exist_ok=True)
    shutil.copy2(chosen_pt, ARCHIVE_DIR / "all_fixes_1280_finetune_dec05.pt")
    shutil.copy2(chosen_pt, DEPLOY_PT)
    print(f"[deploy] Installed {chosen_pt} -> {DEPLOY_PT}", flush=True)

    cmd = [
        str(REPO_ROOT / ".venv" / "bin" / "python"),
        "-u",
        str(REPO_ROOT / "scripts" / "tools" / "export_tensorrt.py"),
        str(DEPLOY_PT),
    ]
    print(f"[tensorrt] Exporting FP16 engine: {' '.join(cmd)}", flush=True)
    subprocess.run(cmd, check=True)

    # Verify TensorRT engine on Dec05_test + WD_test
    trt_net = YOLO(str(DEPLOY_ENGINE), task="segment")
    trt_wd_test = score_fight(DEPLOY_ENGINE, imgsz=IMGSZ, split="test", net=trt_net)
    trt_d5_test = score_two_robot_dir(DEPLOY_ENGINE, DEC05_DIR / "test", imgsz=IMGSZ, net=trt_net)
    del trt_net
    _cleanup_cuda()

    report = {
        "train_minutes": round(train_min, 2),
        "selected_checkpoint": {k: v for k, v in best.items() if k != "file"},
        "epoch_table": [{k: v for k, v in r.items() if k != "file"} for r in rows],
        "comparison": comparison,
        "tensorrt_engine_eval": {
            "wd_test": trt_wd_test,
            "dec05_black_wedge_test": trt_d5_test,
        },
    }
    (RUNS_DIR / "dec05_comparison_report.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print("\n[DONE] Full Dec 5 fine-tune & TensorRT report:", json.dumps(report["tensorrt_engine_eval"], indent=2), flush=True)
    return report


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", choices=("build", "train", "all"), default="all")
    ap.add_argument("--epochs", type=int, default=8)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--workers", type=int, default=6)
    args = ap.parse_args()

    if args.stage in ("build", "all"):
        build_dec05_dataset()
    if args.stage in ("train", "all"):
        train_and_export_dec05(epochs=args.epochs, batch=args.batch, workers=args.workers)


if __name__ == "__main__":
    main()
