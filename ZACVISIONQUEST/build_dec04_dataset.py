"""
Build an ultra-clean, zero-leak, SAM 2.1-segmented YOLO segmentation dataset from
visually audited Dec 4, 2026 BattleBox recordings.

Usage:
    /home/arc-lab-pc/ZAC_AUTON/.venv/bin/python /home/arc-lab-pc/ZAC_AUTON/ZACVISIONQUEST/build_dec04_dataset.py

Outputs under /home/arc-lab-pc/ZAC_AUTON/ZACVISIONQUEST/dataset/dec04_clean/:
    train/{images,labels}/        real solo Nemesis, real solo Opponent, 2-robot composites, empty hard negatives
    valid/{images,labels}/        100% pure real held-out frames (disjoint late 213524 + disjoint 200120 clips)
    data_dec04_valid.yaml         YOLO validation YAML (0: robot, 1: nemesis)
    preview_train_nemesis.jpg     24 random real solo Nemesis train frames (red = nemesis)
    preview_train_opponent.jpg    24 random real solo Opponent train frames (green = robot)
    preview_train_composites.jpg  24 random 2-robot synthetic composites
    preview_valid.jpg             24 random held-out valid frames (12 Nemesis + 12 Opponent)
    audit_frames.csv              per-frame accept/reject log
    manifest_sources.csv          exact provenance of every written image for zero-leak auditing
"""
import argparse
import csv
import random
import shutil
import sys
import time
from collections import Counter
from multiprocessing import Pool
from pathlib import Path

import cv2
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from paste_fights import cut, cutouts, polygon  # noqa: E402
from USETHISFORFINETUNE import opponents as load_tv_unity_opponents  # noqa: E402

DATA = HERE / "dataset"
OUT_DEFAULT = DATA / "dec04_clean"
REC = Path("/home/arc-lab-pc/ZAC_AUTON/nemesis_dashboard/saved_camera_recordings/auto")
YOLO_WEIGHTS = Path("/home/arc-lab-pc/ZAC_AUTON/nemesis_dashboard/YOLO_models/archive/all_fixes_1280_baseline.pt")
SAM_WEIGHTS = HERE / "weights" / "sam2.1_b.pt"

ROBOT, NEMESIS = 0, 1

# Exact visually audited Dec 4 source segments (ALL orient="normal", upright)
EMPTY_VIDEO = REC / "20261204_201230" / "preview_20261204_202041_508608.mp4"
EMPTY_RANGE = (500.0, 3900.0)

NEMESIS_TRAIN_SPECS = [
    ("nem_tr_213718", REC / "20261204_213524" / "preview_20261204_213718_572479.mp4", [(0.0, 19.0)]),
    ("nem_tr_213524", REC / "20261204_213524" / "video.mp4", [
        (0.0, 21.0),
        (52.0, 96.0),
        (105.0, 120.0),
        (124.0, 158.0),
        (168.0, 173.0),
        (803.0, 815.0),
        (883.0, 894.0),
        (1018.0, 1059.0),
        (1154.0, 1178.0),
    ]),
]

NEMESIS_VALID_SPECS = [
    ("nem_va_213524", REC / "20261204_213524" / "video.mp4", [
        (1246.0, 1264.0),
        (1419.0, 1431.0),
        (1472.0, 1501.0),
        (1507.0, 1518.0),
    ]),
]

OPPONENT_TRAIN_SPECS = [
    ("opp_tr_200455", REC / "20261204_200120" / "preview_20261204_200455_474339.mp4", [(0.0, 14.4)]),
    ("opp_tr_200513", REC / "20261204_200120" / "preview_20261204_200513_015151.mp4", [(4.0, 31.0)]),
    ("opp_tr_200629", REC / "20261204_200120" / "preview_20261204_200629_479566.mp4", [(31.0, 89.2)]),
]

OPPONENT_VALID_SPECS = [
    ("opp_va_200808", REC / "20261204_200120" / "preview_20261204_200808_353975.mp4", [(0.0, 25.0)]),
    ("opp_va_video", REC / "20261204_200120" / "video.mp4", [(0.0, 4.0), (9.0, 15.7)]),
]

# BattleBox floor ROIs verified on coordinate grids (213524: 2448x1166, 200120: 2448x2048, delta_y = +880)
# Detection ROI: includes full drivable floor + left shelf + far wall, excludes outside-glass, ceiling & right wall LED bar
FLOOR_DETECT_213524 = np.array([
    [590, 52], [1540, 42], [1705, 175], [1940, 385], [2130, 560],
    [2240, 740], [2140, 890], [1890, 1030], [1520, 1135], [960, 1135],
    [560, 1020], [340, 850], [155, 590], [175, 455], [360, 285],
], np.int32)

# Safe paste ROI: comfortably inside walls & camera bezel so pasted robots stay realistically on the floor
FLOOR_PASTE_213524 = np.array([
    [660, 105], [1480, 95], [1660, 220], [1900, 430], [2100, 640],
    [2080, 780], [1850, 950], [1480, 1040], [980, 1040],
    [620, 940], [390, 780], [260, 560], [500, 430], [640, 220],
], np.int32)

FLOOR_DETECT_200120 = FLOOR_DETECT_213524.copy()
FLOOR_DETECT_200120[:, 1] = np.clip(FLOOR_DETECT_200120[:, 1] + 880, 0, 2047)

FLOOR_PASTE_200120 = FLOOR_PASTE_213524.copy()
FLOOR_PASTE_200120[:, 1] = np.clip(FLOOR_PASTE_200120[:, 1] + 880, 0, 2047)


# ---------------------------------------------------------------- helpers

def poly_mask(shape, poly):
    return cv2.fillPoly(np.zeros(shape[:2], np.uint8), [np.asarray(poly, np.int32)], 1)


def iou(a, b):
    return float((a & b).sum()) / max(float((a | b).sum()), 1.0)


def mask_side(m):
    return float(np.sqrt(max(int(m.sum()), 1)))


def mask_centroid(m):
    ys, xs = np.nonzero(m)
    return float(xs.mean()), float(ys.mean())


def mask_bbox(m):
    ys, xs = np.nonzero(m)
    return int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max())


def hsv_hist(img, mask):
    h = cv2.calcHist([cv2.cvtColor(img, cv2.COLOR_BGR2HSV)], [0, 1], mask, [18, 8], [0, 180, 0, 256])
    return cv2.normalize(h, h).flatten()


def smooth_for_diff(img):
    return cv2.GaussianBlur(cv2.medianBlur(img, 5), (9, 9), 0)


def sample_clip_frames(video, ranges, step_s, max_frames=None):
    """Sample frames every `step_s` seconds inside `ranges` using fast sequential/seek decoding.
    Returns [(frame_idx, seconds, bgr_img), ...].
    """
    cap = cv2.VideoCapture(str(video))
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    if total <= 0:
        raise RuntimeError(f"Cannot read video {video}")
    targets = []
    for a, b in ranges:
        t = a
        while t < b - 1e-6:
            fidx = min(int(round(t * fps)), total - 1)
            if not targets or fidx > targets[-1][0]:
                targets.append((fidx, fidx / fps))
            t += step_s
    if max_frames and len(targets) > max_frames:
        idx = np.linspace(0, len(targets) - 1, max_frames).astype(int)
        targets = [targets[i] for i in idx]

    out = []
    cur = -1
    for fidx, sec in targets:
        if cur < 0 or fidx - cur > int(fps * 3):
            cap.set(cv2.CAP_PROP_POS_FRAMES, fidx)
            ok, img = cap.read()
            cur = fidx + 1
        else:
            while cur < fidx:
                if not cap.grab():
                    ok = False
                    break
                cur += 1
            ok, img = cap.read()
            cur += 1
        if ok and img is not None:
            out.append((fidx, sec, img))
    cap.release()
    return out


def compute_median_bg(video, ranges, n_samples=60):
    tot_dur = sum(b - a for a, b in ranges)
    step_s = max(tot_dur / max(n_samples, 1), 0.1)
    sampled = sample_clip_frames(video, ranges, step_s, max_frames=n_samples)
    imgs = [img for _, _, img in sampled]
    return np.median(np.stack(imgs), axis=0).astype(np.uint8)


def extract_empty_frames(video, time_range, bg_empty, fm_213524, n_target=80):
    """Extract ~n_target pristine empty BattleBox frames verified to have zero moving blobs on the floor."""
    a, b = time_range
    # Oversample slightly in case any frame has an anomaly
    step_s = (b - a) / (n_target + 15)
    raw = sample_clip_frames(video, [(a, b)], step_s, max_frames=n_target + 15)
    bg_s = smooth_for_diff(bg_empty)
    bg_med = float(np.median(bg_empty[fm_213524 > 0]))
    clean = []
    for fidx, sec, img in raw:
        f_med = float(np.median(img[fm_213524 > 0]))
        gain = bg_med / max(f_med, 1.0)
        fa = np.clip(img.astype(np.float32) * gain, 0, 255).astype(np.uint8)
        d = cv2.absdiff(smooth_for_diff(fa), bg_s).max(axis=2)
        m = ((d > 25) & (fm_213524 > 0)).astype(np.uint8)
        m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
        cnt, _, stats, _ = cv2.connectedComponentsWithStats(m)
        max_blob = max((stats[i, cv2.CC_STAT_AREA] for i in range(1, cnt)), default=0)
        if max_blob < 300:
            clean.append((fidx, sec, img))
    if len(clean) > n_target:
        pick = np.linspace(0, len(clean) - 1, n_target).astype(int)
        clean = [clean[i] for i in pick]
    return clean


def compute_motion(img, bg_s, bg_med, fm, alt_bg_s=None, alt_bg_med=None):
    """Adaptive brightness-matched floor motion mask. Returns (motion_u8, thr, diff_u8)."""
    f_med = float(np.median(img[fm > 0]))
    fa = np.clip(img.astype(np.float32) * (bg_med / max(f_med, 1.0)), 0, 255).astype(np.uint8)
    fa_s = smooth_for_diff(fa)
    d = cv2.absdiff(fa_s, bg_s).max(axis=2)
    if alt_bg_s is not None and alt_bg_med is not None:
        fa2 = np.clip(img.astype(np.float32) * (alt_bg_med / max(f_med, 1.0)), 0, 255).astype(np.uint8)
        d2 = cv2.absdiff(smooth_for_diff(fa2), alt_bg_s).max(axis=2)
        d = np.minimum(d, d2)
    vals = d[fm > 0]
    p95 = float(np.percentile(vals, 95))
    thr = float(np.clip(p95 * 2.0 + 4.0, 15.0, 28.0))
    m = ((d > thr) & (fm > 0)).astype(np.uint8)
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((23, 23), np.uint8))
    return m, thr, d


def yolo_floor_detections(net, img, fm, conf=0.15):
    """Baseline YOLO masks inside floor ROI, merged across classes (ignoring class!)."""
    r = net.predict(img, imgsz=1280, conf=conf, verbose=False)[0]
    if r.masks is None:
        return []
    H, W = img.shape[:2]
    raw = []
    for p in r.masks.xy:
        if len(p) < 3:
            continue
        m = poly_mask((H, W), p)
        if m.sum() < 200:
            continue
        cx, cy = mask_centroid(m)
        if 0 <= int(cy) < H and 0 <= int(cx) < W and fm[int(cy), int(cx)] > 0:
            raw.append(m)
    # Merge overlapping masks regardless of class
    merged = []
    for m in raw:
        for i, o in enumerate(merged):
            if (m & o).sum() > 0.25 * min(m.sum(), o.sum()):
                merged[i] = m | o
                break
        else:
            merged.append(m)
    return merged


def sam_crop_segment(
    sam, img, cand_mask, yolo_mask=None, move_mask=None, diff_map=None, diff_thr=20.0,
    pad_frac=0.06, min_pad=8, min_crop=448, max_refine=4
):
    """Prompt SAM 2.1 on a high-res padded crop around `cand_mask`.
    If SAM bleeds onto static floor features (e.g. killsaw floor vents or shelf paint),
    iteratively re-prompt with negative points on the static bleed lobe.
    Returns (full_mask, crop_border_touch_px, residual_bleed_px) or (None, 0, 0).
    """
    H, W = img.shape[:2]
    x0, y0, x1, y1 = mask_bbox(cand_mask)
    bw, bh = max(x1 - x0, 16), max(y1 - y0, 16)
    pad = max(min_pad, int(pad_frac * max(bw, bh)))
    bx0, by0 = max(0, x0 - pad), max(0, y0 - pad)
    bx1, by1 = min(W - 1, x1 + pad), min(H - 1, y1 + pad)

    cx, cy = (bx0 + bx1) / 2.0, (by0 + by1) / 2.0
    cw = max(int((bx1 - bx0) * 2.6), min_crop)
    ch = max(int((by1 - by0) * 2.6), min_crop)
    cw, ch = min(cw, W), min(ch, H)
    rx0 = max(0, min(W - cw, int(round(cx - cw / 2.0))))
    ry0 = max(0, min(H - ch, int(round(cy - ch / 2.0))))
    rx1, ry1 = rx0 + cw, ry0 + ch

    crop = img[ry0:ry1, rx0:rx1]
    lbox = [bx0 - rx0, by0 - ry0, bx1 - rx0, by1 - ry0]

    # Positive anchor at deepest interior point of moving robot core
    core = (yolo_mask & move_mask) if (yolo_mask is not None and move_mask is not None and (yolo_mask & move_mask).sum() > 80) else cand_mask
    dt = cv2.distanceTransform(core, cv2.DIST_L2, 5)
    py, px = np.unravel_index(np.argmax(dt), dt.shape)
    pts = [[int(px - rx0), int(py - ry0)]]
    labs = [1]

    support = None
    if move_mask is not None and diff_map is not None:
        support = cv2.dilate(move_mask, np.ones((9, 9), np.uint8))
        if yolo_mask is not None:
            support = support | yolo_mask
    bleed_diff_thr = min(18.0, max(12.0, diff_thr * 0.85))

    full = None
    border_touch = 0
    residual_bleed = 0

    for it in range(1 + max_refine):
        kwargs = dict(bboxes=[lbox], verbose=False)
        if it > 0:
            kwargs["points"] = [pts]
            kwargs["labels"] = [labs]
        r = sam(crop, **kwargs)[0]
        if r.masks is None:
            return None, 0, 0
        m = r.masks.data[0].cpu().numpy().astype(np.uint8)
        if m.shape != crop.shape[:2]:
            m = cv2.resize(m, (crop.shape[1], crop.shape[0]), interpolation=cv2.INTER_NEAREST)

        # Check if SAM bled to internal crop boundary (not the actual image border)
        border_touch = 0
        if rx0 > 0:
            border_touch += int(m[:, 0].sum())
        if rx1 < W:
            border_touch += int(m[:, -1].sum())
        if ry0 > 0:
            border_touch += int(m[0, :].sum())
        if ry1 < H:
            border_touch += int(m[-1, :].sum())

        full = np.zeros((H, W), np.uint8)
        full[ry0:ry1, rx0:rx1] = m

        if support is None:
            return full, border_touch, 0

        bleed = (full & (1 - support) & (diff_map < bleed_diff_thr)).astype(np.uint8)
        bleed = cv2.morphologyEx(bleed, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
        residual_bleed = int(bleed.sum())
        cnt, blab, bstats, _ = cv2.connectedComponentsWithStats(bleed)
        big = sorted(
            [(int(bstats[i, cv2.CC_STAT_AREA]), i) for i in range(1, cnt) if bstats[i, cv2.CC_STAT_AREA] >= 220],
            reverse=True,
        )
        if not big or it == max_refine:
            return full, border_touch, residual_bleed
        # Place negative prompt at deepest interior point of largest static bleed lobe
        bmask = (blab == big[0][1]).astype(np.uint8)
        bdt = cv2.distanceTransform(bmask, cv2.DIST_L2, 5)
        ny, nx = np.unravel_index(np.argmax(bdt), bdt.shape)
        pts.append([int(nx - rx0), int(ny - ry0)])
        labs.append(0)

    return full, border_touch, residual_bleed


def extract_and_label_group(
    specs, cls_id, split_name, fm, bg_map, alt_bg_map,
    yolo_net, sam_net, step_s, size_fit=None, require_yolo=False
):
    """Extract frames for a group of clips, localize single robot via YOLO + motion,
    segment via crop-prompted SAM 2.1, and validate mask geometry, color, and single-blob purity.

    Returns (accepted_records, audit_rows, fitted_size_poly).
    Each accepted_record is a dict with keys:
        stem, clip_tag, video, frame_idx, seconds, cls, split, img, mask, poly, floor_med, method
    """
    candidates = []
    audit = []

    for clip_tag, video, ranges in specs:
        t0 = time.time()
        frames = sample_clip_frames(video, ranges, step_s)
        bg = bg_map[clip_tag]
        bg_s = smooth_for_diff(bg)
        bg_med = float(np.median(bg[fm > 0]))
        alt_bg = alt_bg_map.get(clip_tag) if alt_bg_map else None
        alt_bg_s = smooth_for_diff(alt_bg) if alt_bg is not None else None
        alt_bg_med = float(np.median(alt_bg[fm > 0])) if alt_bg is not None else None

        clip_ok = 0
        for fidx, sec, img in frames:
            stem = f"{clip_tag}_f{fidx:06d}"
            move, thr, diff_map = compute_motion(img, bg_s, bg_med, fm, alt_bg_s, alt_bg_med)
            dets = yolo_floor_detections(yolo_net, img, fm, conf=0.15)
            moving_dets = [d for d in dets if (d & move).sum() >= max(150, int(0.18 * d.sum()))]

            cand = None
            method = None
            yolo_mask = None
            reject_reason = None

            if len(moving_dets) > 1:
                reject_reason = f"multi_yolo_moving({len(moving_dets)})"
            elif len(moving_dets) == 1:
                yolo_mask = moving_dets[0]
                near = cv2.dilate(yolo_mask, np.ones((29, 29), np.uint8))
                # Connect any motion pixels overlapping near-zone (captures thin forks without grabbing distant killsaws!)
                cand = yolo_mask | (move & near)
                method = "yolo+motion"
            elif require_yolo:
                reject_reason = "no_yolo_moving"
            else:
                # Fallback to single moving connected component on floor
                mc = cv2.morphologyEx(move, cv2.MORPH_CLOSE, np.ones((31, 31), np.uint8))
                cnt, lab, stats, _ = cv2.connectedComponentsWithStats(mc)
                blobs = sorted(
                    [(int(stats[i, cv2.CC_STAT_AREA]), i) for i in range(1, cnt) if stats[i, cv2.CC_STAT_AREA] >= 350],
                    reverse=True,
                )
                if len(blobs) == 0:
                    reject_reason = "no_moving_blob"
                elif len(blobs) >= 2 and blobs[1][0] >= 550 and blobs[1][0] >= 0.30 * blobs[0][0]:
                    reject_reason = f"multi_motion_blobs({blobs[0][0]},{blobs[1][0]})"
                elif blobs[0][0] < 500:
                    reject_reason = f"tiny_motion_blob({blobs[0][0]})"
                else:
                    cand = (lab == blobs[0][1]).astype(np.uint8)
                    method = "motion_blob"

            if reject_reason is not None:
                audit.append((split_name, clip_tag, fidx, f"{sec:.2f}", "rejected", reject_reason))
                continue

            # Sanity-check candidate bbox isn't absurdly huge (e.g. light flicker / glare)
            cx0, cy0, cx1, cy1 = mask_bbox(cand)
            if (cx1 - cx0) > 650 or (cy1 - cy0) > 650:
                audit.append((split_name, clip_tag, fidx, f"{sec:.2f}", "rejected", f"cand_too_large({cx1-cx0}x{cy1-cy0})"))
                continue

            sam_m, border_touch, residual_bleed = sam_crop_segment(
                sam_net, img, cand, yolo_mask=yolo_mask, move_mask=move, diff_map=diff_map, diff_thr=thr,
            )
            if sam_m is None or sam_m.sum() < 250:
                audit.append((split_name, clip_tag, fidx, f"{sec:.2f}", "rejected", "sam_empty"))
                continue
            if border_touch > 12:
                audit.append((split_name, clip_tag, fidx, f"{sec:.2f}", "rejected", f"sam_bled_crop({border_touch})"))
                continue
            if residual_bleed >= 450 and residual_bleed >= 0.15 * sam_m.sum():
                audit.append((split_name, clip_tag, fidx, f"{sec:.2f}", "rejected", f"sam_static_bleed({residual_bleed})"))
                continue

            # Restrict to floor & verify SAM stayed tight around candidate
            sam_on_floor = sam_m & fm
            if sam_on_floor.sum() < 0.85 * sam_m.sum():
                audit.append((split_name, clip_tag, fidx, f"{sec:.2f}", "rejected", "sam_off_floor"))
                continue

            dil_cand = cv2.dilate(cand, np.ones((21, 21), np.uint8))
            prec_in_cand = float((sam_m & dil_cand).sum()) / max(float(sam_m.sum()), 1.0)
            iou_cand = iou(sam_m, cand)
            iou_yolo = iou(sam_m, yolo_mask) if yolo_mask is not None else 0.0
            best_iou = max(iou_cand, iou_yolo)

            if prec_in_cand < 0.72 or best_iou < 0.35:
                audit.append((
                    split_name, clip_tag, fidx, f"{sec:.2f}", "rejected",
                    f"sam_disagree(iou={best_iou:.2f},prec={prec_in_cand:.2f})",
                ))
                continue

            # Keep largest connected component of SAM mask (avoid detached pixel specks)
            scnt, slab, sstats, _ = cv2.connectedComponentsWithStats(sam_m)
            if scnt <= 1:
                audit.append((split_name, clip_tag, fidx, f"{sec:.2f}", "rejected", "sam_no_cc"))
                continue
            main_i = 1 + int(np.argmax(sstats[1:, cv2.CC_STAT_AREA]))
            main_m = (slab == main_i).astype(np.uint8)
            if main_m.sum() < 0.78 * sam_m.sum():
                audit.append((split_name, clip_tag, fidx, f"{sec:.2f}", "rejected", "sam_fragmented"))
                continue

            poly = polygon(main_m)
            if poly is None:
                audit.append((split_name, clip_tag, fidx, f"{sec:.2f}", "rejected", "poly_too_small"))
                continue
            hull_area = float(cv2.contourArea(cv2.convexHull(poly)))
            solidity = float(cv2.contourArea(poly)) / max(hull_area, 1.0)
            if solidity < 0.50:
                audit.append((split_name, clip_tag, fidx, f"{sec:.2f}", "rejected", f"low_solidity({solidity:.2f})"))
                continue

            candidates.append(dict(
                stem=stem, clip_tag=clip_tag, video=str(video), frame_idx=fidx, seconds=sec,
                cls=cls_id, split=split_name, img=img, mask=main_m, poly=poly.astype(np.float32),
                move=move, floor_med=float(np.median(img[fm > 0])), method=method,
                hist=hsv_hist(img, main_m),
            ))
            clip_ok += 1

        print(f"  [{split_name}] {clip_tag}: {clip_ok}/{len(frames)} initial SAM candidates ({time.time()-t0:.1f}s)", flush=True)

    if not candidates:
        raise RuntimeError(f"No SAM candidates survived for {split_name}!")

    # Fit or reuse linear size-vs-row model: side(y) = a * y + b
    ys = np.array([mask_centroid(c["mask"])[1] for c in candidates], np.float64)
    sides = np.array([mask_side(c["mask"]) for c in candidates], np.float64)
    if size_fit is None:
        if len(candidates) >= 10:
            fit = np.polyfit(ys, sides, 1)
            for _ in range(3):
                pred = np.polyval(fit, ys)
                keep = np.abs(sides / np.maximum(pred, 10.0) - 1.0) < 0.35
                if keep.sum() >= 10:
                    fit = np.polyfit(ys[keep], sides[keep], 1)
            size_fit = fit
        else:
            size_fit = np.array([0.0, float(np.median(sides))])

    def expected_side(y):
        return max(float(np.polyval(size_fit, y)), 25.0)

    # Per-clip typical HSV histogram (handles distinct white-balance/exposure across 200120 clips!)
    clip_typical_hist = {}
    for clip_tag in {c["clip_tag"] for c in candidates}:
        hs = [c["hist"] for c in candidates if c["clip_tag"] == clip_tag]
        clip_typical_hist[clip_tag] = np.median(np.stack(hs), axis=0).astype(np.float32)

    # Final strict consistency filter: size vs row, color histogram, and NO second robot-sized moving blob!
    accepted = []
    for c in candidates:
        m = c["mask"]
        cx, cy = mask_centroid(m)
        s = mask_side(m)
        exp_s = expected_side(cy)
        rel_err = abs(s / exp_s - 1.0)
        if rel_err > 0.36:
            audit.append((split_name, c["clip_tag"], c["frame_idx"], f"{c['seconds']:.2f}",
                          "rejected", f"size_outlier(s={s:.1f},exp={exp_s:.1f})"))
            continue

        corr = float(cv2.compareHist(c["hist"], clip_typical_hist[c["clip_tag"]], cv2.HISTCMP_CORREL))
        if corr < 0.45:
            audit.append((split_name, c["clip_tag"], c["frame_idx"], f"{c['seconds']:.2f}",
                          "rejected", f"color_outlier(corr={corr:.2f})"))
            continue

        # Second robot-sized moving blob check anywhere else on the floor
        other_move = c["move"] & (1 - cv2.dilate(m, np.ones((55, 55), np.uint8)))
        cnt, _, stats, cents = cv2.connectedComponentsWithStats(other_move)
        has_second = False
        second_info = ""
        for i in range(1, cnt):
            area = int(stats[i, cv2.CC_STAT_AREA])
            if area < 450:
                continue
            by = float(cents[i][1])
            bside = float(np.sqrt(area))
            if bside >= 0.45 * expected_side(by):
                has_second = True
                second_info = f"area={area},side={bside:.0f},exp={expected_side(by):.0f}"
                break
        if has_second:
            audit.append((split_name, c["clip_tag"], c["frame_idx"], f"{c['seconds']:.2f}",
                          "rejected", f"second_moving_blob({second_info})"))
            continue

        # Clean up heavy temporary keys before keeping
        c.pop("move", None)
        c.pop("hist", None)
        accepted.append(c)
        audit.append((split_name, c["clip_tag"], c["frame_idx"], f"{c['seconds']:.2f}",
                      "accepted", f"{c['method']}(s={s:.1f},exp={exp_s:.1f},corr={corr:.2f})"))

    print(f"  [{split_name}] FINAL ACCEPTED: {len(accepted)}/{len(candidates)} "
          f"(size fit: side(y) = {size_fit[0]:.4f}*y + {size_fit[1]:.1f})", flush=True)
    return accepted, audit, size_fit


# ---------------------------------------------------------------- saving real frames

def write_yolo_sample(out_dir, name, img, rows):
    H, W = img.shape[:2]
    img_path = out_dir / "images" / f"{name}.jpg"
    lbl_path = out_dir / "labels" / f"{name}.txt"
    cv2.imwrite(str(img_path), img, [cv2.IMWRITE_JPEG_QUALITY, 94])
    with open(lbl_path, "w") as fh:
        for cls_id, poly in rows:
            coords = " ".join(f"{np.clip(x / W, 0.0, 1.0):.6f} {np.clip(y / H, 0.0, 1.0):.6f}" for x, y in poly)
            fh.write(f"{cls_id} {coords}\n")
    return img_path


# ---------------------------------------------------------------- synthetic composites (TRAIN ONLY!)

_STATE = {}


def init_worker(state):
    global _STATE
    _STATE = state


def sample_point_in_poly(poly, rng):
    x0, y0, w, h = cv2.boundingRect(poly)
    for _ in range(300):
        x, y = rng.uniform(x0, x0 + w), rng.uniform(y0, y0 + h)
        if cv2.pointPolygonTest(poly, (float(x), float(y)), False) >= 0:
            return float(x), float(y)
    return float(x0 + w / 2.0), float(y0 + h / 2.0)


def clamp_point_to_poly(x, y, poly):
    if cv2.pointPolygonTest(poly, (float(x), float(y)), False) >= 0:
        return float(x), float(y)
    # Pull toward polygon centroid until inside
    cx, cy = float(poly[:, 0].mean()), float(poly[:, 1].mean())
    for alpha in np.linspace(0.1, 1.0, 10):
        nx = x * (1 - alpha) + cx * alpha
        ny = y * (1 - alpha) + cy * alpha
        if cv2.pointPolygonTest(poly, (float(nx), float(ny)), False) >= 0:
            return float(nx), float(ny)
    return cx, cy


def cut_disk_item(item):
    """Load (img_path, poly_px, src_floor_med_or_None) -> (crop_bgr, mask_u8_255, src_floor_med)."""
    img_path, poly, src_med = item
    img = cv2.imread(str(img_path))
    H, W = img.shape[:2]
    x0 = max(0, int(np.floor(poly[:, 0].min())))
    y0 = max(0, int(np.floor(poly[:, 1].min())))
    x1 = min(W, int(np.ceil(poly[:, 0].max())))
    y1 = min(H, int(np.ceil(poly[:, 1].max())))
    mask = cv2.fillPoly(np.zeros((H, W), np.uint8), [poly.astype(np.int32)], 255)
    return img[y0:y1, x0:x1], mask[y0:y1, x0:x1], src_med


def paste_cutout(canvas, crop, mask, cx, cy, target_side, rng, src_med=None, dst_med=None, block=None):
    """Paste cutout resized to sqrt(area) = target_side, brightness-matched if src_med/dst_med given."""
    H, W = canvas.shape[:2]
    cur_side = max(float(np.sqrt((mask > 127).sum())), 1.0)
    scale = target_side / cur_side
    w = max(int(round(crop.shape[1] * scale)), 2)
    h = max(int(round(crop.shape[0] * scale)), 2)
    interp = cv2.INTER_AREA if scale < 1.0 else cv2.INTER_LINEAR
    crop = cv2.resize(crop, (w, h), interpolation=interp)
    mask = cv2.resize(mask, (w, h), interpolation=cv2.INTER_LINEAR)

    if rng.random() < 0.5:
        crop, mask = cv2.flip(crop, 1), cv2.flip(mask, 1)
    if rng.random() < 0.5:
        k = int(rng.integers(1, 4))
        crop, mask = np.rot90(crop, k).copy(), np.rot90(mask, k).copy()
        h, w = crop.shape[:2]

    blur = rng.uniform(0.0, 1.3)
    if blur > 0.35:
        crop = cv2.GaussianBlur(crop, (0, 0), blur)

    gain = 1.0
    if src_med is not None and dst_med is not None:
        gain = float(np.clip(dst_med / max(src_med, 10.0), 0.55, 2.3))
    gain *= float(rng.uniform(0.80, 1.18))
    crop = np.clip(crop.astype(np.float32) * gain, 0, 255)

    x0, y0 = int(round(cx - w / 2.0)), int(round(cy - h / 2.0))
    ax0, ay0 = max(x0, 0), max(y0, 0)
    ax1, ay1 = min(x0 + w, W), min(y0 + h, H)
    full = np.zeros((H, W), np.uint8)
    if ax1 <= ax0 or ay1 <= ay0:
        return full, 0

    sub = (slice(ay0 - y0, ay1 - y0), slice(ax0 - x0, ax1 - x0))
    alpha = cv2.GaussianBlur(mask[sub].astype(np.float32) / 255.0, (0, 0), 0.8)
    whole = int((alpha > 0.5).sum())
    if block is not None:
        alpha = alpha * (1.0 - block[ay0:ay1, ax0:ax1].astype(np.float32))
    region = canvas[ay0:ay1, ax0:ax1].astype(np.float32)
    canvas[ay0:ay1, ax0:ax1] = np.clip(crop[sub] * alpha[..., None] + region * (1.0 - alpha[..., None]), 0, 255).astype(np.uint8)
    full[ay0:ay1, ax0:ax1] = (alpha > 0.5).astype(np.uint8)
    return full, whole


def make_composite(job):
    idx, kind, seed = job
    rng = np.random.default_rng(seed)
    S = _STATE
    out_dir = S["out_train"]

    def size_213524(y):
        return max(float(np.polyval(S["fit_nem"], y)), 28.0)

    def size_200120(y):
        return max(float(np.polyval(S["fit_opp"], y)), 28.0)

    def pick_opponent():
        # 30% Dec 4 200120 train opponent cutouts + 70% TV/Unity opponent cutouts
        if S["opp_dec04"] and rng.random() < 0.30:
            item = S["opp_dec04"][int(rng.integers(len(S["opp_dec04"])))]
            return item, "dec04_200120"
        item = S["opp_tv_unity"][int(rng.integers(len(S["opp_tv_unity"])))]
        return item, "tv_unity"

    sources = []

    if kind == "real_nemesis_plus_enemy":
        nem_item = S["nem_train"][int(rng.integers(len(S["nem_train"])))]
        nem_path, nem_poly, nem_med = nem_item
        canvas = cv2.imread(str(nem_path))
        H, W = canvas.shape[:2]
        nem_mask = poly_mask((H, W), nem_poly)
        nem_whole = int(nem_mask.sum())
        nx, ny = mask_centroid(nem_mask)
        sources.append(f"base:{Path(nem_path).name}")

        opp_item, opp_src = pick_opponent()
        crop, cmask, opp_med = cut_disk_item(opp_item)
        sources.append(f"opp({opp_src}):{Path(opp_item[0]).name}")

        close = rng.random() < 0.50
        if close:
            reach = size_213524(ny) * rng.uniform(0.55, 1.25)
            ang = rng.uniform(0, 2 * np.pi)
            ex, ey = clamp_point_to_poly(nx + reach * np.cos(ang) * 1.2, ny + reach * np.sin(ang) * 0.8, FLOOR_PASTE_213524)
        else:
            ex, ey = sample_point_in_poly(FLOOR_PASTE_213524, rng)

        scale_jit = rng.uniform(0.88, 1.15) if opp_src == "dec04_200120" else rng.uniform(0.75, 1.32)
        target_sd = size_213524(ey) * scale_jit
        under = close and (rng.random() < 0.45)

        enemy_mask, enemy_whole = paste_cutout(
            canvas, crop, cmask, ex, ey, target_sd, rng,
            src_med=opp_med, dst_med=nem_med if opp_src == "dec04_200120" else None,
            block=nem_mask if under else None,
        )
        nem_vis = nem_mask & (1 - enemy_mask)
        objects = [(NEMESIS, nem_vis, nem_whole), (ROBOT, enemy_mask, enemy_whole)]

    elif kind == "two_on_empty":
        bg_path = S["empty_paths"][int(rng.integers(len(S["empty_paths"])))]
        canvas = cv2.imread(str(bg_path))
        bg_gain = float(rng.uniform(0.85, 1.15))
        canvas = np.clip(canvas.astype(np.float32) * bg_gain, 0, 255).astype(np.uint8)
        dst_med = 76.0 * bg_gain
        sources.append(f"bg:{Path(bg_path).name}")

        nem_item = S["nem_cutouts"][int(rng.integers(len(S["nem_cutouts"])))]
        opp_item, opp_src = pick_opponent()
        sources.append(f"nem:{Path(nem_item[0]).name}")
        sources.append(f"opp({opp_src}):{Path(opp_item[0]).name}")

        nx, ny = sample_point_in_poly(FLOOR_PASTE_213524, rng)
        close = rng.random() < 0.50
        if close:
            reach = size_213524(ny) * rng.uniform(0.60, 1.30)
            ang = rng.uniform(0, 2 * np.pi)
            ex, ey = clamp_point_to_poly(nx + reach * np.cos(ang) * 1.2, ny + reach * np.sin(ang) * 0.8, FLOOR_PASTE_213524)
        else:
            ex, ey = sample_point_in_poly(FLOOR_PASTE_213524, rng)

        nem_sd = size_213524(ny) * rng.uniform(0.92, 1.08)
        opp_sd = size_213524(ey) * (rng.uniform(0.88, 1.15) if opp_src == "dec04_200120" else rng.uniform(0.75, 1.32))

        todo = [
            (NEMESIS, nem_item, nx, ny, nem_sd, True),
            (ROBOT, opp_item, ex, ey, opp_sd, opp_src == "dec04_200120"),
        ]
        if rng.random() < 0.5:
            todo.reverse()

        objects = []
        for cls_id, item, x, y, sd, match_med in todo:
            crop, cmask, smed = cut_disk_item(item)
            m, whole = paste_cutout(
                canvas, crop, cmask, x, y, sd, rng,
                src_med=smed if match_med else None, dst_med=dst_med if match_med else None,
            )
            objects = [(c, om & (1 - m), ow) for c, om, ow in objects]
            objects.append((cls_id, m, whole))

    elif kind == "real_opp_plus_nemesis":
        opp_item = S["opp_train_frames"][int(rng.integers(len(S["opp_train_frames"])))]
        opp_path, opp_poly, opp_med = opp_item
        canvas = cv2.imread(str(opp_path))
        H, W = canvas.shape[:2]
        opp_mask = poly_mask((H, W), opp_poly)
        opp_whole = int(opp_mask.sum())
        ox, oy = mask_centroid(opp_mask)
        sources.append(f"base:{Path(opp_path).name}")

        nem_item = S["nem_cutouts"][int(rng.integers(len(S["nem_cutouts"])))]
        crop, cmask, nem_med = cut_disk_item(nem_item)
        sources.append(f"nem:{Path(nem_item[0]).name}")

        close = rng.random() < 0.60
        if close:
            reach = size_200120(oy) * rng.uniform(0.55, 1.25)
            ang = rng.uniform(0, 2 * np.pi)
            nx, ny = clamp_point_to_poly(ox + reach * np.cos(ang) * 1.2, oy + reach * np.sin(ang) * 0.8, FLOOR_PASTE_200120)
        else:
            nx, ny = sample_point_in_poly(FLOOR_PASTE_200120, rng)

        nem_sd = size_200120(ny) * rng.uniform(0.90, 1.12)
        under = close and (rng.random() < 0.45)

        nem_mask, nem_whole = paste_cutout(
            canvas, crop, cmask, nx, ny, nem_sd, rng,
            src_med=nem_med, dst_med=opp_med,
            block=opp_mask if under else None,
        )
        opp_vis = opp_mask & (1 - nem_mask)
        objects = [(ROBOT, opp_vis, opp_whole), (NEMESIS, nem_mask, nem_whole)]
    else:
        return None

    rows = []
    for cls_id, m, whole in objects:
        p = polygon(m)
        if p is None:
            return None
        vis_frac = float(cv2.contourArea(p)) / max(float(whole), 1.0)
        if vis_frac < 0.45:
            return None
        rows.append((cls_id, p))

    name = f"comp_{kind}_{idx:05d}"
    write_yolo_sample(out_dir, name, canvas, rows)
    return (name, kind, ";".join(sources))


# ---------------------------------------------------------------- visual QA preview grids

def render_preview_grid(items, out_path, cols=4, tile_w=640, pip_size=180):
    """Render a contact sheet of (img_path, lbl_path, tag_str).
    Red (0,0,255) = class 1 nemesis, Green (0,255,0) = class 0 robot.
    Includes a zoomed PiP inset in an empty top corner showing the exact mask silhouette up close!
    """
    tiles = []
    # Determine uniform tile height from aspect ratios (use 16:10 canvas with letterboxing if mixed)
    tile_h = int(round(tile_w * 0.62))
    for img_path, lbl_path, tag in items:
        img = cv2.imread(str(img_path))
        H, W = img.shape[:2]
        vis = img.copy()
        polys = []
        if lbl_path.exists():
            for line in lbl_path.read_text().splitlines():
                v = line.split()
                if len(v) >= 7:
                    cls_id = int(v[0])
                    pts = (np.array(v[1:], np.float32).reshape(-1, 2) * [W, H]).astype(np.int32)
                    polys.append((cls_id, pts))
                    col = (0, 0, 255) if cls_id == NEMESIS else (0, 255, 0)
                    cv2.polylines(vis, [pts], True, col, max(W // 500, 3))

        # Fit full frame into tile_w x tile_h preserving aspect ratio
        scale = min(tile_w / W, tile_h / H)
        nw, nh = int(round(W * scale)), int(round(H * scale))
        tile = np.zeros((tile_h, tile_w, 3), np.uint8)
        ox, oy = (tile_w - nw) // 2, (tile_h - nh) // 2
        tile[oy:oy + nh, ox:ox + nw] = cv2.resize(vis, (nw, nh), interpolation=cv2.INTER_AREA)

        # Add zoomed PiP inset around labeled objects (up to 1 combined tight crop)
        if polys:
            all_pts = np.vstack([pts for _, pts in polys])
            x0, y0 = all_pts.min(0)
            x1, y1 = all_pts.max(0)
            # If two robots are very far apart, zoom onto the first robot (prefer Nemesis if present)
            if max(x1 - x0, y1 - y0) > 700:
                chosen = next((pts for c, pts in polys if c == NEMESIS), polys[0][1])
                x0, y0 = chosen.min(0)
                x1, y1 = chosen.max(0)
            cx, cy = (x0 + x1) / 2.0, (y0 + y1) / 2.0
            half = max(int(max(x1 - x0, y1 - y0) * 0.85), 95)
            rx0, ry0 = max(0, int(cx - half)), max(0, int(cy - half))
            rx1, ry1 = min(W, int(cx + half)), min(H, int(cy + half))
            # Draw thinner crisp line on clean crop for zoomed clarity
            zoom = img[ry0:ry1, rx0:rx1].copy()
            for cls_id, pts in polys:
                col = (0, 0, 255) if cls_id == NEMESIS else (0, 255, 0)
                shifted = pts - np.array([rx0, ry0], np.int32)
                cv2.polylines(zoom, [shifted], True, col, 2)
            pip = cv2.resize(zoom, (pip_size, pip_size), interpolation=cv2.INTER_LINEAR)
            # Place PiP in top-right (or top-left if robot is in top-right)
            px = tile_w - pip_size - 4 if (cx / W) < 0.65 else 4
            py = 4
            tile[py:py + pip_size, px:px + pip_size] = pip
            cv2.rectangle(tile, (px, py), (px + pip_size, py + pip_size), (255, 255, 0), 2)

        n_nem = sum(1 for c, _ in polys if c == NEMESIS)
        n_rob = sum(1 for c, _ in polys if c == ROBOT)
        label_txt = f"{tag} [N:{n_nem} R:{n_rob}]"
        cv2.rectangle(tile, (0, tile_h - 24), (tile_w, tile_h), (0, 0, 0), -1)
        cv2.putText(tile, label_txt[:56], (6, tile_h - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.50, (255, 255, 255), 1, cv2.LINE_AA)
        tiles.append(tile)

    while len(tiles) % cols != 0:
        tiles.append(np.zeros((tile_h, tile_w, 3), np.uint8))
    grid = np.vstack([np.hstack(tiles[i:i + cols]) for i in range(0, len(tiles), cols)])
    cv2.imwrite(str(out_path), grid, [cv2.IMWRITE_JPEG_QUALITY, 92])
    print(f"Saved QA preview: {out_path} ({len(items)} tiles, {grid.shape[1]}x{grid.shape[0]})", flush=True)


# ---------------------------------------------------------------- main

def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, default=OUT_DEFAULT)
    ap.add_argument("--every", type=float, default=0.4, help="seconds between sampled frames (~2.5 Hz)")
    ap.add_argument("--n-nem-plus-enemy", type=int, default=1200)
    ap.add_argument("--n-two-on-empty", type=int, default=400)
    ap.add_argument("--n-opp-plus-nem", type=int, default=150)
    ap.add_argument("--n-empty", type=int, default=80)
    ap.add_argument("--workers", type=int, default=12)
    args = ap.parse_args()

    t_start = time.time()
    out = args.out
    if out.exists():
        shutil.rmtree(out)
    for split in ("train", "valid"):
        for sub in ("images", "labels"):
            (out / split / sub).mkdir(parents=True, exist_ok=True)
    empty_dir = out / "_empty_bg_cache"
    empty_dir.mkdir(parents=True, exist_ok=True)

    fm_213524 = poly_mask((1166, 2448), FLOOR_DETECT_213524)
    fm_200120 = poly_mask((2048, 2448), FLOOR_DETECT_200120)

    print("1/6 Computing pristine empty BattleBox background (202041, 500-3900s) & per-clip 200120 medians...", flush=True)
    bg_empty_202041 = compute_median_bg(EMPTY_VIDEO, [EMPTY_RANGE], n_samples=60)
    cv2.imwrite(str(out / "empty_battlebox_202041.jpg"), bg_empty_202041, [cv2.IMWRITE_JPEG_QUALITY, 95])

    # Session medians for 213524 (train and valid kept strictly separate!) to suppress static right-wall LED delta
    bg_213524_train = compute_median_bg(NEMESIS_TRAIN_SPECS[1][1], NEMESIS_TRAIN_SPECS[1][2], n_samples=45)
    bg_213524_valid = compute_median_bg(NEMESIS_VALID_SPECS[0][1], NEMESIS_VALID_SPECS[0][2], n_samples=35)

    # Extract ~80 verified pristine empty frames from 202041 (500-3900s)
    empty_frames = extract_empty_frames(EMPTY_VIDEO, EMPTY_RANGE, bg_empty_202041, fm_213524, n_target=args.n_empty)
    empty_train_paths = []
    manifest_rows = []
    for i, (fidx, sec, img) in enumerate(empty_frames):
        name = f"empty_202041_f{fidx:06d}"
        p = write_yolo_sample(out / "train", name, img, [])
        empty_train_paths.append(p)
        manifest_rows.append(("train", "empty_battlebox", name, f"{EMPTY_VIDEO.parent.name}/{EMPTY_VIDEO.name}@{sec:.2f}s"))
    print(f"  Saved {len(empty_train_paths)} pristine empty BattleBox hard-negative frames to train.", flush=True)

    # Per-clip medians for 200120 (train clips independently; valid clips using 200808 median which shares identical exposure)
    bg_opp_train = {}
    for clip_tag, video, ranges in OPPONENT_TRAIN_SPECS:
        bg_opp_train[clip_tag] = compute_median_bg(video, ranges, n_samples=35)
    bg_opp_valid_808 = compute_median_bg(OPPONENT_VALID_SPECS[0][1], OPPONENT_VALID_SPECS[0][2], n_samples=35)
    bg_opp_valid = {
        "opp_va_200808": bg_opp_valid_808,
        "opp_va_video": bg_opp_valid_808,  # identical camera & exposure (diff=1.85), avoids ghosting on short 10.7s clip
    }

    print("2/6 Loading baseline YOLO + SAM 2.1 models...", flush=True)
    from ultralytics import SAM, YOLO
    yolo_net = YOLO(str(YOLO_WEIGHTS))
    sam_net = SAM(str(SAM_WEIGHTS))

    all_audit = []

    print("3/6 Extracting & SAM 2.1 auto-labeling SOLO NEMESIS (class 1) train + held-out valid...", flush=True)
    nem_bg_tr = {tag: bg_empty_202041 for tag, _, _ in NEMESIS_TRAIN_SPECS}
    nem_alt_tr = {tag: bg_213524_train for tag, _, _ in NEMESIS_TRAIN_SPECS}
    nem_train_recs, audit1, fit_nem = extract_and_label_group(
        NEMESIS_TRAIN_SPECS, NEMESIS, "train_nemesis", fm_213524, nem_bg_tr, nem_alt_tr,
        yolo_net, sam_net, args.every, size_fit=None,
    )
    all_audit.extend(audit1)

    nem_bg_va = {tag: bg_empty_202041 for tag, _, _ in NEMESIS_VALID_SPECS}
    nem_alt_va = {tag: bg_213524_valid for tag, _, _ in NEMESIS_VALID_SPECS}
    nem_valid_recs, audit2, _ = extract_and_label_group(
        NEMESIS_VALID_SPECS, NEMESIS, "valid_nemesis", fm_213524, nem_bg_va, nem_alt_va,
        yolo_net, sam_net, args.every, size_fit=fit_nem, require_yolo=True,  # reuse train physical scale fit!
    )
    all_audit.extend(audit2)

    print("4/6 Extracting & SAM 2.1 auto-labeling SOLO OPPONENT 200120 (class 0) train + held-out valid...", flush=True)
    opp_train_recs, audit3, fit_opp = extract_and_label_group(
        OPPONENT_TRAIN_SPECS, ROBOT, "train_opponent", fm_200120, bg_opp_train, None,
        yolo_net, sam_net, args.every, size_fit=None,
    )
    all_audit.extend(audit3)

    opp_valid_recs, audit4, _ = extract_and_label_group(
        OPPONENT_VALID_SPECS, ROBOT, "valid_opponent", fm_200120, bg_opp_valid, None,
        yolo_net, sam_net, args.every, size_fit=fit_opp, require_yolo=True,  # reuse train physical scale fit!
    )
    all_audit.extend(audit4)

    # Free GPU models before multiprocessing fork
    del yolo_net, sam_net
    import torch
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    # Write all real train & valid frames to disk
    nem_train_items = []
    nem_train_cutouts = []
    for rec in nem_train_recs:
        p = write_yolo_sample(out / "train", f"real_{rec['stem']}", rec["img"], [(NEMESIS, rec["poly"])])
        manifest_rows.append(("train", "real_nemesis", f"real_{rec['stem']}", f"{Path(rec['video']).parent.name}/{Path(rec['video']).name}@{rec['seconds']:.2f}s"))
        item = (str(p), rec["poly"], rec["floor_med"])
        nem_train_items.append(item)
        x0, y0 = rec["poly"].min(0)
        x1, y1 = rec["poly"].max(0)
        H, W = rec["img"].shape[:2]
        if x0 >= 6 and y0 >= 6 and x1 <= W - 6 and y1 <= H - 6:
            nem_train_cutouts.append(item)
        rec.pop("img", None)
        rec.pop("mask", None)

    opp_train_items = []
    opp_dec04_cutouts = []
    for rec in opp_train_recs:
        p = write_yolo_sample(out / "train", f"real_{rec['stem']}", rec["img"], [(ROBOT, rec["poly"])])
        manifest_rows.append(("train", "real_opponent", f"real_{rec['stem']}", f"{Path(rec['video']).parent.name}/{Path(rec['video']).name}@{rec['seconds']:.2f}s"))
        item = (str(p), rec["poly"], rec["floor_med"])
        opp_train_items.append(item)
        x0, y0 = rec["poly"].min(0)
        x1, y1 = rec["poly"].max(0)
        H, W = rec["img"].shape[:2]
        if x0 >= 6 and y0 >= 6 and x1 <= W - 6 and y1 <= H - 6:
            opp_dec04_cutouts.append(item)
        rec.pop("img", None)
        rec.pop("mask", None)

    for rec in nem_valid_recs:
        write_yolo_sample(out / "valid", f"real_{rec['stem']}", rec["img"], [(NEMESIS, rec["poly"])])
        manifest_rows.append(("valid", "real_nemesis", f"real_{rec['stem']}", f"{Path(rec['video']).parent.name}/{Path(rec['video']).name}@{rec['seconds']:.2f}s"))
        rec.pop("img", None)
        rec.pop("mask", None)

    for rec in opp_valid_recs:
        write_yolo_sample(out / "valid", f"real_{rec['stem']}", rec["img"], [(ROBOT, rec["poly"])])
        manifest_rows.append(("valid", "real_opponent", f"real_{rec['stem']}", f"{Path(rec['video']).parent.name}/{Path(rec['video']).name}@{rec['seconds']:.2f}s"))
        rec.pop("img", None)
        rec.pop("mask", None)

    print("5/6 Generating TRAIN-ONLY 2-robot BattleBox composites...", flush=True)
    # Existing TV/Unity opponent cutouts (strictly train-only via paste_fights/USETHISFORFINETUNE!)
    tv_unity_raw = load_tv_unity_opponents(limit_sim=2000)
    opp_tv_unity = [(str(p), poly, None) for p, poly in tv_unity_raw]
    print(f"  Cutout pools (TRAIN ONLY): {len(nem_train_cutouts)} Nemesis, "
          f"{len(opp_dec04_cutouts)} Dec04-200120 opponents, {len(opp_tv_unity)} TV+Unity opponents", flush=True)

    worker_state = dict(
        out_train=out / "train",
        nem_train=nem_train_items,
        nem_cutouts=nem_train_cutouts,
        opp_train_frames=opp_train_items,
        opp_dec04=opp_dec04_cutouts,
        opp_tv_unity=opp_tv_unity,
        empty_paths=[str(p) for p in empty_train_paths],
        fit_nem=fit_nem,
        fit_opp=fit_opp,
    )

    comp_targets = [
        ("real_nemesis_plus_enemy", args.n_nem_plus_enemy),
        ("two_on_empty", args.n_two_on_empty),
        ("real_opp_plus_nemesis", args.n_opp_plus_nem),
    ]
    comp_counts = Counter()
    seed_base = 10000
    with Pool(args.workers, initializer=init_worker, initargs=(worker_state,)) as pool:
        for kind, target in comp_targets:
            # Generate in rounds until exact target count is reached (handling rare occluded drops)
            produced = 0
            attempt_idx = 0
            while produced < target and attempt_idx < target * 3:
                need = target - produced
                batch_n = int(np.ceil(need * 1.15)) + 8
                jobs = [(attempt_idx + k, kind, seed_base + attempt_idx + k) for k in range(batch_n)]
                attempt_idx += batch_n
                for res in pool.imap_unordered(make_composite, jobs, chunksize=8):
                    if res is None:
                        continue
                    name, k, srcs = res
                    if produced < target:
                        produced += 1
                        comp_counts[k] += 1
                        manifest_rows.append(("train", k, name, srcs))
                    else:
                        # Remove overshoot file so counts match cleanly
                        (out / "train" / "images" / f"{name}.jpg").unlink(missing_ok=True)
                        (out / "train" / "labels" / f"{name}.txt").unlink(missing_ok=True)
            seed_base += 100000
            print(f"  {kind}: {produced} generated (attempts={attempt_idx})", flush=True)

    # Clean up unused empty cache dir
    shutil.rmtree(empty_dir, ignore_errors=True)

    # Write YAML & audit CSVs
    yaml_path = out / "data_dec04_valid.yaml"
    yaml_path.write_text(
        f"# Dec 4, 2026 clean SAM 2.1 BattleBox dataset (100% real held-out valid, zero leak)\n"
        f"path: {out}\n"
        f"train: train/images\n"
        f"val: valid/images\n"
        f"names:\n"
        f"  0: robot\n"
        f"  1: nemesis\n"
    )

    with open(out / "audit_frames.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["group", "clip_tag", "frame_idx", "seconds", "status", "detail"])
        w.writerows(all_audit)

    with open(out / "manifest_sources.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["split", "category", "stem", "source"])
        w.writerows(manifest_rows)

    print("6/6 Rendering 4 Visual QA Preview Contact Sheets...", flush=True)
    rng = random.Random(42)

    def pair_list(split, stems):
        return [(out / split / "images" / f"{s}.jpg", out / split / "labels" / f"{s}.txt", s) for s in stems]

    tr_nem_stems = sorted(r[2] for r in manifest_rows if r[0] == "train" and r[1] == "real_nemesis")
    tr_opp_stems = sorted(r[2] for r in manifest_rows if r[0] == "train" and r[1] == "real_opponent")
    tr_comp_stems = sorted(r[2] for r in manifest_rows if r[0] == "train" and r[1] in ("real_nemesis_plus_enemy", "two_on_empty", "real_opp_plus_nemesis"))
    va_nem_stems = sorted(r[2] for r in manifest_rows if r[0] == "valid" and r[1] == "real_nemesis")
    va_opp_stems = sorted(r[2] for r in manifest_rows if r[0] == "valid" and r[1] == "real_opponent")

    # Stratified sample for composites (12 real_nem+enemy, 6 two_on_empty, 6 real_opp+nem) so ALL composite types are inspected!
    c_ne = [s for s in tr_comp_stems if "real_nemesis_plus_enemy" in s]
    c_te = [s for s in tr_comp_stems if "two_on_empty" in s]
    c_on = [s for s in tr_comp_stems if "real_opp_plus_nemesis" in s]
    comp_pick = (
        rng.sample(c_ne, min(12, len(c_ne)))
        + rng.sample(c_te, min(6, len(c_te)))
        + rng.sample(c_on, min(6, len(c_on)))
    )
    rng.shuffle(comp_pick)

    # Stratified sample for opponent train across all 3 clips (8 per clip!)
    opp_pick = []
    for tag in ("opp_tr_200455", "opp_tr_200513", "opp_tr_200629"):
        sub = [s for s in tr_opp_stems if tag in s]
        opp_pick.extend(rng.sample(sub, min(8, len(sub))))
    if len(opp_pick) < 24:
        rem = [s for s in tr_opp_stems if s not in opp_pick]
        opp_pick.extend(rng.sample(rem, min(24 - len(opp_pick), len(rem))))

    # Valid preview: 12 Nemesis + 12 Opponent (split across 200808 & video)
    va_pick = rng.sample(va_nem_stems, min(12, len(va_nem_stems))) + rng.sample(va_opp_stems, min(12, len(va_opp_stems)))

    render_preview_grid(pair_list("train", rng.sample(tr_nem_stems, min(24, len(tr_nem_stems)))), out / "preview_train_nemesis.jpg")
    render_preview_grid(pair_list("train", opp_pick[:24]), out / "preview_train_opponent.jpg")
    render_preview_grid(pair_list("train", comp_pick[:24]), out / "preview_train_composites.jpg")
    render_preview_grid(pair_list("valid", va_pick[:24]), out / "preview_valid.jpg")

    # Summary counts
    cat_counts = Counter((r[0], r[1]) for r in manifest_rows)
    print("\n=== DATASET BUILD SUMMARY ===", flush=True)
    for (sp, cat), n in sorted(cat_counts.items()):
        print(f"  {sp:6s} | {cat:26s}: {n:5d}", flush=True)
    tr_tot = sum(n for (sp, _), n in cat_counts.items() if sp == "train")
    va_tot = sum(n for (sp, _), n in cat_counts.items() if sp == "valid")
    print(f"  TOTAL train: {tr_tot}, valid: {va_tot}  (elapsed {time.time() - t_start:.1f}s)", flush=True)


if __name__ == "__main__":
    main()
