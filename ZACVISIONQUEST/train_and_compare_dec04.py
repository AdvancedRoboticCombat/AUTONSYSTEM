#!/usr/bin/env python3
"""Train, select, and compare Dec 4 BattleBox vision models against baseline and old finetune.

Approaches:
  1. Approach A (`finetune_dec04`):
     Fine-tune from `all_fixes_1280_baseline.pt` on 2,570 Dec 4 images + 4,000 zero-leak
     replay images sampled (seed=0) from `dataset/{train,sim,paste}/images`.
  2. Approach B (`expanded_dec04`):
     Train fresh from `yolo26m-seg.pt` on ALL clean base images
     (`train + sim + paste`, zero Witch Doctor background leak) + `dec04_clean/train`.

Validation & Model Selection:
  - Uses ONLY `own_camera_valid.txt` (Witch Doctor VALID half) + `dec04_clean/valid` (237 real frames).
  - NEVER touches `own_camera_test.txt` during training or epoch selection.

Final Head-to-Head Evaluation:
  - Evaluates all 4 models (`baseline`, `old_1816_ft`, `finetune_dec04`, `expanded_dec04`)
    ONCE on held-out `own_camera_test.txt`, plus `own_camera_valid.txt` and `dec04_clean/valid`.
"""

from __future__ import annotations

import argparse
import csv
import gc
import json
import os
import random
import sys
import time
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np
import torch


REPO_ROOT = Path(__file__).resolve().parents[1]
ZVQ = REPO_ROOT / "ZACVISIONQUEST"
DATA = ZVQ / "dataset"
DEC04 = DATA / "dec04_clean"
WEIGHTS_DIR = ZVQ / "weights"
RUNS_DIR = ZVQ / "runs"
FINETUNE_RUN_DIR = RUNS_DIR / "finetune" / "finetune_dec04"
EXPANDED_RUN_DIR = RUNS_DIR / "sweep" / "expanded_dec04"
ARCHIVE_DIR = REPO_ROOT / "nemesis_dashboard" / "YOLO_models" / "archive"

BASELINE_PT = ARCHIVE_DIR / "all_fixes_1280_baseline.pt"
OLD_1816_FT_PT = ARCHIVE_DIR / "all_fixes_1280_dec04_1816_old_finetune.pt"
PRETRAINED_BASE_PT = WEIGHTS_DIR / "yolo26m-seg.pt"

DATA_OWN_CAMERA_YAML = DATA / "data_own_camera.yaml"
DATA_DEC04_VALID_YAML = DEC04 / "data_dec04_valid.yaml"
DATA_FINETUNE_YAML = DEC04 / "data_finetune.yaml"
DATA_EXPANDED_YAML = DEC04 / "data_expanded.yaml"
REPLAY_LIST_TXT = DEC04 / "replay_4000.txt"

REPORT_MD = RUNS_DIR / "dec04_comparison_report.md"
REPORT_JSON = RUNS_DIR / "dec04_comparison_report.json"

ROBOT, NEMESIS = 0, 1
CONF = 0.25
FOUND_IOU = 0.5
IMGSZ = 1280


# ---------------------------------------------------------------------------
# Dataset preparation (strict zero-leak verification)
# ---------------------------------------------------------------------------

def prepare_datasets(replay_count: int = 4000, seed: int = 0) -> Dict[str, Any]:
    """Generate replay_4000.txt, data_finetune.yaml, and data_expanded.yaml with zero-leak checks."""
    own_val = {Path(l).name for l in (DATA / "own_camera_valid.txt").read_text().split() if l.strip()}
    own_tst = {Path(l).name for l in (DATA / "own_camera_test.txt").read_text().split() if l.strip()}
    d4_val = {p.name for p in (DEC04 / "valid" / "images").iterdir() if p.is_file()}
    all_val = {p.name for p in (DATA / "valid" / "images").iterdir() if p.is_file()}
    forbidden = own_val | own_tst | d4_val | all_val

    base_dirs = [DATA / "train" / "images", DATA / "sim" / "images", DATA / "paste" / "images"]
    base_pool: List[Path] = []
    counts: Dict[str, int] = {}
    for d in base_dirs:
        imgs = sorted(p for p in d.iterdir() if p.is_file() and p.suffix.lower() in {".jpg", ".jpeg", ".png"})
        leaks = [p.name for p in imgs if p.name in forbidden]
        if leaks:
            raise RuntimeError(f"LEAK DETECTED in {d}: {leaks[:5]}")
        counts[d.parent.name] = len(imgs)
        base_pool.extend(imgs)

    dec04_train_imgs = sorted(
        p for p in (DEC04 / "train" / "images").iterdir()
        if p.is_file() and p.suffix.lower() in {".jpg", ".jpeg", ".png"}
    )
    leaks_d4 = [p.name for p in dec04_train_imgs if p.name in forbidden]
    if leaks_d4:
        raise RuntimeError(f"LEAK DETECTED in dec04_clean/train: {leaks_d4[:5]}")
    counts["dec04_train"] = len(dec04_train_imgs)
    counts["dec04_valid"] = len(d4_val)

    rng = random.Random(seed)
    replay_imgs = sorted(rng.sample(base_pool, replay_count))
    REPLAY_LIST_TXT.write_text("\n".join(str(p) for p in replay_imgs) + "\n", encoding="utf-8")

    # Verify per-source breakdown of replay sample
    replay_breakdown = Counter(p.parent.parent.name for p in replay_imgs)

    DATA_FINETUNE_YAML.write_text(
        "# Approach A: Dec 4 clean train (2,570) + 4,000 zero-leak replay (seed=0 from train+sim+paste)\n"
        f"path: {DEC04}\n"
        "train:\n"
        "  - train/images\n"
        f"  - {REPLAY_LIST_TXT}\n"
        "val: valid/images\n"
        "names:\n"
        "  0: robot\n"
        "  1: nemesis\n",
        encoding="utf-8",
    )

    DATA_EXPANDED_YAML.write_text(
        "# Approach B: Full clean base (train + sim + paste, zero WD background leak) + Dec 4 clean train\n"
        f"path: {DATA}\n"
        "train:\n"
        "  - train/images\n"
        "  - sim/images\n"
        "  - paste/images\n"
        "  - dec04_clean/train/images\n"
        "val: valid/images\n"
        "test: test/images\n"
        "names:\n"
        "  0: robot\n"
        "  1: nemesis\n",
        encoding="utf-8",
    )

    summary = {
        "counts": counts,
        "base_total": len(base_pool),
        "finetune_total": len(dec04_train_imgs) + len(replay_imgs),
        "expanded_total": len(base_pool) + len(dec04_train_imgs),
        "replay_breakdown": dict(replay_breakdown),
        "data_finetune_yaml": str(DATA_FINETUNE_YAML),
        "data_expanded_yaml": str(DATA_EXPANDED_YAML),
        "zero_leak_verified": True,
    }
    print("[prepare_datasets] Verified zero-leak datasets:", json.dumps(summary, indent=2), flush=True)
    return summary


# ---------------------------------------------------------------------------
# Scoring helpers (matching sweep.py exact semantics + Dec 4 solo metrics)
# ---------------------------------------------------------------------------

def polygons(label_file: Path) -> List[Tuple[int, np.ndarray]]:
    """[(class, normalised polygon), ...] of a YOLO segmentation label file."""
    out: List[Tuple[int, np.ndarray]] = []
    if not label_file.is_file():
        return out
    for line in label_file.read_text().splitlines():
        vals = line.split()
        if len(vals) >= 7:
            out.append((int(vals[0]), np.array(vals[1:], np.float32).reshape(-1, 2)))
    return out


def raster(poly: np.ndarray, shape: Tuple[int, int] = (720, 960)) -> np.ndarray:
    return cv2.fillPoly(np.zeros(shape, np.uint8), [(poly * [shape[1], shape[0]]).astype(np.int32)], 1)


def centre(mask: np.ndarray) -> np.ndarray:
    m = cv2.moments(mask, binaryImage=True)
    return np.array([m["m10"], m["m01"]]) / max(m["m00"], 1.0)


def _predict_files(net: Any, files: List[Path], imgsz: int, conf: float, is_engine: bool, batch_size: int = 4) -> List[Any]:
    """Run prediction on a list of image paths, handling both .pt (batched FP16) and .engine (batch=1)."""
    results: List[Any] = []
    if is_engine:
        for f in files:
            r = net.predict(str(f), imgsz=imgsz, conf=conf, verbose=False)[0]
            results.append(r)
    else:
        for i in range(0, len(files), batch_size):
            batch = files[i:i + batch_size]
            preds = net.predict([str(b) for b in batch], imgsz=imgsz, conf=conf, half=True, batch=len(batch), verbose=False)
            results.extend(preds)
    return results


def score_fight(
    weights: Path,
    imgsz: int = IMGSZ,
    split: str = "valid",
    conf: float = CONF,
    net: Any = None,
) -> Dict[str, Any]:
    """Exact sweep.fight() scoring on own_camera_{split}.txt, supporting .pt and .engine."""
    from ultralytics import YOLO

    is_engine = str(weights).endswith(".engine")
    if net is None:
        net = YOLO(str(weights), task="segment") if is_engine else YOLO(str(weights))

    files = [DATA / line[2:] for line in (DATA / f"own_camera_{split}.txt").read_text().split() if line.strip()]
    one_class = len(net.names) == 1
    preds = _predict_files(net, files, imgsz=imgsz, conf=conf, is_engine=is_engine)

    tally: Counter = Counter()
    off: List[float] = []
    for f, r in zip(files, preds):
        truth = {cls: raster(p) for cls, p in polygons(f.parent.parent / "labels" / f"{f.stem}.txt")}
        dets: List[Tuple[float, int, np.ndarray]] = []
        if r.masks is not None and r.boxes is not None:
            for poly, cls, c in zip(r.masks.xyn, r.boxes.cls.tolist(), r.boxes.conf.tolist()):
                if len(poly) >= 3:
                    dets.append((float(c), int(cls), raster(np.asarray(poly, np.float32))))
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
        right = {k: k in match and (one_class or match[k][0] == k) for k in (NEMESIS, ROBOT)}
        mixed = any(k in match and not right[k] for k in (NEMESIS, ROBOT))
        tally["frames"] += 1
        tally["nemesis"] += int(right[NEMESIS])
        tally["opponent"] += int(right[ROBOT])
        tally["seen_both"] += int(len(match) == 2)
        tally["mixed_up"] += int(mixed)
        tally["extra"] += extra
        tally["fight"] += int(right[NEMESIS] and right[ROBOT] and extra == 0)
        off += [float(np.linalg.norm(centre(match[k][1]) - centre(truth[k]))) * 2 for k in match]

    n = tally["frames"]
    return {
        "frames": n,
        "fight": round(tally["fight"] / n, 4),
        "nemesis": round(tally["nemesis"] / n, 4),
        "opponent": round(tally["opponent"] / n, 4),
        "seen_both": round(tally["seen_both"] / n, 4),
        "mixed_up": round(tally["mixed_up"] / n, 4),
        "extra_dets": round(tally["extra"] / n, 4),
        "off_px": round(float(np.median(off)) if off else float("nan"), 1),
    }


def score_dec04_valid(
    weights: Path,
    imgsz: int = IMGSZ,
    conf: float = CONF,
    net: Any = None,
) -> Dict[str, Any]:
    """Score held-out Dec 4 real driving footage (`dec04_clean/valid`: 162 solo Nemesis + 75 solo Opponent)."""
    from ultralytics import YOLO

    is_engine = str(weights).endswith(".engine")
    if net is None:
        net = YOLO(str(weights), task="segment") if is_engine else YOLO(str(weights))

    img_dir = DEC04 / "valid" / "images"
    lbl_dir = DEC04 / "valid" / "labels"
    files = sorted(p for p in img_dir.iterdir() if p.is_file() and p.suffix.lower() in {".jpg", ".jpeg", ".png"})
    preds = _predict_files(net, files, imgsz=imgsz, conf=conf, is_engine=is_engine)

    tally: Counter = Counter()
    for f, r in zip(files, preds):
        polys = polygons(lbl_dir / f"{f.stem}.txt")
        if len(polys) != 1:
            raise RuntimeError(f"Expected 1 GT polygon in dec04_clean/valid/{f.name}, got {len(polys)}")
        gt_cls, gt_poly = polys[0]
        gt_mask = raster(gt_poly)

        dets: List[Tuple[float, int, np.ndarray]] = []
        if r.masks is not None and r.boxes is not None:
            for poly, cls, c in zip(r.masks.xyn, r.boxes.cls.tolist(), r.boxes.conf.tolist()):
                if len(poly) >= 3:
                    dets.append((float(c), int(cls), raster(np.asarray(poly, np.float32))))

        matched_cls: Optional[int] = None
        extra = 0
        for c, cls, mask in sorted(dets, key=lambda d: -d[0]):
            if matched_cls is None and (mask & gt_mask).sum() >= FOUND_IOU * (mask | gt_mask).sum() and gt_mask.any():
                matched_cls = cls
            else:
                extra += 1

        is_clean = (matched_cls == gt_cls) and (extra == 0)
        has_cls0 = any(cls == ROBOT for _, cls, _ in dets)
        has_cls1 = any(cls == NEMESIS for _, cls, _ in dets)

        tally["frames"] += 1
        tally["clean"] += int(is_clean)
        tally["extra"] += extra

        if gt_cls == NEMESIS:
            tally["nem_frames"] += 1
            tally["nem_clean"] += int(is_clean)
            tally["nem_found_right"] += int(matched_cls == NEMESIS)
            tally["nem_dup_enemy"] += int(has_cls0)
            tally["nem_missed"] += int(matched_cls is None)
        elif gt_cls == ROBOT:
            tally["opp_frames"] += 1
            tally["opp_clean"] += int(is_clean)
            tally["opp_found_right"] += int(matched_cls == ROBOT)
            tally["opp_as_nem"] += int(has_cls1)
            tally["opp_missed"] += int(matched_cls is None)

    n = tally["frames"]
    n_nem = max(1, tally["nem_frames"])
    n_opp = max(1, tally["opp_frames"])
    return {
        "frames": n,
        "nem_frames": tally["nem_frames"],
        "opp_frames": tally["opp_frames"],
        "dec04_clean": round(tally["clean"] / n, 4),
        "nem_clean": round(tally["nem_clean"] / n_nem, 4),
        "nem_dup_enemy": round(tally["nem_dup_enemy"] / n_nem, 4),
        "nem_found_right": round(tally["nem_found_right"] / n_nem, 4),
        "nem_missed": round(tally["nem_missed"] / n_nem, 4),
        "opp_clean": round(tally["opp_clean"] / n_opp, 4),
        "opp_as_nem": round(tally["opp_as_nem"] / n_opp, 4),
        "opp_found_right": round(tally["opp_found_right"] / n_opp, 4),
        "opp_missed": round(tally["opp_missed"] / n_opp, 4),
        "extra_dets": round(tally["extra"] / n, 4),
    }


def _class_ap(metrics: Any, cls: int) -> float:
    idx = list(metrics.seg.ap_class_index)
    return float(metrics.seg.class_result(idx.index(cls))[3]) if cls in idx else float("nan")


def val_map(weights: Path, data_yaml: Path, split: str = "val", imgsz: int = IMGSZ, net: Any = None) -> Dict[str, float]:
    from ultralytics import YOLO

    if net is None:
        net = YOLO(str(weights))
    m = net.val(
        data=str(data_yaml),
        split=split,
        imgsz=imgsz,
        batch=4,
        half=True,
        plots=False,
        verbose=False,
        workers=4,
        project=str(RUNS_DIR / "_val_dec04"),
        name=f"{data_yaml.stem}_{split}",
        exist_ok=True,
    )
    return {
        "map50_95": round(float(m.seg.map), 4),
        "map50": round(float(m.seg.map50), 4),
        "nemesis_ap": round(_class_ap(m, NEMESIS), 4),
        "robot_ap": round(_class_ap(m, ROBOT), 4),
    }


def _cleanup_cuda() -> None:
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


# ---------------------------------------------------------------------------
# Training & Epoch Selection (STRICTLY validation-only: own_camera_valid + dec04_clean/valid)
# ---------------------------------------------------------------------------

def _train_with_oom_fallback(weights: Path, train_kwargs: Dict[str, Any]) -> float:
    from ultralytics import YOLO

    batch = int(train_kwargs["batch"])
    t0 = time.perf_counter()
    while True:
        try:
            kwargs = {**train_kwargs, "batch": batch}
            print(f"[train] Starting {kwargs['name']} (weights={weights.name}, epochs={kwargs['epochs']}, batch={batch})", flush=True)
            YOLO(str(weights)).train(**kwargs)
            break
        except torch.OutOfMemoryError:
            _cleanup_cuda()
            batch //= 2
            print(f"[train] OOM! Retrying {train_kwargs['name']} with batch={batch}", flush=True)
            if batch < 2:
                raise
    return (time.perf_counter() - t0) / 60.0


def _collect_checkpoints(run_dir: Path, min_epoch_1based: int = 1, include_best_last: bool = True) -> List[Tuple[str, int, Path]]:
    """Return list of (label, epoch_num_or_0, path) for epoch scoring."""
    wdir = run_dir / "weights"
    items: List[Tuple[str, int, Path]] = []
    epoch_ckpts = sorted(wdir.glob("epoch*.pt"), key=lambda p: int(p.stem[5:]))
    seen_epochs = set()
    for p in epoch_ckpts:
        ep1 = int(p.stem[5:]) + 1
        if ep1 >= min_epoch_1based:
            items.append((f"epoch_{ep1}", ep1, p))
            seen_epochs.add(ep1)
    if include_best_last:
        for special in ("best.pt", "last.pt"):
            sp = wdir / special
            if sp.is_file():
                items.append((special.replace(".pt", ""), 0, sp))
    return items


def select_best_epoch(
    run_dir: Path,
    min_epoch_1based: int = 1,
    include_best_last: bool = True,
) -> Dict[str, Any]:
    """Score saved checkpoints on own_camera_valid + dec04_clean/valid, save chosen.pt, delete epoch*.pt."""
    from ultralytics import YOLO
    from ultralytics.utils.torch_utils import strip_optimizer

    ckpts = _collect_checkpoints(run_dir, min_epoch_1based=min_epoch_1based, include_best_last=include_best_last)
    if not ckpts:
        raise RuntimeError(f"No checkpoints found in {run_dir / 'weights'}")

    print(f"\n[select_best_epoch] Scoring {len(ckpts)} checkpoints in {run_dir.name} (VALID ONLY — zero test leakage):", flush=True)
    rows: List[Dict[str, Any]] = []
    for label, ep1, ck_path in ckpts:
        net = YOLO(str(ck_path))
        wd = score_fight(ck_path, imgsz=IMGSZ, split="valid", net=net)
        d4 = score_dec04_valid(ck_path, imgsz=IMGSZ, net=net)
        combined = round(0.5 * wd["fight"] + 0.5 * d4["dec04_clean"], 4)
        row = {
            "label": label,
            "epoch": ep1,
            "combined": combined,
            "wd_valid_fight": wd["fight"],
            "wd_valid_nem": wd["nemesis"],
            "wd_valid_opp": wd["opponent"],
            "wd_valid_extra": wd["extra_dets"],
            "wd_valid_mixed": wd["mixed_up"],
            "dec04_clean": d4["dec04_clean"],
            "nem_clean": d4["nem_clean"],
            "nem_dup_enemy": d4["nem_dup_enemy"],
            "opp_clean": d4["opp_clean"],
            "opp_as_nem": d4["opp_as_nem"],
            "file": str(ck_path),
        }
        rows.append(row)
        print(
            f"  {label:10s} | comb={combined:.4f} | WD_val: fight={wd['fight']:.4f} nem={wd['nemesis']:.4f} "
            f"opp={wd['opponent']:.4f} ext={wd['extra_dets']:.3f} mix={wd['mixed_up']:.4f} | "
            f"Dec4_val: clean={d4['dec04_clean']:.4f} nem={d4['nem_clean']:.4f}(dup={d4['nem_dup_enemy']:.4f}) "
            f"opp={d4['opp_clean']:.4f}(as_nem={d4['opp_as_nem']:.4f})",
            flush=True,
        )
        del net
        _cleanup_cuda()

    def _rank_key(r: Dict[str, Any]) -> Tuple[float, float, float, float, float]:
        # Primary: combined = 0.5 * wd_valid_fight + 0.5 * dec04_clean
        # Tie-breakers: fewer WD mixed_up, higher WD fight, higher dec04_clean, fewer WD extra_dets
        return (
            r["combined"],
            -r["wd_valid_mixed"],
            r["wd_valid_fight"],
            r["dec04_clean"],
            -r["wd_valid_extra"],
        )

    best = max(rows, key=_rank_key)
    chosen_pt = run_dir / "weights" / "chosen.pt"
    strip_optimizer(best["file"], str(chosen_pt))
    print(
        f"[select_best_epoch] CHOSEN {run_dir.name}: {best['label']} "
        f"(combined={best['combined']:.4f}, wd_valid_fight={best['wd_valid_fight']:.4f}, "
        f"dec04_clean={best['dec04_clean']:.4f}) -> {chosen_pt}",
        flush=True,
    )

    # Save epoch selection table
    csv_path = run_dir / "epochs_dec04_selection.csv"
    fieldnames = [k for k in rows[0].keys() if k != "file"]
    with csv_path.open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=fieldnames, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)

    # Delete all intermediate epoch*.pt files to reclaim disk space
    deleted = 0
    for ep_file in (run_dir / "weights").glob("epoch*.pt"):
        ep_file.unlink()
        deleted += 1
    print(f"[select_best_epoch] Cleaned up {deleted} intermediate epoch*.pt files in {run_dir / 'weights'}", flush=True)

    return {
        "chosen_label": best["label"],
        "chosen_epoch": best["epoch"],
        "chosen_pt": str(chosen_pt),
        "best_row": {k: v for k, v in best.items() if k != "file"},
        "all_rows": [{k: v for k, v in r.items() if k != "file"} for r in rows],
    }


def run_approach_a_finetune(epochs: int = 10, batch: int = 4, workers: int = 4) -> Dict[str, Any]:
    """Experiment 1 — Approach A: Fine-tune from baseline on Dec 4 + 4,000 zero-leak replay."""
    if not DATA_FINETUNE_YAML.is_file():
        prepare_datasets()

    chosen_pt = FINETUNE_RUN_DIR / "weights" / "chosen.pt"
    if chosen_pt.is_file() and (FINETUNE_RUN_DIR / "epochs_dec04_selection.csv").is_file():
        print(f"[Approach A] Already completed: {chosen_pt}", flush=True)
        return {"chosen_pt": str(chosen_pt), "skipped": True}

    train_kwargs = dict(
        data=str(DATA_FINETUNE_YAML),
        imgsz=IMGSZ,
        epochs=epochs,
        batch=batch,
        nbs=64,
        cache=False,
        optimizer="MuSGD",
        lr0=0.002,
        lrf=0.01,
        momentum=0.9,
        warmup_epochs=1,
        warmup_bias_lr=0.0,
        close_mosaic=3,
        patience=0,
        save_period=1,
        seed=0,
        workers=workers,
        amp=True,
        plots=False,
        hsv_h=0.015,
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
        name="finetune_dec04",
        exist_ok=True,
        verbose=False,
    )
    train_min = _train_with_oom_fallback(BASELINE_PT, train_kwargs)
    _cleanup_cuda()
    sel = select_best_epoch(FINETUNE_RUN_DIR, min_epoch_1based=1, include_best_last=True)
    sel["train_min"] = round(train_min, 2)
    (FINETUNE_RUN_DIR / "selection_summary.json").write_text(json.dumps(sel, indent=2) + "\n", encoding="utf-8")
    return sel


def run_approach_b_expanded(epochs: int = 15) -> Dict[str, Any]:
    """Experiment 2 — Approach B: Train fresh from yolo26m-seg.pt on full clean dataset + Dec 4."""
    if not DATA_EXPANDED_YAML.is_file():
        prepare_datasets()

    chosen_pt = EXPANDED_RUN_DIR / "weights" / "chosen.pt"
    if chosen_pt.is_file() and (EXPANDED_RUN_DIR / "epochs_dec04_selection.csv").is_file():
        print(f"[Approach B] Already completed: {chosen_pt}", flush=True)
        return {"chosen_pt": str(chosen_pt), "skipped": True}

    train_kwargs = dict(
        data=str(DATA_EXPANDED_YAML),
        imgsz=IMGSZ,
        epochs=epochs,
        batch=8,
        optimizer="MuSGD",
        lr0=0.002,
        lrf=0.01,
        momentum=0.9,
        warmup_epochs=3,
        warmup_bias_lr=0.0,
        close_mosaic=4,
        patience=0,
        save_period=1,
        seed=0,
        workers=12,
        amp=True,
        plots=False,
        hsv_h=0.015,
        hsv_s=0.7,
        hsv_v=0.6,
        degrees=10.0,
        translate=0.1,
        scale=0.5,
        perspective=0.0003,
        flipud=0.5,
        fliplr=0.5,
        mosaic=1.0,
        erasing=0.4,
        project=str(RUNS_DIR / "sweep"),
        name="expanded_dec04",
        exist_ok=True,
        verbose=False,
    )
    train_min = _train_with_oom_fallback(PRETRAINED_BASE_PT, train_kwargs)
    _cleanup_cuda()
    sel = select_best_epoch(EXPANDED_RUN_DIR, min_epoch_1based=8, include_best_last=True)
    sel["train_min"] = round(train_min, 2)
    (EXPANDED_RUN_DIR / "selection_summary.json").write_text(json.dumps(sel, indent=2) + "\n", encoding="utf-8")
    return sel


# ---------------------------------------------------------------------------
# Final 4-Model Head-to-Head Evaluation (touching own_camera_test.txt ONCE!)
# ---------------------------------------------------------------------------

def evaluate_one_model(name: str, weights: Path) -> Dict[str, Any]:
    from ultralytics import YOLO

    if not weights.is_file():
        raise FileNotFoundError(f"Missing weights for {name}: {weights}")

    print(f"\n[eval] Evaluating {name}: {weights}", flush=True)
    net = YOLO(str(weights))

    wd_test = score_fight(weights, imgsz=IMGSZ, split="test", net=net)
    wd_test_map = val_map(weights, DATA_OWN_CAMERA_YAML, split="test", imgsz=IMGSZ, net=net)

    wd_valid = score_fight(weights, imgsz=IMGSZ, split="valid", net=net)
    wd_valid_map = val_map(weights, DATA_OWN_CAMERA_YAML, split="val", imgsz=IMGSZ, net=net)

    d4_valid = score_dec04_valid(weights, imgsz=IMGSZ, net=net)
    d4_map = val_map(weights, DATA_DEC04_VALID_YAML, split="val", imgsz=IMGSZ, net=net)

    combined_test_d4 = round(0.5 * wd_test["fight"] + 0.5 * d4_valid["dec04_clean"], 4)
    combined_val_d4 = round(0.5 * wd_valid["fight"] + 0.5 * d4_valid["dec04_clean"], 4)

    res = {
        "name": name,
        "weights": str(weights),
        "wd_test": {**wd_test, "map50_95": wd_test_map["map50_95"], "map50": wd_test_map["map50"]},
        "wd_valid": {**wd_valid, "map50_95": wd_valid_map["map50_95"], "map50": wd_valid_map["map50"]},
        "dec04_valid": {
            **d4_valid,
            "map50_95": d4_map["map50_95"],
            "map50": d4_map["map50"],
            "nemesis_ap": d4_map["nemesis_ap"],
            "robot_ap": d4_map["robot_ap"],
        },
        "combined_test_d4": combined_test_d4,
        "combined_val_d4": combined_val_d4,
    }
    print(
        f"  WD_TEST : fight={wd_test['fight']:.4f} nem={wd_test['nemesis']:.4f} opp={wd_test['opponent']:.4f} "
        f"ext={wd_test['extra_dets']:.4f} mix={wd_test['mixed_up']:.4f} seen={wd_test['seen_both']:.4f} "
        f"off={wd_test['off_px']:.1f}px mAP50-95={wd_test_map['map50_95']:.4f} mAP50={wd_test_map['map50']:.4f}\n"
        f"  WD_VAL  : fight={wd_valid['fight']:.4f} nem={wd_valid['nemesis']:.4f} opp={wd_valid['opponent']:.4f} "
        f"ext={wd_valid['extra_dets']:.4f} mix={wd_valid['mixed_up']:.4f} mAP50-95={wd_valid_map['map50_95']:.4f}\n"
        f"  DEC4_VAL: clean={d4_valid['dec04_clean']:.4f} nem_clean={d4_valid['nem_clean']:.4f} "
        f"nem_dup_enemy={d4_valid['nem_dup_enemy']:.4f} opp_clean={d4_valid['opp_clean']:.4f} "
        f"opp_as_nem={d4_valid['opp_as_nem']:.4f} mAP50-95={d4_map['map50_95']:.4f} "
        f"(nem={d4_map['nemesis_ap']:.4f}, rob={d4_map['robot_ap']:.4f})",
        flush=True,
    )
    del net
    _cleanup_cuda()
    return res


def render_markdown_report(results: List[Dict[str, Any]]) -> str:
    lines: List[str] = []
    lines.append("# Dec 4 Vision Model Head-to-Head Comparison Report")
    lines.append(f"\nGenerated: `{datetime.now(timezone.utc).isoformat()}`  ")
    lines.append(f"Inference config: `imgsz={IMGSZ}`, `conf={CONF}`, `IoU={FOUND_IOU}` (exact `sweep.py` semantics)\n")

    lines.append("## 1. Held-Out Witch Doctor Fight — TEST SET (`own_camera_test.txt`, 163 frames)")
    lines.append("| Model | fight | nemesis | opponent | extra_dets | mixed_up | seen_both | off_px | mAP50-95 | mAP50 |")
    lines.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    for r in results:
        t = r["wd_test"]
        lines.append(
            f"| `{r['name']}` | **{t['fight']:.4f}** | {t['nemesis']:.4f} | {t['opponent']:.4f} | "
            f"{t['extra_dets']:.4f} | {t['mixed_up']:.4f} | {t['seen_both']:.4f} | {t['off_px']:.1f} | "
            f"{t['map50_95']:.4f} | {t['map50']:.4f} |"
        )

    lines.append("\n## 2. Held-Out Witch Doctor Fight — VALID SET (`own_camera_valid.txt`, 164 frames)")
    lines.append("| Model | fight | nemesis | opponent | extra_dets | mixed_up | mAP50-95 |")
    lines.append("|---|---:|---:|---:|---:|---:|---:|")
    for r in results:
        v = r["wd_valid"]
        lines.append(
            f"| `{r['name']}` | **{v['fight']:.4f}** | {v['nemesis']:.4f} | {v['opponent']:.4f} | "
            f"{v['extra_dets']:.4f} | {v['mixed_up']:.4f} | {v['map50_95']:.4f} |"
        )

    lines.append("\n## 3. Dec 4 Held-Out Real Driving (`dec04_clean/valid`: 162 solo Nemesis + 75 solo Opponent)")
    lines.append("| Model | dec04_clean | nem_clean | nem_dup_enemy | opp_clean | opp_as_nem | mAP50-95 | nemesis AP | robot AP |")
    lines.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|")
    for r in results:
        d = r["dec04_valid"]
        lines.append(
            f"| `{r['name']}` | **{d['dec04_clean']:.4f}** | {d['nem_clean']:.4f} | {d['nem_dup_enemy']:.4f} | "
            f"{d['opp_clean']:.4f} | {d['opp_as_nem']:.4f} | {d['map50_95']:.4f} | "
            f"{d['nemesis_ap']:.4f} | {d['robot_ap']:.4f} |"
        )

    lines.append("\n## 4. Combined Summary (50% WD Test Fight + 50% Dec 4 Valid Clean)")
    lines.append("| Model | WD Test `fight` | WD Test `mixed_up` | Dec 4 `clean` | Combined (Test+Dec4) | Weights |")
    lines.append("|---|---:|---:|---:|---:|---|")
    for r in results:
        lines.append(
            f"| `{r['name']}` | {r['wd_test']['fight']:.4f} | {r['wd_test']['mixed_up']:.4f} | "
            f"{r['dec04_valid']['dec04_clean']:.4f} | **{r['combined_test_d4']:.4f}** | `{r['weights']}` |"
        )

    return "\n".join(lines) + "\n"


def run_eval_all() -> List[Dict[str, Any]]:
    candidates = [
        ("baseline", BASELINE_PT),
        ("old_1816_ft", OLD_1816_FT_PT),
        ("finetune_dec04", FINETUNE_RUN_DIR / "weights" / "chosen.pt"),
        ("expanded_dec04", EXPANDED_RUN_DIR / "weights" / "chosen.pt"),
    ]
    models = [(name, path) for name, path in candidates if path.is_file()]
    results = [evaluate_one_model(name, path) for name, path in models]
    payload = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "imgsz": IMGSZ,
        "conf": CONF,
        "found_iou": FOUND_IOU,
        "models": results,
    }
    REPORT_JSON.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    md = render_markdown_report(results)
    REPORT_MD.write_text(md, encoding="utf-8")
    print(f"\n[eval_all] Saved reports to:\n  {REPORT_MD}\n  {REPORT_JSON}\n", flush=True)
    print(md, flush=True)
    return results


def run_score_engine(engine_path: Path) -> Dict[str, Any]:
    """Score a static batch=1 TensorRT .engine on own_camera_test, own_camera_valid, and dec04_clean/valid."""
    from ultralytics import YOLO

    print(f"\n[score_engine] Scoring TensorRT engine (batch=1): {engine_path}", flush=True)
    net = YOLO(str(engine_path), task="segment")
    t0 = time.perf_counter()
    wd_test = score_fight(engine_path, imgsz=IMGSZ, split="test", net=net)
    t_test = time.perf_counter() - t0
    wd_valid = score_fight(engine_path, imgsz=IMGSZ, split="valid", net=net)
    d4_valid = score_dec04_valid(engine_path, imgsz=IMGSZ, net=net)

    out = {
        "engine": str(engine_path),
        "wd_test": wd_test,
        "wd_test_elapsed_s": round(t_test, 2),
        "wd_valid": wd_valid,
        "dec04_valid": d4_valid,
        "combined_test_d4": round(0.5 * wd_test["fight"] + 0.5 * d4_valid["dec04_clean"], 4),
    }
    print(json.dumps(out, indent=2), flush=True)
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--prepare-data", action="store_true")
    ap.add_argument("--run-finetune", action="store_true")
    ap.add_argument("--finetune-epochs", type=int, default=10)
    ap.add_argument("--batch", type=int, default=4)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--run-expanded", action="store_true")
    ap.add_argument("--expanded-epochs", type=int, default=15)
    ap.add_argument("--eval-all", action="store_true")
    ap.add_argument("--score-engine", type=Path, default=None)
    ap.add_argument("--all", action="store_true")
    args = ap.parse_args()

    if args.all:
        prepare_datasets()
        run_approach_a_finetune(epochs=args.finetune_epochs, batch=args.batch, workers=args.workers)
        run_approach_b_expanded(epochs=args.expanded_epochs)
        run_eval_all()
        return 0

    if args.prepare_data:
        prepare_datasets()
    if args.run_finetune:
        run_approach_a_finetune(epochs=args.finetune_epochs, batch=args.batch, workers=args.workers)
    if args.run_expanded:
        run_approach_b_expanded(epochs=args.expanded_epochs)
    if args.eval_all:
        run_eval_all()
    if args.score_engine is not None:
        run_score_engine(args.score_engine)
    return 0


if __name__ == "__main__":
    sys.exit(main())
