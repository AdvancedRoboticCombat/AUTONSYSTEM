#!/usr/bin/env python3
"""Interactive web gallery to inspect and curate YOLO-seg images & masks.

Zero external dependencies (Python stdlib only). Supports:
- Split filtering (all, train, valid, flagged, rejected)
- Category & class filtering, filename search, pagination
- Live HTML5 <canvas> mask overlays (fill, outline, bbox, opacity slider)
- Full-frame vs. Zoom-to-Mask smart cropping on every card and lightbox
- Lightbox with scroll zoom, drag pan, Spacebar hold-to-peek raw image
- Non-destructive Reject/Quarantine (moves image+label to _rejected/) & Restore
- Flagging for follow-up and optional 0<->1 class swap
"""

from __future__ import annotations

import argparse
import json
import mimetypes
import os
import shutil
import threading
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, unquote, urlparse

DEFAULT_DATASET = Path("/home/arc-lab-pc/ZAC_AUTON/ZACVISIONQUEST/dataset/dec04_clean")
IMG_EXTS = {".jpg", ".jpeg", ".png", ".webp"}
CLASS_NAMES = {0: "robot", 1: "nemesis"}


def infer_category(stem: str) -> str:
    if stem.startswith("real_nem_"):
        return "real_nemesis"
    if stem.startswith("real_opp_"):
        return "real_opponent"
    if stem.startswith("comp_real_nemesis_plus_enemy"):
        return "comp_real_nem_plus_enemy"
    if stem.startswith("comp_real_opp_plus_nemesis"):
        return "comp_real_opp_plus_nem"
    if stem.startswith("comp_two_on_empty"):
        return "comp_two_on_empty"
    if stem.startswith("empty"):
        return "empty_battlebox"
    return "other"


def parse_yolo_seg(label_path: Path) -> list[dict[str, Any]]:
    """Parse YOLO segmentation .txt file into list of {cls, pts, bbox}."""
    if not label_path.exists():
        return []
    polys: list[dict[str, Any]] = []
    try:
        text = label_path.read_text(encoding="utf-8").strip()
    except OSError:
        return []
    if not text:
        return []
    for line in text.splitlines():
        parts = line.strip().split()
        if len(parts) < 7:
            continue
        try:
            cls_id = int(float(parts[0]))
            nums = [float(x) for x in parts[1:]]
        except ValueError:
            continue
        if len(nums) % 2 != 0:
            nums = nums[:-1]
        pts = [[nums[i], nums[i + 1]] for i in range(0, len(nums), 2)]
        if len(pts) < 3:
            continue
        xs = [p[0] for p in pts]
        ys = [p[1] for p in pts]
        polys.append({
            "cls": cls_id,
            "pts": pts,
            "bbox": [min(xs), min(ys), max(xs), max(ys)],
        })
    return polys


class DatasetStore:
    def __init__(self, root: Path) -> None:
        self.root = root.resolve()
        self.lock = threading.Lock()
        self.state_path = self.root / "_review_state.json"
        self.flagged: set[str] = set()
        self.items: list[dict[str, Any]] = []
        self._load_state()
        self.rescan()

    def _load_state(self) -> None:
        if self.state_path.exists():
            try:
                data = json.loads(self.state_path.read_text(encoding="utf-8"))
                self.flagged = set(data.get("flagged", []))
            except Exception:
                self.flagged = set()

    def _save_state(self) -> None:
        tmp = self.state_path.with_suffix(".json.tmp")
        tmp.write_text(
            json.dumps({"flagged": sorted(self.flagged)}, indent=2) + "\n",
            encoding="utf-8",
        )
        tmp.replace(self.state_path)

    def _clear_yolo_caches(self) -> None:
        for split in ("train", "valid"):
            for name in ("labels.cache", "labels.cache.npy"):
                p = self.root / split / name
                if p.exists():
                    try:
                        p.unlink()
                    except OSError:
                        pass

    def _scan_dir(self, split: str, rejected: bool) -> list[dict[str, Any]]:
        base = (self.root / "_rejected" / split) if rejected else (self.root / split)
        img_dir = base / "images"
        lbl_dir = base / "labels"
        if not img_dir.is_dir():
            return []
        found: list[dict[str, Any]] = []
        for img_path in sorted(img_dir.iterdir()):
            if not img_path.is_file() or img_path.suffix.lower() not in IMG_EXTS:
                continue
            stem = img_path.stem
            lbl_path = lbl_dir / f"{stem}.txt"
            polys = parse_yolo_seg(lbl_path)
            classes = sorted({p["cls"] for p in polys})
            if polys:
                x0 = min(p["bbox"][0] for p in polys)
                y0 = min(p["bbox"][1] for p in polys)
                x1 = max(p["bbox"][2] for p in polys)
                y1 = max(p["bbox"][3] for p in polys)
                union_bbox = [x0, y0, x1, y1]
            else:
                union_bbox = None
            key = f"{split}/{stem}"
            found.append({
                "key": key,
                "split": split,
                "stem": stem,
                "filename": img_path.name,
                "category": infer_category(stem),
                "rejected": rejected,
                "flagged": key in self.flagged,
                "classes": classes,
                "mask_count": len(polys),
                "union_bbox": union_bbox,
                "polys": polys,
            })
        return found

    def rescan(self) -> None:
        with self.lock:
            items: list[dict[str, Any]] = []
            for split in ("valid", "train"):
                items.extend(self._scan_dir(split, rejected=False))
            for split in ("valid", "train"):
                items.extend(self._scan_dir(split, rejected=True))
            self.items = items

    def _find_item(self, split: str, stem: str) -> dict[str, Any] | None:
        for it in self.items:
            if it["split"] == split and it["stem"] == stem:
                return it
        return None

    def query(
        self,
        split: str = "all",
        category: str = "all",
        cls_filter: str = "all",
        search: str = "",
        page: int = 1,
        per_page: int = 36,
    ) -> dict[str, Any]:
        with self.lock:
            # Compute global summary counts
            counts = {
                "active_total": 0,
                "train": 0,
                "valid": 0,
                "rejected": 0,
                "flagged": 0,
                "categories": {},
            }
            for it in self.items:
                if it["rejected"]:
                    counts["rejected"] += 1
                    continue
                counts["active_total"] += 1
                counts[it["split"]] = counts.get(it["split"], 0) + 1
                if it["flagged"]:
                    counts["flagged"] += 1
                cat = it["category"]
                counts["categories"][cat] = counts["categories"].get(cat, 0) + 1

            q = search.strip().lower()
            filtered: list[dict[str, Any]] = []
            for it in self.items:
                if split == "rejected":
                    if not it["rejected"]:
                        continue
                elif split == "flagged":
                    if it["rejected"] or not it["flagged"]:
                        continue
                elif split == "all":
                    if it["rejected"]:
                        continue
                else:
                    if it["rejected"] or it["split"] != split:
                        continue

                if category != "all" and it["category"] != category:
                    continue

                cls_set = set(it["classes"])
                if cls_filter == "nemesis" and 1 not in cls_set:
                    continue
                elif cls_filter == "robot" and 0 not in cls_set:
                    continue
                elif cls_filter == "both" and not ({0, 1}.issubset(cls_set)):
                    continue
                elif cls_filter == "empty" and len(cls_set) != 0:
                    continue
                elif cls_filter == "multi" and it["mask_count"] < 2:
                    continue

                if q and q not in it["filename"].lower() and q not in it["category"].lower():
                    continue

                filtered.append(it)

            total = len(filtered)
            per_page = max(1, min(per_page, 200))
            total_pages = max(1, (total + per_page - 1) // per_page)
            page = max(1, min(page, total_pages))
            start = (page - 1) * per_page
            page_items = filtered[start : start + per_page]

            return {
                "dataset": str(self.root),
                "class_names": CLASS_NAMES,
                "counts": counts,
                "total": total,
                "page": page,
                "per_page": per_page,
                "total_pages": total_pages,
                "items": page_items,
            }

    def resolve_image(self, split: str, rejected: bool, filename: str) -> Path | None:
        if split not in ("train", "valid"):
            return None
        if "/" in filename or "\\" in filename or ".." in filename:
            return None
        base = (self.root / "_rejected" / split) if rejected else (self.root / split)
        p = (base / "images" / filename).resolve()
        if not str(p).startswith(str(self.root)):
            return None
        return p if p.is_file() else None

    def set_rejected(self, split: str, stem: str, reject: bool) -> dict[str, Any]:
        if split not in ("train", "valid"):
            raise ValueError("Invalid split")
        with self.lock:
            it = self._find_item(split, stem)
            if not it:
                raise FileNotFoundError(f"Item not found: {split}/{stem}")
            if it["rejected"] == reject:
                return it

            src_base = (self.root / split) if reject else (self.root / "_rejected" / split)
            dst_base = (self.root / "_rejected" / split) if reject else (self.root / split)
            (dst_base / "images").mkdir(parents=True, exist_ok=True)
            (dst_base / "labels").mkdir(parents=True, exist_ok=True)

            src_img = src_base / "images" / it["filename"]
            dst_img = dst_base / "images" / it["filename"]
            if src_img.exists():
                shutil.move(str(src_img), str(dst_img))

            src_lbl = src_base / "labels" / f"{stem}.txt"
            dst_lbl = dst_base / "labels" / f"{stem}.txt"
            if src_lbl.exists():
                shutil.move(str(src_lbl), str(dst_lbl))

            it["rejected"] = reject
            self._clear_yolo_caches()
            return it

    def set_flagged(self, split: str, stem: str, flagged: bool) -> dict[str, Any]:
        with self.lock:
            it = self._find_item(split, stem)
            if not it:
                raise FileNotFoundError(f"Item not found: {split}/{stem}")
            key = it["key"]
            if flagged:
                self.flagged.add(key)
            else:
                self.flagged.discard(key)
            it["flagged"] = flagged
            self._save_state()
            return it

    def swap_class(self, split: str, stem: str, poly_index: int | None = None) -> dict[str, Any]:
        with self.lock:
            it = self._find_item(split, stem)
            if not it:
                raise FileNotFoundError(f"Item not found: {split}/{stem}")
            base = (self.root / "_rejected" / split) if it["rejected"] else (self.root / split)
            lbl_path = base / "labels" / f"{stem}.txt"
            if not lbl_path.exists():
                raise FileNotFoundError("Label file does not exist")
            lines = [ln.strip() for ln in lbl_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
            new_lines: list[str] = []
            for idx, line in enumerate(lines):
                parts = line.split()
                if len(parts) >= 7 and (poly_index is None or idx == poly_index):
                    cid = int(float(parts[0]))
                    parts[0] = str(1 - cid if cid in (0, 1) else cid)
                new_lines.append(" ".join(parts))
            tmp = lbl_path.with_suffix(".txt.tmp")
            tmp.write_text("\n".join(new_lines) + ("\n" if new_lines else ""), encoding="utf-8")
            tmp.replace(lbl_path)
            polys = parse_yolo_seg(lbl_path)
            it["polys"] = polys
            it["classes"] = sorted({p["cls"] for p in polys})
            it["mask_count"] = len(polys)
            self._clear_yolo_caches()
            return it


HTML_PAGE = r"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1" />
<title>Dec 4 Dataset & Mask Review Gallery — Nemesis Vision</title>
<style>
  :root {
    --bg: #0b0e14;
    --panel: #131823;
    --panel2: #1a2130;
    --border: #263044;
    --text: #e6ecf5;
    --muted: #8b99b3;
    --nem: #00f5a0;
    --rob: #ff6b2b;
    --warn: #f5b700;
    --danger: #ff445a;
    --accent: #4c9aff;
  }
  * { box-sizing: border-box; }
  body {
    margin: 0;
    background: var(--bg);
    color: var(--text);
    font-family: Inter, ui-sans-serif, system-ui, -apple-system, Segoe UI, Roboto, sans-serif;
    font-size: 13px;
  }
  header {
    position: sticky;
    top: 0;
    z-index: 30;
    background: rgba(11, 14, 20, 0.96);
    backdrop-filter: blur(8px);
    border-bottom: 1px solid var(--border);
    padding: 10px 16px;
  }
  .top-row {
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    gap: 10px;
    justify-content: space-between;
  }
  .brand {
    display: flex;
    align-items: center;
    gap: 10px;
  }
  .brand h1 {
    margin: 0;
    font-size: 15px;
    font-weight: 700;
    letter-spacing: 0.02em;
  }
  .legend {
    display: flex;
    align-items: center;
    gap: 12px;
    font-size: 12px;
    color: var(--muted);
  }
  .dot {
    display: inline-block;
    width: 10px;
    height: 10px;
    border-radius: 50%;
    margin-right: 5px;
    vertical-align: -1px;
  }
  .dot.nem { background: var(--nem); box-shadow: 0 0 8px var(--nem); }
  .dot.rob { background: var(--rob); box-shadow: 0 0 8px var(--rob); }
  .controls {
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    gap: 8px;
    margin-top: 9px;
  }
  .group {
    display: inline-flex;
    align-items: center;
    gap: 4px;
    background: var(--panel);
    border: 1px solid var(--border);
    border-radius: 8px;
    padding: 3px;
  }
  button, select, input[type="text"] {
    background: var(--panel2);
    color: var(--text);
    border: 1px solid var(--border);
    border-radius: 6px;
    padding: 5px 9px;
    font-size: 12px;
    cursor: pointer;
  }
  button:hover { border-color: #425475; background: #222c40; }
  button.active {
    background: #1d3557;
    border-color: var(--accent);
    color: #fff;
    font-weight: 600;
  }
  button.danger { border-color: rgba(255,68,90,0.5); color: #ff8e9b; }
  button.danger:hover { background: rgba(255,68,90,0.2); border-color: var(--danger); color: #fff; }
  button.warn { border-color: rgba(245,183,0,0.5); color: #ffd966; }
  button.warn.active { background: rgba(245,183,0,0.25); border-color: var(--warn); color: #fff; }
  button.ok { border-color: rgba(0,245,160,0.45); color: #7fffd0; }
  button.ok:hover { background: rgba(0,245,160,0.18); }
  .tab-btn {
    border: none;
    background: transparent;
    color: var(--muted);
    padding: 4px 9px;
    border-radius: 6px;
  }
  .tab-btn.active {
    background: #253552;
    color: #fff;
  }
  .badge {
    display: inline-block;
    font-size: 10px;
    padding: 1px 5px;
    border-radius: 999px;
    background: rgba(255,255,255,0.08);
    margin-left: 4px;
    color: var(--muted);
  }
  .tab-btn.active .badge { color: #dbeafe; background: rgba(76,154,255,0.3); }
  label.slider-wrap {
    display: inline-flex;
    align-items: center;
    gap: 6px;
    padding: 0 8px;
    color: var(--muted);
    font-size: 12px;
  }
  input[type="range"] { width: 76px; accent-color: var(--accent); }
  input[type="text"] { width: 170px; cursor: text; }

  main {
    padding: 14px 16px 60px;
  }
  .status-bar {
    display: flex;
    flex-wrap: wrap;
    justify-content: space-between;
    align-items: center;
    gap: 8px;
    margin-bottom: 12px;
    color: var(--muted);
    font-size: 12px;
  }
  .pager {
    display: flex;
    align-items: center;
    gap: 6px;
  }
  .grid {
    display: grid;
    gap: 12px;
    grid-template-columns: repeat(var(--cols, 3), minmax(0, 1fr));
  }
  .card {
    background: var(--panel);
    border: 1px solid var(--border);
    border-radius: 10px;
    overflow: hidden;
    display: flex;
    flex-direction: column;
    transition: border-color 0.12s, transform 0.12s;
  }
  .card:hover { border-color: #496088; }
  .card.flagged { border-color: var(--warn); box-shadow: 0 0 0 1px rgba(245,183,0,0.35); }
  .card.rejected { border-color: var(--danger); opacity: 0.85; }
  .thumb-wrap {
    position: relative;
    width: 100%;
    aspect-ratio: 16 / 9;
    background: #06080d;
    cursor: zoom-in;
    overflow: hidden;
  }
  .thumb-wrap canvas {
    width: 100%;
    height: 100%;
    display: block;
  }
  .pill-row {
    position: absolute;
    top: 6px;
    left: 6px;
    display: flex;
    gap: 4px;
    pointer-events: none;
  }
  .pill {
    font-size: 10px;
    font-weight: 700;
    padding: 2px 6px;
    border-radius: 5px;
    background: rgba(10,14,20,0.82);
    border: 1px solid rgba(255,255,255,0.14);
    letter-spacing: 0.03em;
  }
  .pill.nem { color: var(--nem); border-color: rgba(0,245,160,0.45); }
  .pill.rob { color: var(--rob); border-color: rgba(255,107,43,0.45); }
  .pill.empty { color: #94a3b8; }
  .pill.valid { color: #7dd3fc; border-color: rgba(125,211,252,0.45); }
  .pill.flag { color: var(--warn); border-color: rgba(245,183,0,0.6); }

  .card-meta {
    padding: 7px 9px;
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 6px;
    border-top: 1px solid var(--border);
  }
  .card-title {
    min-width: 0;
    overflow: hidden;
    text-overflow: ellipsis;
    white-space: nowrap;
    font-family: ui-monospace, SFMono-Regular, Menlo, monospace;
    font-size: 11px;
    color: #cdd8eb;
  }
  .card-actions {
    display: flex;
    gap: 4px;
    flex-shrink: 0;
  }
  .card-actions button {
    padding: 3px 6px;
    font-size: 11px;
  }

  /* Lightbox */
  .lightbox {
    position: fixed;
    inset: 0;
    z-index: 100;
    background: rgba(5, 7, 11, 0.96);
    display: none;
    flex-direction: column;
  }
  .lightbox.open { display: flex; }
  .lb-bar {
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    justify-content: space-between;
    gap: 8px;
    padding: 8px 14px;
    background: var(--panel);
    border-bottom: 1px solid var(--border);
  }
  .lb-title {
    font-family: ui-monospace, SFMono-Regular, Menlo, monospace;
    font-size: 13px;
    font-weight: 600;
  }
  .lb-stage {
    position: relative;
    flex: 1;
    overflow: hidden;
    cursor: grab;
    background: #05070b;
  }
  .lb-stage.dragging { cursor: grabbing; }
  .lb-stage canvas {
    width: 100%;
    height: 100%;
    display: block;
  }
  .lb-footer {
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    justify-content: space-between;
    gap: 10px;
    padding: 7px 14px;
    background: var(--panel);
    border-top: 1px solid var(--border);
    color: var(--muted);
    font-size: 12px;
  }
  kbd {
    display: inline-block;
    padding: 1px 5px;
    font-size: 11px;
    font-family: ui-monospace, monospace;
    background: var(--panel2);
    border: 1px solid var(--border);
    border-radius: 4px;
    color: var(--text);
  }
  .toast {
    position: fixed;
    bottom: 18px;
    right: 18px;
    z-index: 200;
    background: #1c273b;
    border: 1px solid var(--accent);
    color: #fff;
    padding: 9px 14px;
    border-radius: 8px;
    font-size: 12px;
    display: none;
    box-shadow: 0 8px 24px rgba(0,0,0,0.5);
  }
  .toast.show { display: flex; align-items: center; gap: 10px; }
</style>
</head>
<body>
<header>
  <div class="top-row">
    <div class="brand">
      <h1>NEMESIS VISION — DEC 4 DATASET GALLERY</h1>
      <div class="legend">
        <span><span class="dot nem"></span>1: nemesis</span>
        <span><span class="dot rob"></span>0: robot (opponent)</span>
      </div>
    </div>
    <div class="group" id="splitTabs">
      <button class="tab-btn active" data-split="all">All <span class="badge" id="cnt-all">0</span></button>
      <button class="tab-btn" data-split="valid">Valid (Real) <span class="badge" id="cnt-valid">0</span></button>
      <button class="tab-btn" data-split="train">Train <span class="badge" id="cnt-train">0</span></button>
      <button class="tab-btn" data-split="flagged">Flagged <span class="badge" id="cnt-flagged">0</span></button>
      <button class="tab-btn" data-split="rejected">Rejected <span class="badge" id="cnt-rejected">0</span></button>
    </div>
  </div>
  <div class="controls">
    <select id="categorySel" title="Filter by category">
      <option value="all">All Categories</option>
    </select>
    <select id="clsSel" title="Filter by classes present">
      <option value="all">All Classes</option>
      <option value="nemesis">Has Nemesis (1)</option>
      <option value="robot">Has Robot (0)</option>
      <option value="both">Both (Nemesis + Robot)</option>
      <option value="multi">2+ Masks</option>
      <option value="empty">Empty (0 Masks)</option>
    </select>
    <input id="searchBox" type="text" placeholder="Search filename..." />

    <div class="group">
      <button id="btnCrop" title="Toggle smart zoom-to-mask vs full BattleBox frame (C)">Crop to Mask (C)</button>
      <button id="btnMask" class="active" title="Toggle mask overlay (M)">Masks: ON (M)</button>
      <button id="btnBbox" title="Toggle bounding boxes (B)">BBox (B)</button>
      <label class="slider-wrap">
        Fill
        <input id="opacitySlider" type="range" min="0" max="85" value="35" />
        <span id="opacityVal">35%</span>
      </label>
    </div>

    <div class="group">
      <select id="colsSel" title="Grid columns">
        <option value="2">2 cols</option>
        <option value="3" selected>3 cols</option>
        <option value="4">4 cols</option>
        <option value="5">5 cols</option>
      </select>
      <select id="perPageSel" title="Items per page">
        <option value="24">24 / page</option>
        <option value="36" selected>36 / page</option>
        <option value="60">60 / page</option>
        <option value="96">96 / page</option>
      </select>
      <button id="btnRescan" title="Rescan disk">Rescan</button>
    </div>
  </div>
</header>

<main>
  <div class="status-bar">
    <div id="statusText">Loading dataset...</div>
    <div class="pager">
      <button id="prevPageTop">&larr; Prev</button>
      <span id="pageInfoTop">Page 1 / 1</span>
      <button id="nextPageTop">Next &rarr;</button>
    </div>
  </div>
  <div class="grid" id="grid"></div>
  <div class="status-bar" style="margin-top: 14px;">
    <div id="hintText">Click any card to open full-res zoomable inspector. Hold <kbd>Space</kbd> in lightbox to peek raw image without mask.</div>
    <div class="pager">
      <button id="prevPageBot">&larr; Prev</button>
      <span id="pageInfoBot">Page 1 / 1</span>
      <button id="nextPageBot">Next &rarr;</button>
    </div>
  </div>
</main>

<!-- Lightbox -->
<div class="lightbox" id="lightbox">
  <div class="lb-bar">
    <div class="lb-title" id="lbTitle"></div>
    <div style="display:flex; flex-wrap:wrap; gap:6px; align-items:center;">
      <button id="lbPrev">&larr; Prev</button>
      <button id="lbNext">Next &rarr;</button>
      <button id="lbToggleMask" class="active">Mask (M)</button>
      <button id="lbZoomFit">Full Frame (0)</button>
      <button id="lbZoomMask">Zoom to Mask (C)</button>
      <button id="lbSwap" title="Swap class ID 0 <-> 1 for all masks in this frame">Swap 0&harr;1</button>
      <button id="lbFlag" class="warn">Flag (F)</button>
      <button id="lbReject" class="danger">Reject (X)</button>
      <button id="lbClose">Close (Esc)</button>
    </div>
  </div>
  <div class="lb-stage" id="lbStage">
    <canvas id="lbCanvas"></canvas>
  </div>
  <div class="lb-footer">
    <div id="lbMeta"></div>
    <div>
      <kbd>&larr;</kbd>/<kbd>&rarr;</kbd> Prev/Next &middot;
      <kbd>Space</kbd> Hold raw &middot;
      <kbd>M</kbd> Mask &middot;
      <kbd>C</kbd> Zoom mask &middot;
      <kbd>0</kbd> Fit &middot;
      <kbd>F</kbd> Flag &middot;
      <kbd>X</kbd> Reject/Restore &middot;
      Wheel: Zoom &middot; Drag: Pan
    </div>
  </div>
</div>

<div class="toast" id="toast">
  <span id="toastMsg"></span>
  <button id="toastUndo" style="display:none;">Undo</button>
</div>

<script>
const COLORS = {
  0: { name: 'robot',   stroke: '#ff6b2b', fillRgb: '255, 107, 43' },
  1: { name: 'nemesis', stroke: '#00f5a0', fillRgb: '0, 245, 160' },
};

const state = {
  split: 'all',
  category: 'all',
  cls: 'all',
  search: '',
  page: 1,
  perPage: 36,
  totalPages: 1,
  total: 0,
  items: [],
  showMask: true,
  showBbox: false,
  cropMode: false,
  opacity: 0.35,
  // Lightbox
  lbIdx: -1,
  lbImg: null,
  lbPeekRaw: false,
  lbZoom: 1,
  lbPanX: 0,
  lbPanY: 0,
  lbDragging: false,
  lbDragStartX: 0,
  lbDragStartY: 0,
  lbPanStartX: 0,
  lbPanStartY: 0,
  lastReject: null,
};

const imgCache = new Map();
function loadImage(url) {
  if (imgCache.has(url)) return imgCache.get(url);
  const p = new Promise((resolve, reject) => {
    const img = new Image();
    img.onload = () => resolve(img);
    img.onerror = reject;
    img.src = url;
  });
  if (imgCache.size > 220) {
    const firstKey = imgCache.keys().next().value;
    imgCache.delete(firstKey);
  }
  imgCache.set(url, p);
  return p;
}

function itemImgUrl(it) {
  const prefix = it.rejected ? 'rejected' : 'active';
  return `/img/${prefix}/${it.split}/${encodeURIComponent(it.filename)}`;
}

function computeCropRect(imgW, imgH, unionBbox) {
  if (!unionBbox) return { sx: 0, sy: 0, sw: imgW, sh: imgH };
  const [x0, y0, x1, y1] = unionBbox;
  const bw = Math.max((x1 - x0) * imgW, 60);
  const bh = Math.max((y1 - y0) * imgH, 60);
  const cx = ((x0 + x1) / 2) * imgW;
  const cy = ((y0 + y1) / 2) * imgH;
  // Add comfortable 90% padding around masks and enforce 16:9 aspect
  let sw = Math.max(bw * 2.2, 420);
  let sh = Math.max(bh * 2.2, 240);
  const targetRatio = 16 / 9;
  if (sw / sh < targetRatio) sw = sh * targetRatio;
  else sh = sw / targetRatio;
  sw = Math.min(sw, imgW);
  sh = Math.min(sh, imgH);
  let sx = cx - sw / 2;
  let sy = cy - sh / 2;
  sx = Math.max(0, Math.min(imgW - sw, sx));
  sy = Math.max(0, Math.min(imgH - sh, sy));
  return { sx, sy, sw, sh };
}

function drawPolys(ctx, polys, imgW, imgH, mapX, mapY, scaleFactor, opts) {
  if (!opts.showMask && !opts.showBbox) return;
  for (const poly of polys) {
    const col = COLORS[poly.cls] || { name: `cls${poly.cls}`, stroke: '#60a5fa', fillRgb: '96, 165, 250' };
    if (opts.showMask && poly.pts.length >= 3) {
      ctx.beginPath();
      for (let i = 0; i < poly.pts.length; i++) {
        const px = mapX(poly.pts[i][0] * imgW);
        const py = mapY(poly.pts[i][1] * imgH);
        if (i === 0) ctx.moveTo(px, py);
        else ctx.lineTo(px, py);
      }
      ctx.closePath();
      if (opts.opacity > 0) {
        ctx.fillStyle = `rgba(${col.fillRgb}, ${opts.opacity})`;
        ctx.fill();
      }
      ctx.strokeStyle = col.stroke;
      ctx.lineWidth = Math.max(1.5, Math.min(3.5, 2.0 * scaleFactor));
      ctx.stroke();
    }
    if (opts.showBbox && poly.bbox) {
      const x0 = mapX(poly.bbox[0] * imgW);
      const y0 = mapY(poly.bbox[1] * imgH);
      const x1 = mapX(poly.bbox[2] * imgW);
      const y1 = mapY(poly.bbox[3] * imgH);
      ctx.strokeStyle = col.stroke;
      ctx.lineWidth = 1.5;
      ctx.setLineDash([5, 4]);
      ctx.strokeRect(x0, y0, x1 - x0, y1 - y0);
      ctx.setLineDash([]);
    }
    // Label chip near top-left of bbox
    if (poly.bbox) {
      const lx = mapX(poly.bbox[0] * imgW);
      const ly = Math.max(14, mapY(poly.bbox[1] * imgH) - 4);
      const label = `${poly.cls}:${col.name.toUpperCase()}`;
      ctx.font = `700 ${opts.fontSize || 11}px ui-monospace, monospace`;
      const tw = ctx.measureText(label).width + 8;
      const th = (opts.fontSize || 11) + 5;
      ctx.fillStyle = 'rgba(10, 14, 20, 0.82)';
      ctx.fillRect(lx, ly - th + 2, tw, th);
      ctx.fillStyle = col.stroke;
      ctx.fillText(label, lx + 4, ly - 2);
    }
  }
}

function renderCardCanvas(canvas, img, it) {
  const rect = canvas.getBoundingClientRect();
  const dpr = Math.min(window.devicePixelRatio || 1, 2);
  const cw = Math.max(320, Math.round((rect.width || 420) * dpr));
  const ch = Math.max(180, Math.round((rect.height || 236) * dpr));
  if (canvas.width !== cw || canvas.height !== ch) {
    canvas.width = cw;
    canvas.height = ch;
  }
  const ctx = canvas.getContext('2d');
  ctx.fillStyle = '#06080d';
  ctx.fillRect(0, 0, cw, ch);

  const imgW = img.naturalWidth;
  const imgH = img.naturalHeight;
  let sx = 0, sy = 0, sw = imgW, sh = imgH;
  if (state.cropMode && it.union_bbox) {
    ({ sx, sy, sw, sh } = computeCropRect(imgW, imgH, it.union_bbox));
  }
  // Fit source rect into canvas preserving aspect ratio
  const scale = Math.min(cw / sw, ch / sh);
  const dw = sw * scale;
  const dh = sh * scale;
  const dx = (cw - dw) / 2;
  const dy = (ch - dh) / 2;

  ctx.drawImage(img, sx, sy, sw, sh, dx, dy, dw, dh);
  drawPolys(
    ctx,
    it.polys,
    imgW,
    imgH,
    (x) => dx + (x - sx) * scale,
    (y) => dy + (y - sy) * scale,
    dpr,
    { showMask: state.showMask, showBbox: state.showBbox, opacity: state.opacity, fontSize: Math.round(11 * dpr) }
  );
}

const cardRefs = [];
function redrawAllCards() {
  for (const ref of cardRefs) {
    if (ref.img) renderCardCanvas(ref.canvas, ref.img, ref.item);
  }
}

function renderGrid() {
  const grid = document.getElementById('grid');
  grid.innerHTML = '';
  cardRefs.length = 0;

  if (!state.items.length) {
    grid.innerHTML = '<div style="grid-column:1/-1; padding:40px; text-align:center; color:var(--muted);">No images match the current filter.</div>';
    return;
  }

  state.items.forEach((it, idx) => {
    const card = document.createElement('div');
    card.className = 'card' + (it.flagged ? ' flagged' : '') + (it.rejected ? ' rejected' : '');

    const wrap = document.createElement('div');
    wrap.className = 'thumb-wrap';
    wrap.addEventListener('click', () => openLightbox(idx));

    const canvas = document.createElement('canvas');
    wrap.appendChild(canvas);

    const pills = document.createElement('div');
    pills.className = 'pill-row';
    if (it.split === 'valid') pills.innerHTML += '<span class="pill valid">VALID</span>';
    if (it.classes.includes(1)) pills.innerHTML += '<span class="pill nem">NEMESIS</span>';
    if (it.classes.includes(0)) pills.innerHTML += '<span class="pill rob">ROBOT</span>';
    if (it.classes.length === 0) pills.innerHTML += '<span class="pill empty">EMPTY</span>';
    if (it.flagged) pills.innerHTML += '<span class="pill flag">FLAGGED</span>';
    wrap.appendChild(pills);

    const meta = document.createElement('div');
    meta.className = 'card-meta';
    const title = document.createElement('div');
    title.className = 'card-title';
    title.title = `${it.split}/${it.filename} (${it.category}, ${it.mask_count} masks)`;
    title.textContent = it.filename;

    const actions = document.createElement('div');
    actions.className = 'card-actions';

    const btnF = document.createElement('button');
    btnF.className = 'warn' + (it.flagged ? ' active' : '');
    btnF.textContent = it.flagged ? 'Unflag' : 'Flag';
    btnF.onclick = (e) => { e.stopPropagation(); toggleFlag(it); };

    const btnX = document.createElement('button');
    btnX.className = it.rejected ? 'ok' : 'danger';
    btnX.textContent = it.rejected ? 'Restore' : 'Reject';
    btnX.onclick = (e) => { e.stopPropagation(); toggleReject(it); };

    actions.appendChild(btnF);
    actions.appendChild(btnX);
    meta.appendChild(title);
    meta.appendChild(actions);

    card.appendChild(wrap);
    card.appendChild(meta);
    grid.appendChild(card);

    const ref = { canvas, item: it, img: null };
    cardRefs.push(ref);
    loadImage(itemImgUrl(it)).then((img) => {
      ref.img = img;
      renderCardCanvas(canvas, img, it);
    }).catch(() => {});
  });
}

function updateCounts(counts) {
  document.getElementById('cnt-all').textContent = counts.active_total;
  document.getElementById('cnt-valid').textContent = counts.valid;
  document.getElementById('cnt-train').textContent = counts.train;
  document.getElementById('cnt-flagged').textContent = counts.flagged;
  document.getElementById('cnt-rejected').textContent = counts.rejected;

  const sel = document.getElementById('categorySel');
  const cur = state.category;
  const cats = Object.entries(counts.categories || {}).sort((a, b) => a[0].localeCompare(b[0]));
  sel.innerHTML = '<option value="all">All Categories (' + counts.active_total + ')</option>';
  for (const [k, v] of cats) {
    const opt = document.createElement('option');
    opt.value = k;
    opt.textContent = `${k} (${v})`;
    sel.appendChild(opt);
  }
  sel.value = cur;
}

async function fetchPage() {
  const params = new URLSearchParams({
    split: state.split,
    category: state.category,
    cls: state.cls,
    search: state.search,
    page: String(state.page),
    per_page: String(state.perPage),
  });
  const res = await fetch('/api/items?' + params.toString());
  const data = await res.json();
  state.items = data.items;
  state.page = data.page;
  state.totalPages = data.total_pages;
  state.total = data.total;
  updateCounts(data.counts);

  const start = data.total ? ((data.page - 1) * data.per_page + 1) : 0;
  const end = Math.min(data.page * data.per_page, data.total);
  document.getElementById('statusText').textContent =
    `Showing ${start}–${end} of ${data.total} matching images (${data.dataset})`;
  const pTxt = `Page ${data.page} / ${data.total_pages}`;
  document.getElementById('pageInfoTop').textContent = pTxt;
  document.getElementById('pageInfoBot').textContent = pTxt;

  renderGrid();
}

/* Lightbox logic */
function resetLbView(fitToMask = false) {
  const stage = document.getElementById('lbStage');
  const cw = stage.clientWidth || 1200;
  const ch = stage.clientHeight || 700;
  const img = state.lbImg;
  if (!img) return;
  const imgW = img.naturalWidth;
  const imgH = img.naturalHeight;
  const it = state.items[state.lbIdx];

  if (fitToMask && it && it.union_bbox) {
    const { sx, sy, sw, sh } = computeCropRect(imgW, imgH, it.union_bbox);
    const scale = Math.min(cw / sw, ch / sh);
    state.lbZoom = scale;
    state.lbPanX = (cw - sw * scale) / 2 - sx * scale;
    state.lbPanY = (ch - sh * scale) / 2 - sy * scale;
  } else {
    const scale = Math.min(cw / imgW, ch / imgH) * 0.98;
    state.lbZoom = scale;
    state.lbPanX = (cw - imgW * scale) / 2;
    state.lbPanY = (ch - imgH * scale) / 2;
  }
  drawLightbox();
}

function drawLightbox() {
  if (state.lbIdx < 0 || !state.lbImg) return;
  const stage = document.getElementById('lbStage');
  const canvas = document.getElementById('lbCanvas');
  const dpr = Math.min(window.devicePixelRatio || 1, 2);
  const cw = Math.round(stage.clientWidth * dpr);
  const ch = Math.round(stage.clientHeight * dpr);
  if (canvas.width !== cw || canvas.height !== ch) {
    canvas.width = cw;
    canvas.height = ch;
  }
  const ctx = canvas.getContext('2d');
  ctx.fillStyle = '#05070b';
  ctx.fillRect(0, 0, cw, ch);

  const img = state.lbImg;
  const z = state.lbZoom * dpr;
  const px = state.lbPanX * dpr;
  const py = state.lbPanY * dpr;
  ctx.drawImage(img, px, py, img.naturalWidth * z, img.naturalHeight * z);

  const it = state.items[state.lbIdx];
  if (!state.lbPeekRaw) {
    drawPolys(
      ctx,
      it.polys,
      img.naturalWidth,
      img.naturalHeight,
      (x) => px + x * z,
      (y) => py + y * z,
      dpr,
      { showMask: state.showMask, showBbox: state.showBbox, opacity: state.opacity, fontSize: Math.round(13 * dpr) }
    );
  }
}

async function openLightbox(idx) {
  if (idx < 0 || idx >= state.items.length) return;
  state.lbIdx = idx;
  const it = state.items[idx];
  document.getElementById('lightbox').classList.add('open');
  updateLbHeader(it);
  const img = await loadImage(itemImgUrl(it));
  if (state.lbIdx !== idx) return;
  state.lbImg = img;
  updateLbHeader(it, img);
  resetLbView(state.cropMode);
}

function updateLbHeader(it, img = null) {
  const globalIndex = (state.page - 1) * state.perPage + state.lbIdx + 1;
  document.getElementById('lbTitle').textContent =
    `[${globalIndex}/${state.total}] ${it.split}/${it.filename}`;
  const polySummary = it.polys.map((p, i) => {
    const col = COLORS[p.cls] || { name: `cls${p.cls}` };
    const bw = Math.round((p.bbox[2] - p.bbox[0]) * (img ? img.naturalWidth : 100));
    const bh = Math.round((p.bbox[3] - p.bbox[1]) * (img ? img.naturalHeight : 100));
    const unit = img ? 'px' : '%';
    return `#${i + 1} ${p.cls}:${col.name} (${p.pts.length} pts, ${bw}×${bh}${unit})`;
  }).join('  |  ') || 'No masks (empty frame)';
  const resTxt = img ? `${img.naturalWidth}×${img.naturalHeight}` : '...';
  document.getElementById('lbMeta').textContent =
    `${it.category} · ${resTxt} · ${polySummary}`;

  const btnF = document.getElementById('lbFlag');
  btnF.textContent = it.flagged ? 'Unflag (F)' : 'Flag (F)';
  btnF.classList.toggle('active', it.flagged);

  const btnX = document.getElementById('lbReject');
  btnX.textContent = it.rejected ? 'Restore (X)' : 'Reject (X)';
  btnX.className = it.rejected ? 'ok' : 'danger';

  const btnM = document.getElementById('lbToggleMask');
  btnM.classList.toggle('active', state.showMask);
  btnM.textContent = state.showMask ? 'Mask: ON (M)' : 'Mask: OFF (M)';
}

function closeLightbox() {
  state.lbIdx = -1;
  state.lbImg = null;
  state.lbPeekRaw = false;
  document.getElementById('lightbox').classList.remove('open');
}

async function stepLightbox(delta) {
  const next = state.lbIdx + delta;
  if (next >= 0 && next < state.items.length) {
    openLightbox(next);
  } else if (delta > 0 && state.page < state.totalPages) {
    state.page += 1;
    await fetchPage();
    if (state.items.length) openLightbox(0);
  } else if (delta < 0 && state.page > 1) {
    state.page -= 1;
    await fetchPage();
    if (state.items.length) openLightbox(state.items.length - 1);
  }
}

let toastTimer = null;
function showToast(msg, undoAction = null) {
  const el = document.getElementById('toast');
  document.getElementById('toastMsg').textContent = msg;
  const btn = document.getElementById('toastUndo');
  if (undoAction) {
    btn.style.display = 'inline-block';
    btn.onclick = () => { el.classList.remove('show'); undoAction(); };
  } else {
    btn.style.display = 'none';
  }
  el.classList.add('show');
  clearTimeout(toastTimer);
  toastTimer = setTimeout(() => el.classList.remove('show'), 5000);
}

async function toggleReject(it, fromLightbox = false) {
  const reject = !it.rejected;
  const endpoint = reject ? '/api/reject' : '/api/restore';
  const res = await fetch(endpoint, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ split: it.split, stem: it.stem }),
  });
  if (!res.ok) { showToast('Action failed'); return; }
  const prevIdx = state.lbIdx;
  await fetchPage();
  showToast(
    reject ? `Quarantined ${it.filename} to _rejected/` : `Restored ${it.filename}`,
    () => toggleReject({ ...it, rejected: reject }, false)
  );
  if (fromLightbox) {
    if (!state.items.length) closeLightbox();
    else openLightbox(Math.min(prevIdx, state.items.length - 1));
  }
}

async function toggleFlag(it, fromLightbox = false) {
  const flagged = !it.flagged;
  const res = await fetch('/api/flag', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ split: it.split, stem: it.stem, flagged }),
  });
  if (!res.ok) return;
  it.flagged = flagged;
  if (fromLightbox) updateLbHeader(it, state.lbImg);
  await fetchPage();
  if (fromLightbox && state.lbIdx >= 0 && state.lbIdx < state.items.length) {
    updateLbHeader(state.items[state.lbIdx], state.lbImg);
  }
}

async function swapClass(it) {
  if (!it.polys.length) { showToast('No masks to swap'); return; }
  const res = await fetch('/api/swap_class', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ split: it.split, stem: it.stem }),
  });
  if (!res.ok) { showToast('Swap failed'); return; }
  const updated = await res.json();
  Object.assign(it, updated);
  updateLbHeader(it, state.lbImg);
  drawLightbox();
  redrawAllCards();
  showToast(`Swapped class 0↔1 on ${it.filename}`);
}

/* Wire UI events */
document.querySelectorAll('#splitTabs .tab-btn').forEach((btn) => {
  btn.onclick = () => {
    document.querySelectorAll('#splitTabs .tab-btn').forEach((b) => b.classList.remove('active'));
    btn.classList.add('active');
    state.split = btn.dataset.split;
    state.page = 1;
    fetchPage();
  };
});

document.getElementById('categorySel').onchange = (e) => { state.category = e.target.value; state.page = 1; fetchPage(); };
document.getElementById('clsSel').onchange = (e) => { state.cls = e.target.value; state.page = 1; fetchPage(); };
let searchTimer = null;
document.getElementById('searchBox').oninput = (e) => {
  clearTimeout(searchTimer);
  searchTimer = setTimeout(() => { state.search = e.target.value; state.page = 1; fetchPage(); }, 180);
};
document.getElementById('colsSel').onchange = (e) => {
  document.getElementById('grid').style.setProperty('--cols', e.target.value);
  setTimeout(redrawAllCards, 40);
};
document.getElementById('perPageSel').onchange = (e) => {
  state.perPage = parseInt(e.target.value, 10);
  state.page = 1;
  fetchPage();
};
document.getElementById('btnRescan').onclick = async () => {
  await fetch('/api/rescan', { method: 'POST' });
  await fetchPage();
  showToast('Rescanned dataset directory');
};

function syncToggleBtns() {
  const btnM = document.getElementById('btnMask');
  btnM.classList.toggle('active', state.showMask);
  btnM.textContent = state.showMask ? 'Masks: ON (M)' : 'Masks: OFF (M)';
  document.getElementById('btnBbox').classList.toggle('active', state.showBbox);
  const btnC = document.getElementById('btnCrop');
  btnC.classList.toggle('active', state.cropMode);
  btnC.textContent = state.cropMode ? 'Zoomed to Mask (C)' : 'Crop to Mask (C)';
  if (state.lbIdx >= 0 && state.items[state.lbIdx]) {
    updateLbHeader(state.items[state.lbIdx], state.lbImg);
    drawLightbox();
  }
  redrawAllCards();
}
document.getElementById('btnMask').onclick = () => { state.showMask = !state.showMask; syncToggleBtns(); };
document.getElementById('btnBbox').onclick = () => { state.showBbox = !state.showBbox; syncToggleBtns(); };
document.getElementById('btnCrop').onclick = () => { state.cropMode = !state.cropMode; syncToggleBtns(); };
document.getElementById('opacitySlider').oninput = (e) => {
  state.opacity = parseInt(e.target.value, 10) / 100;
  document.getElementById('opacityVal').textContent = e.target.value + '%';
  redrawAllCards();
  drawLightbox();
};

function changePage(delta) {
  const next = Math.max(1, Math.min(state.totalPages, state.page + delta));
  if (next !== state.page) {
    state.page = next;
    fetchPage();
    window.scrollTo({ top: 0, behavior: 'smooth' });
  }
}
document.getElementById('prevPageTop').onclick = () => changePage(-1);
document.getElementById('nextPageTop').onclick = () => changePage(1);
document.getElementById('prevPageBot').onclick = () => changePage(-1);
document.getElementById('nextPageBot').onclick = () => changePage(1);

// Lightbox controls
document.getElementById('lbClose').onclick = closeLightbox;
document.getElementById('lbPrev').onclick = () => stepLightbox(-1);
document.getElementById('lbNext').onclick = () => stepLightbox(1);
document.getElementById('lbToggleMask').onclick = () => { state.showMask = !state.showMask; syncToggleBtns(); };
document.getElementById('lbZoomFit').onclick = () => resetLbView(false);
document.getElementById('lbZoomMask').onclick = () => resetLbView(true);
document.getElementById('lbFlag').onclick = () => { if (state.lbIdx >= 0) toggleFlag(state.items[state.lbIdx], true); };
document.getElementById('lbReject').onclick = () => { if (state.lbIdx >= 0) toggleReject(state.items[state.lbIdx], true); };
document.getElementById('lbSwap').onclick = () => { if (state.lbIdx >= 0) swapClass(state.items[state.lbIdx]); };

// Lightbox pan & wheel zoom
const lbStage = document.getElementById('lbStage');
lbStage.addEventListener('wheel', (e) => {
  e.preventDefault();
  const rect = lbStage.getBoundingClientRect();
  const mx = e.clientX - rect.left;
  const my = e.clientY - rect.top;
  const factor = e.deltaY < 0 ? 1.18 : 1 / 1.18;
  const newZoom = Math.max(0.15, Math.min(12, state.lbZoom * factor));
  state.lbPanX = mx - (mx - state.lbPanX) * (newZoom / state.lbZoom);
  state.lbPanY = my - (my - state.lbPanY) * (newZoom / state.lbZoom);
  state.lbZoom = newZoom;
  drawLightbox();
}, { passive: false });

lbStage.addEventListener('mousedown', (e) => {
  state.lbDragging = true;
  lbStage.classList.add('dragging');
  state.lbDragStartX = e.clientX;
  state.lbDragStartY = e.clientY;
  state.lbPanStartX = state.lbPanX;
  state.lbPanStartY = state.lbPanY;
});
window.addEventListener('mousemove', (e) => {
  if (!state.lbDragging) return;
  state.lbPanX = state.lbPanStartX + (e.clientX - state.lbDragStartX);
  state.lbPanY = state.lbPanStartY + (e.clientY - state.lbDragStartY);
  drawLightbox();
});
window.addEventListener('mouseup', () => {
  state.lbDragging = false;
  lbStage.classList.remove('dragging');
});

window.addEventListener('resize', () => {
  redrawAllCards();
  if (state.lbIdx >= 0) drawLightbox();
});

// Keyboard shortcuts
window.addEventListener('keydown', (e) => {
  if (document.activeElement && ['INPUT', 'SELECT', 'TEXTAREA'].includes(document.activeElement.tagName)) return;
  const k = e.key.toLowerCase();
  if (state.lbIdx >= 0) {
    if (e.key === 'Escape') { closeLightbox(); return; }
    if (e.key === 'ArrowRight' || k === 'd') { e.preventDefault(); stepLightbox(1); return; }
    if (e.key === 'ArrowLeft' || k === 'a') { e.preventDefault(); stepLightbox(-1); return; }
    if (e.key === ' ') { e.preventDefault(); if (!state.lbPeekRaw) { state.lbPeekRaw = true; drawLightbox(); } return; }
    if (k === 'm') { state.showMask = !state.showMask; syncToggleBtns(); return; }
    if (k === 'b') { state.showBbox = !state.showBbox; syncToggleBtns(); return; }
    if (k === 'c') { resetLbView(true); return; }
    if (k === '0') { resetLbView(false); return; }
    if (k === 'f') { toggleFlag(state.items[state.lbIdx], true); return; }
    if (k === 'x' || e.key === 'Delete') { toggleReject(state.items[state.lbIdx], true); return; }
  } else {
    if (k === 'm') { state.showMask = !state.showMask; syncToggleBtns(); return; }
    if (k === 'b') { state.showBbox = !state.showBbox; syncToggleBtns(); return; }
    if (k === 'c') { state.cropMode = !state.cropMode; syncToggleBtns(); return; }
    if (e.key === '[') { changePage(-1); return; }
    if (e.key === ']') { changePage(1); return; }
  }
});
window.addEventListener('keyup', (e) => {
  if (e.key === ' ' && state.lbPeekRaw) {
    state.lbPeekRaw = false;
    drawLightbox();
  }
});

fetchPage();
</script>
</body>
</html>
"""


def make_handler(store: DatasetStore):
    class GalleryHandler(BaseHTTPRequestHandler):
        def log_message(self, fmt: str, *args: Any) -> None:
            pass  # keep terminal clean

        def _send_json(self, obj: Any, status: int = 200) -> None:
            raw = json.dumps(obj).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(raw)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(raw)

        def _read_json(self) -> dict[str, Any]:
            n = int(self.headers.get("Content-Length", "0"))
            raw = self.rfile.read(n) if n > 0 else b"{}"
            return json.loads(raw.decode("utf-8"))

        def do_GET(self) -> None:
            parsed = urlparse(self.path)
            path = parsed.path

            if path == "/" or path == "/index.html":
                raw = HTML_PAGE.encode("utf-8")
                self.send_response(HTTPStatus.OK)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)
                return

            if path == "/api/items":
                qs = parse_qs(parsed.query)
                split = qs.get("split", ["all"])[0]
                category = qs.get("category", ["all"])[0]
                cls_f = qs.get("cls", ["all"])[0]
                search = qs.get("search", [""])[0]
                page = int(qs.get("page", ["1"])[0])
                per_page = int(qs.get("per_page", ["36"])[0])
                self._send_json(store.query(split, category, cls_f, search, page, per_page))
                return

            if path.startswith("/img/"):
                parts = path.split("/", 4)
                if len(parts) != 5:
                    self.send_error(HTTPStatus.NOT_FOUND)
                    return
                _, _, mode, split, fname = parts
                fname = unquote(fname)
                rejected = mode == "rejected"
                img_path = store.resolve_image(split, rejected, fname)
                if not img_path:
                    self.send_error(HTTPStatus.NOT_FOUND)
                    return
                ctype, _ = mimetypes.guess_type(str(img_path))
                data = img_path.read_bytes()
                self.send_response(HTTPStatus.OK)
                self.send_header("Content-Type", ctype or "image/jpeg")
                self.send_header("Content-Length", str(len(data)))
                self.send_header("Cache-Control", "public, max-age=3600")
                self.end_headers()
                self.wfile.write(data)
                return

            self.send_error(HTTPStatus.NOT_FOUND)

        def do_POST(self) -> None:
            parsed = urlparse(self.path)
            path = parsed.path
            try:
                if path == "/api/rescan":
                    store.rescan()
                    self._send_json({"ok": True, "count": len(store.items)})
                    return

                body = self._read_json()
                split = body.get("split", "")
                stem = body.get("stem", "")

                if path == "/api/reject":
                    it = store.set_rejected(split, stem, True)
                    self._send_json(it)
                    return
                if path == "/api/restore":
                    it = store.set_rejected(split, stem, False)
                    self._send_json(it)
                    return
                if path == "/api/flag":
                    it = store.set_flagged(split, stem, bool(body.get("flagged", True)))
                    self._send_json(it)
                    return
                if path == "/api/swap_class":
                    it = store.swap_class(split, stem, body.get("poly_index"))
                    self._send_json(it)
                    return
            except FileNotFoundError as exc:
                self._send_json({"error": str(exc)}, status=404)
                return
            except Exception as exc:
                self._send_json({"error": str(exc)}, status=400)
                return

            self.send_error(HTTPStatus.NOT_FOUND)

    return GalleryHandler


def main() -> None:
    parser = argparse.ArgumentParser(description="Interactive YOLO-seg dataset & mask review gallery")
    parser.add_argument("--dataset", type=Path, default=DEFAULT_DATASET, help="Dataset root directory")
    parser.add_argument("--host", default="127.0.0.1", help="Bind host (default 127.0.0.1)")
    parser.add_argument("--port", type=int, default=8765, help="Bind port (default 8765)")
    args = parser.parse_args()

    if not args.dataset.is_dir():
        raise SystemExit(f"Dataset directory not found: {args.dataset}")

    store = DatasetStore(args.dataset)
    active = sum(1 for x in store.items if not x["rejected"])
    rejected = sum(1 for x in store.items if x["rejected"])
    print(f"[gallery] Indexed {active} active + {rejected} rejected images in {args.dataset}")
    print(f"[gallery] Open http://{args.host}:{args.port} in your browser")

    server = ThreadingHTTPServer((args.host, args.port), make_handler(store))
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\n[gallery] Shutting down.")
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
