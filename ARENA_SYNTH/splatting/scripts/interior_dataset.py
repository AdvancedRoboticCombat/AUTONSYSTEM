import json
import shutil
import sys
import time
from datetime import datetime
from pathlib import Path

import numpy as np

from nerfstudio.data.utils.colmap_parsing_utils import read_images_binary, read_points3D_binary
from nerfstudio.data.utils.dataparsers_utils import get_train_eval_split_fraction
from nerfstudio.process_data.colmap_utils import colmap_to_json

from process_video import PROCESSED, VIDEO, blur_scores, downscale, extract, pick_sharpest, probe, run_colmap

SOURCE = PROCESSED / "interior400"
DENSE = PROCESSED / "interior_dense"
# Frames 31-252 of interior400 are the walk inside the arena. The posed frames
# after them look up and out through the polycarbonate, are tied to the rest
# by 218 of 30,937 points, and carry most of the foreground junk (context.md,
# Run 3 plan).
INTERIOR = (31, 252)
# Run 1's, which is what fixed the held-out photos.
TRAIN_SPLIT = 0.9
# The denser set: the same stretch of video at five photos a second instead of
# two. It starts where interior400 does, so both count video frames from the
# same one.
DENSE_END = 232.0
DENSE_SPACING, DENSE_OVERSAMPLE = 3, 2


def number(name):
    return int(Path(name).stem.split("_")[1])


def splits():
    """interior400's metadata, with run 1's interior training and held-out photos."""
    meta = json.loads((SOURCE / "transforms.json").read_text())
    # The dataparser sorts frames by filename before splitting train/eval.
    paths = sorted(f["file_path"] for f in meta["frames"])
    held = [paths[i] for i in get_train_eval_split_fraction(paths, TRAIN_SPLIT)[1]]
    inside = [p for p in paths if INTERIOR[0] <= number(p) <= INTERIOR[1]]
    held = [p for p in held if p in inside]
    return meta, [p for p in inside if p not in held], held


def lists():
    """A second dataset file beside the original: same frames and poses, so
    the model keeps run 1's position and scale, with the photo lists pinned
    to the interior and the seed cloud cut to what the interior photos see."""
    meta, train, held = splits()
    model = SOURCE / "colmap" / "sparse" / "0"
    inside = {im.id for im in read_images_binary(model / "images.bin").values()
              if INTERIOR[0] <= number(im.name) <= INTERIOR[1]}
    points = list(read_points3D_binary(model / "points3D.bin").values())

    lines = (SOURCE / meta["ply_file_path"]).read_text().splitlines()
    start = lines.index("end_header") + 1
    rows = lines[start:]
    # sparse_pc.ply was written from points3D.bin in file order; the colours
    # are the check that the two still line up row for row.
    assert len(rows) == len(points)
    assert all(r.split()[3:] == [str(c) for c in p.rgb] for r, p in zip(rows, points))
    kept = [r for r, p in zip(rows, points) if inside.intersection(p.image_ids)]
    header = [f"element vertex {len(kept)}" if h.startswith("element vertex") else h for h in lines[:start]]
    (SOURCE / "sparse_pc_interior.ply").write_text("\n".join(header + kept) + "\n")

    (SOURCE / "transforms_interior.json").write_text(json.dumps(
        {**meta, "ply_file_path": "sparse_pc_interior.ply",
         "train_filenames": train, "val_filenames": held, "test_filenames": held}, indent=4))
    print(f"{SOURCE / 'transforms_interior.json'}: {len(meta['frames'])} frames listed, "
          f"{len(train)} training, {len(held)} held out")
    print(f"{SOURCE / 'sparse_pc_interior.ply'}: {len(kept)} of {len(rows)} seed points")


def pin(model, staged):
    """transforms.json for the denser set, its held-out photos pinned by name."""
    registered = colmap_to_json(model, DENSE)
    meta = json.loads((DENSE / "transforms.json").read_text())
    placed = sorted(f["file_path"] for f in meta["frames"])
    held = {s["file"] for s in staged if s["held_out"]}
    test = [p for p in placed if Path(p).name in held]
    meta["train_filenames"] = [p for p in placed if p not in test]
    meta["val_filenames"] = meta["test_filenames"] = test
    (DENSE / "transforms.json").write_text(json.dumps(meta, indent=4))
    print(f"{len(meta['train_filenames'])} training, {len(test)} of {len(held)} held-out photos placed")
    return registered


def dense():
    """The interior stretch again at five photos a second, with its own camera
    solve. Run 1's interior held-out photos are put in by file, so every run
    is scored on the same pictures."""
    began = time.time()
    run = json.loads((SOURCE / "run.json").read_text())
    start = run["segment_start"]
    nb_frames, fps = probe(VIDEO)

    # Where each interior400 photo sits in the video. Its selection is not
    # stored, so it is made again and checked against what run.json recorded.
    scores = blur_scores(VIDEO, start, run["segment_end"] - start, run["spacing"])
    keep = pick_sharpest(scores, run["oversample"])
    assert len(keep) == run["extracted"]
    assert round(float(np.median(scores[keep])), 2) == run["blur_median_kept"]
    assert round(float(scores[keep].min()), 2) == run["blur_min_kept"]
    at = {f"frame_{n:05d}.jpg": run["spacing"] * k for n, k in enumerate(keep, start=1)}

    _, train, held = splits()
    train_at = np.array([at[Path(p).name] for p in train])
    held_at = np.array([at[Path(p).name] for p in held])
    # The test must not get easier: no new training photo sits closer to a
    # held-out photo than that photo's nearest training neighbour does now.
    clear = np.abs(held_at[:, None] - train_at[None, :]).min(axis=1)

    scores = blur_scores(VIDEO, start, DENSE_END - start, DENSE_SPACING)
    picked = pick_sharpest(scores, DENSE_OVERSAMPLE)
    keep = [k for k in picked
            if (np.abs(DENSE_SPACING * k - held_at) >= clear).all()]
    print(f"scored {len(scores)} candidates, picked {len(picked)}, "
          f"dropped {len(picked) - len(keep)} too close to a held-out photo", flush=True)

    if DENSE.exists():
        shutil.rmtree(DENSE)
    image_dir = DENSE / "images"
    written = extract(VIDEO, start, DENSE_END - start, DENSE_SPACING, keep, image_dir)
    # Held-out photos go in as the very files runs 1 and 2 were scored on, in
    # their place in the walk: the sequential matcher pairs neighbours by name.
    photos = [(DENSE_SPACING * k, path, None) for k, path in zip(keep, written)]
    photos += [(int(a), SOURCE / p, Path(p).name) for a, p in zip(held_at, held)]
    photos.sort(key=lambda photo: photo[0])
    staged = []
    for n, (offset, path, held_name) in enumerate(photos, start=1):
        tmp = image_dir / f"staged_{n:05d}.jpg"
        shutil.copy(path, tmp) if held_name else path.rename(tmp)
        staged.append({"file": f"frame_{n:05d}.jpg", "video_frame": round(start * fps) + offset,
                       "held_out": held_name})
    for photo in staged:
        (image_dir / photo["file"].replace("frame", "staged")).rename(image_dir / photo["file"])
    print(f"{len(staged)} photos -> {image_dir}", flush=True)
    downscale(image_dir, 3)

    model = run_colmap(image_dir, DENSE / "colmap", "sequential", None)
    registered = pin(model, staged) if (model / "cameras.bin").exists() else 0

    (DENSE / "run.json").write_text(json.dumps({
        "seconds": round(time.time() - began, 1),
        "finished": datetime.now().isoformat(timespec="seconds"),
        "video": str(VIDEO), "segment_start": start, "segment_end": DENSE_END,
        "matcher": "sequential", "source_frames": nb_frames,
        "spacing": DENSE_SPACING, "oversample": DENSE_OVERSAMPLE,
        "extracted": len(staged), "registered": registered,
        "held_out_from": str(SOURCE), "photos": staged,
    }, indent=2) + "\n")
    print(f"\nregistered {registered}/{len(staged)} in {(time.time() - began) / 60:.1f} min -> {DENSE}")


if __name__ == "__main__":
    if len(sys.argv) != 2 or sys.argv[1] not in ("lists", "dense"):
        print("usage: python scripts/interior_dataset.py lists|dense")
        sys.exit(2)
    {"lists": lists, "dense": dense}[sys.argv[1]]()
