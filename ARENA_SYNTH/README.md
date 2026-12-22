# ARENA_SYNTH: synthetic arena data

Two pipelines that make data about the BattleBox, separate from the robot code.

| Folder | What it does | Details |
|---|---|---|
| `augment/` | Puts robots cut from fight clips (and two meshes) onto coloured empty-arena plates, giving labelled images for the detector | [`augment/mds/AGENTS.md`](augment/mds/AGENTS.md) |
| `splatting/` | 3D Gaussian splat of the arena from phone footage: COLMAP locally, nerfstudio training on USC CARC | [`splatting/mds/AGENTS.md`](splatting/mds/AGENTS.md) |
| `vision/detect/blobs.py` | The arena-mask helper `augment/` imports. Other `vision/` code the notes mention stayed in `arc` | |

**Run every command from this folder.** Each pipeline has its own environment
(`augment/.venv`, `splatting/.venv`, and `augment/mlx/.venv` for the image model
on a Mac); setup is in the two `AGENTS.md` files. Never install them into the
repo-root `.venv`, which is the robot's ROS and dashboard environment.

## Class ids

`0 robot`, `1 nemesis`, the same as `VISION/`. The original project used
`0 nemesis`, `1 non-nemesis`, so **label files produced there mark opponents as
`1` and must be remapped to `0`** (`augment/scripts/pack_for_drive.py` does it).
These are boxes. `VISION/` trains segmentation outlines, so do not extract them
into `VISION/dataset/`.

## Data on Google Drive

No data is in git. All six bundles are on Google Drive at the top level of
`USC ARC Master Folder/auton data`, not in an `arena_synth/` subfolder. Do not
put it in `vision_training_datasets/`: that folder's README says to extract every
zip into `VISION/dataset/`, which these box labels would break. Members with view
access only cannot upload; it takes edit rights.

Build one zip at a time from an `arc` checkout, upload it, delete it:

```bash
python3 augment/scripts/pack_for_drive.py splat_reports --src /path/to/arc --out ~/Desktop/arena_synth_upload
```

That command was run from the `arc` checkout at `~/Projects/arc`. That checkout
has since been removed from this Mac (moved to the Trash), so running it again
needs an `arc` checkout with the data restored.

To use a bundle, unzip it into this folder. All six are on Drive:

| Bundle | Contents | Zip size |
|---|---|---|
| `splat_reports` | Graded results and configs for splat runs 1, 2a, 2b | 24 MB |
| `augment_assets` | Coloured cut-outs, coloured plates, Nemesis and Gigabyte meshes | 146 MB |
| `splat_datasets` | Posed COLMAP datasets `interior400` and `interior_dense` | 277 MB |
| `augment_real` | Empty-arena plates, 170 checked real frames, SAM masks, combat tracks. `proposals/` are unreviewed boxes: do not train on them | 610 MB |
| `augment_run1` | 3,000 generated images with grey copies, report verdict GO | 2.7 GB |
| `augment_combat1` | 3,000 combat images with grey copies, report verdict GO | 2.8 GB |

About 6.5 GB in all. Check `augment_real` for overlap with the TV-footage frames
in `01_base_train_valid_test.zip` before training on both.

**Optional, not packed by the script:** the held-out eval renders under
`splatting/out/` (about 200 MB), the old one-class detector
`augment/data/detector/finetune_color.pt` (5 MB), and `augment/data/refs/`
(third-party broadcast screenshots, keep internal). **Do not send:** trial runs
(`augment/out/` other than `run1` and `combat1`), virtual environments, the SAM
weights and logs.

**Still to be rescued, from where they live:**

- Splat `.ply` exports, checkpoints and training logs: CARC,
  `/home1/illyhoan/arc/splatting/out/`.
- `video_inside_battlebox.mp4` (the splat source footage, about 953 MB) and
  `fight1..5.avi`: not on the Mac this was ported from. The code expects the
  first in `splatting/data/`, `fight2..5` in `vision/data/Real Fights/`, and
  `fight1` in `~/Projects/nemesis-tracking/data/`. Both `video_inside_battlebox.mp4`
  and `fight-footage.zip` are on Drive at the top level of `auton data`; the zip's
  contents have not been checked against `fight1..5.avi`.

## Where it came from

Copied on 2026-12-14 from `illydh/usc-arc-auton-vision` (`arc`), commit
`1060d05`, plus work not yet committed there: `augment/mds/{carc,context}.md`,
`splatting/scripts/{process_video,splat_report,interior_dataset}.py` and
`splatting/scripts/carc/{train.job,submit_run3.sh}`. History stays in `arc`.
Its `vision/` pipeline was not ported (`VISION/` here grew from it):
`vision/detect/blobs.py` is cut down to `arena_mask`, the one function used.
Three unused variables in the scripts were also removed.

The CARC scripts still use the `arc` checkout at `/home1/illyhoan/arc`, so
changes made here do not reach CARC jobs yet.

## What was checked (2026-12-14, Apple Silicon Mac, using `arc`'s environments)

| Stage | Result |
|---|---|
| Copy | All 36 files byte-identical to `arc` before the edits for this repo |
| `process_video.py`, `sfm_report.py` | 50-frame clip of real arena stills: 50/50 placed, 0.91 px error, verdict GO |
| `interior_dataset.py lists` | Output byte-identical to `arc`'s |
| `splat_report.py` | Held-out scores equal `arc`'s saved run2a report (stand-in splat and training log) |
| `splat_clean.py` | Runs on the stand-in splat |
| `extract.py --review` | 170 label and 1,858 proposal files equal `arc`'s apart from class `1` becoming `0` |
| `colorize.py plate` | Same plate as `arc`'s, from a saved model picture |
| `combat.py review`, `augment_report.py gate` | Run |
| `compose.py`, `augment_report.py` | Both kinds of run: verdict GO, class `0` only |
| `pack_for_drive.py` | All six bundles build and pass a zip integrity check |

**Not checked:** outlining and combat tracking (no fight videos);
`interior_dataset.py dense` (no arena video); colouring cut-outs, poses and new
robots, or any image-model run (model environment not built here); training,
export and evaluation on CARC (CUDA; the scripts were only syntax-checked); a
real `.ply` through the grading scripts; building this folder's own environments.

## Not done yet

- Turning the boxes into segmentation outlines, so the images can train `VISION/`.
- Testing whether the generated images improve detection on real frames.
- Moving the CARC jobs to this repo.
