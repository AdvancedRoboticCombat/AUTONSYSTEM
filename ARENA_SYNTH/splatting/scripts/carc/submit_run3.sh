#!/usr/bin/env bash
# The one command for run 3 of the arena splat. From a CARC terminal, any cwd:
#   cd /home1/illyhoan/arc && git pull && bash splatting/scripts/carc/submit_run3.sh
# Submits four parallel jobs. Each trains, exports splat.ply and scores the
# held-out views, at half size (1280x720), 30,000 steps.
# Runs 1 and 2 showed that neither training settings nor full-size photos fix
# the two faults (see mds/context.md). Run 3 changes the photos instead:
#   run3a  interior photos only, run 1's settings: does leaving out the photos
#          taken up and out through the walls help by itself
#   run3b  3a + scale regularization, the one run 2 setting with a clear gain
#   run3c  3b + camera pose refinement and the bilateral grid: are those two
#          worth their side effects once the late photos are gone
#   run3d  the same stretch of video at five photos a second instead of two,
#          3b's settings: does using more of the video help
# Every run is scored on the same 22 held-out photos.
# color-corrected-metrics is left off on purpose: it ran on every training
# step and made run 2 seventeen times slower, and splat_report.py computes
# the same score from the saved pairs.
# Two inputs are git-ignored and have to be copied up first (mds/carc.md):
#   data/processed/interior400/transforms_interior.json and sparse_pc_interior.ply
#   data/processed/interior_dense/  (transforms.json, sparse_pc.ply, images_2/)
# Safe to run again: a run whose folder already exists is not resubmitted.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")"

DATA="/home1/illyhoan/arc/splatting/data/processed"
OUT="/home1/illyhoan/arc/splatting/out"
# train.job asks for 12 hours, which run 2b needed. These take minutes.
LIMIT="--time=02:00:00"

SCALE="--pipeline.model.use-scale-regularization True"
REFINE="--pipeline.model.camera-optimizer.mode SO3xR3 --pipeline.model.use-bilateral-grid True"

# Count the half-size frames a dataset file names that are missing on disk.
missing_frames() {
  local folder="$1" file="$2" missing=0 frame
  while read -r frame; do
    [ -f "$folder/images_2/$(basename "$frame")" ] || missing=$((missing + 1))
  done < <(grep -o '"images/[^"]*"' "$folder/$file" | tr -d '"' | sort -u)
  echo "$missing"
}

submit() {
  local label="$1" run="$2" transforms="$3" extra="$4"
  if [ -e "$OUT/$run/splatfacto/$label" ]; then
    echo "$label not submitted: $OUT/$run/splatfacto/$label already exists"
    return
  fi
  # EXTRA and TRANSFORMS travel in the environment: an empty value or one with
  # spaces does not survive inside --export.
  EXTRA="$extra" TRANSFORMS="$transforms" sbatch $LIMIT --job-name="$label" \
    --export=ALL,RUN="$run",LABEL="$label" train.job
}

INTERIOR="$DATA/interior400"
if [ ! -f "$INTERIOR/transforms_interior.json" ] || [ ! -f "$INTERIOR/sparse_pc_interior.ply" ]; then
  echo "run3a, run3b, run3c not submitted: copy transforms_interior.json and sparse_pc_interior.ply into $INTERIOR first" >&2
else
  submit run3a interior400 transforms_interior.json ""
  submit run3b interior400 transforms_interior.json "$SCALE"
  submit run3c interior400 transforms_interior.json "$SCALE $REFINE"
fi

# The denser set is uploaded with its half-size photos only, so the size is
# named here instead of being worked out from a full-size photo.
DENSE="$DATA/interior_dense"
if [ ! -f "$DENSE/transforms.json" ] || [ ! -f "$DENSE/sparse_pc.ply" ]; then
  echo "run3d not submitted: no dataset at $DENSE (copy interior_dense up first)" >&2
elif [ "$(missing_frames "$DENSE" transforms.json)" -ne 0 ]; then
  echo "run3d not submitted: $(missing_frames "$DENSE" transforms.json) half-size photos missing under $DENSE/images_2" >&2
else
  submit run3d interior_dense "" "$SCALE nerfstudio-data --downscale-factor 2"
fi
