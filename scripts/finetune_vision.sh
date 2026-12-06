#!/usr/bin/env bash
# One-command wrapper to fine-tune the best vision model (all_fixes_1280.pt) on
# newly recorded BattleBox video of Nemesis driving alone.
#
# Usage:
#   scripts/finetune_vision.sh --preview                   # auto-pick latest recording, build dataset + preview.jpg only
#   scripts/finetune_vision.sh --train                     # train on the already-built dataset for the latest recording
#   scripts/finetune_vision.sh --train --install           # train, then back up & update nemesis_dashboard/YOLO_models/all_fixes_1280.pt
#   scripts/finetune_vision.sh --install                   # build + train + install in one shot (latest recording)
#   scripts/finetune_vision.sh <video.mp4 | run_dir> ...   # use a specific video or recording folder
#
# Any extra flags (--start, --end, --every, --epochs, --fakes, --replay, --orient, --motion)
# are forwarded directly to ZACVISIONQUEST/USETHISFORFINETUNE.py.
source "$(dirname -- "${BASH_SOURCE[0]}")/_common.sh"

VIDEO=""
INSTALL=0
EXTRA_ARGS=()

while [[ $# -gt 0 ]]; do
    case "$1" in
        --preview)   EXTRA_ARGS+=(--build-only) ;;
        --train)     EXTRA_ARGS+=(--skip-build) ;;
        --install)   INSTALL=1 ;;
        -h|--help)   sed -n '2,13p' "${BASH_SOURCE[0]}" | sed 's/^# \{0,1\}//'; exit 0 ;;
        --*)         EXTRA_ARGS+=("$1")
                     if [[ $# -ge 2 && $2 != --* ]]; then EXTRA_ARGS+=("$2"); shift; fi ;;
        *)           if [[ -z $VIDEO ]]; then VIDEO="$1"; else EXTRA_ARGS+=("$1"); fi ;;
    esac
    shift
done

# Auto-pick the newest non-empty video.mp4 from dashboard recordings or SIM2REAL runs
if [[ -z $VIDEO ]]; then
    VIDEO=$(find \
        "$ROOT/nemesis_dashboard/saved_camera_recordings" \
        "$ROOT/SIM2REAL/runs" \
        -type f -name "*.mp4" -size +1M -printf '%T@ %p\n' 2>/dev/null \
        | sort -rn | head -n 1 | cut -d' ' -f2- || true)
    [[ -n $VIDEO ]] || die "No recorded video found in saved_camera_recordings/ or SIM2REAL/runs/. Pass a video path."
    echo ">>> Auto-selected latest recording: $VIDEO"
elif [[ -d $VIDEO ]]; then
    [[ -f "$VIDEO/video.mp4" ]] || die "No video.mp4 inside directory: $VIDEO"
    VIDEO="$VIDEO/video.mp4"
fi

VIDEO=$(realpath -- "$VIDEO")
[[ -f $VIDEO ]] || die "Video not found: $VIDEO"

STEM=$(basename -- "$VIDEO" .mp4)
if [[ $STEM == "video" ]]; then
    RUN_NAME=$(basename -- "$(dirname -- "$VIDEO")")
else
    RUN_NAME="$STEM"
fi

echo ">>> Fine-tuning run: $RUN_NAME"
echo ">>> Source video:    $VIDEO"

python "$ROOT/ZACVISIONQUEST/USETHISFORFINETUNE.py" "$VIDEO" --name "$RUN_NAME" "${EXTRA_ARGS[@]}"

PREVIEW="$ROOT/ZACVISIONQUEST/dataset/finetune_${RUN_NAME}/preview.jpg"
BEST_PT="$ROOT/ZACVISIONQUEST/runs/finetune/${RUN_NAME}/weights/best.pt"

if [[ -f $PREVIEW ]]; then
    echo ">>> Check auto-labels (red = Nemesis, green = robot): $PREVIEW"
fi

if [[ $INSTALL == 1 ]]; then
    [[ -f $BEST_PT ]] || die "No trained weights found at $BEST_PT (did you pass --preview?)"
    TARGET="$ROOT/nemesis_dashboard/YOLO_models/all_fixes_1280.pt"
    BACKUP="$ROOT/nemesis_dashboard/YOLO_models/all_fixes_1280_backup_$(date +%Y%m%d_%H%M%S).pt"
    if [[ -f $TARGET ]]; then
        cp "$TARGET" "$BACKUP"
        echo ">>> Backed up previous dashboard model to $BACKUP"
    fi
    cp "$BEST_PT" "$TARGET"
    echo ">>> Installed fine-tuned model into $TARGET"
fi
