#!/usr/bin/env bash
# Interactive zoomable floor-square clicker & homography comparator/refitter.
#
#   scripts/real_click.sh                         # default crisp Dec 4 BattleBox frame
#   scripts/real_click.sh --live                  # grab live frame from GigE camera
#   scripts/real_click.sh --video VIDEO.mp4 --sec 5
#   scripts/real_click.sh --image FRAME.jpg
#   scripts/real_click.sh --self-test             # headless optimizer check
source "$(dirname -- "${BASH_SOURCE[0]}")/_common.sh"
exec python "$ROOT/scripts/tools/real_click_homography.py" "$@"
