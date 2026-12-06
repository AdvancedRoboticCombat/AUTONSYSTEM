#!/usr/bin/env bash
# Push tuned settings (2448x1258, binning 1x1, Exposure=7048, Gain=12.9, Gamma=0.55,
# max throughput, FPS = max_achievable - 5) directly to the FLIR GigE camera AND
# save permanently into on-camera UserSet1 flash (UserSetDefault=UserSet1).
#
# NOTE: Close camera_setup.py / dashboard first so GigE control isn't locked!
set -euo pipefail
source "$(dirname -- "${BASH_SOURCE[0]}")/_common.sh"

IP="${1:-}"
if [[ -z "$IP" ]]; then
  IP=$(arv-tool-0.8 2>/dev/null | grep -oE '([0-9]{1,3}\.){3}[0-9]{1,3}' | head -n 1 || true)
fi
[[ -n "$IP" ]] || die "No GigE camera detected via arv-tool-0.8."

echo "Configuring FLIR camera at $IP (close dashboard/camera_setup first if access-denied)..."

# 1. Set geometry, binning, exposure, gain, gamma, max throughput, and temporarily disable FPS cap to read max achievable FPS
arv-tool-0.8 --address "$IP" control \
  PixelFormat=BayerRG8 \
  ExposureAuto=Off GainAuto=Off \
  BinningHorizontal=1 BinningVertical=1 \
  OffsetX=0 OffsetY=0 Width=2448 Height=1258 \
  ExposureTime=7048 Gain=12.9 \
  GammaEnable=1 Gamma=0.55 \
  DeviceLinkThroughputLimit=312500151 \
  AcquisitionFrameRateEnable=0

MAX_FPS=$(arv-tool-0.8 --address "$IP" control AcquisitionResultingFrameRate | awk -F'=' '{print $2}' | awk '{print $1}')
TARGET_FPS=$(python -c "mx=float('${MAX_FPS}'); print(f'{max(10.0, mx - 5.0):.2f}')")
echo "Max achievable FPS at 2448x1258 max throughput: ${MAX_FPS} Hz -> setting target FPS = ${TARGET_FPS} Hz (max - 5)"

arv-tool-0.8 --address "$IP" control \
  AcquisitionFrameRateEnable=1 \
  AcquisitionFrameRate="$TARGET_FPS"

# 2. Save permanently into on-camera non-volatile UserSet1 flash and set as power-on default
arv-tool-0.8 --address "$IP" control UserSetSelector=UserSet1
arv-tool-0.8 --address "$IP" control UserSetSave
arv-tool-0.8 --address "$IP" control UserSetDefault=UserSet1

# 3. Sync camera_settings.json to the exact applied FPS
python - "$ROOT/nemesis_dashboard/camera_settings.json" "$IP" "$TARGET_FPS" <<'PY'
import json, sys
from pathlib import Path
p = Path(sys.argv[1])
data = json.loads(p.read_text(encoding="utf-8")) if p.is_file() else {}
data.update({
    "CameraIP": sys.argv[2],
    "Orientation": "Rotate 180",
    "AcquisitionFrameRate": round(float(sys.argv[3]), 2),
    "ExposureTime": 7048.0,
    "Gain": 12.9,
    "Gamma": 0.55,
    "BinningHorizontal": 1,
    "BinningVertical": 1,
    "Width": 2448,
    "Height": 1258,
    "OffsetX": 0,
    "OffsetY": 0,
    "DeviceLinkThroughputLimit": 312500151,
    "PixelFormat": "BayerRG8",
})
p.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
print("Updated", p)
PY

echo "DONE: Saved permanently to FLIR UserSet1 (power-on default) + camera_settings.json!"
arv-tool-0.8 --address "$IP" control Width Height BinningHorizontal BinningVertical ExposureTime Gain Gamma DeviceLinkThroughputLimit AcquisitionFrameRate AcquisitionResultingFrameRate UserSetDefault
