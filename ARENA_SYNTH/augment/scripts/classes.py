# The detector's class ids, written into every label file. The order matches
# `names` in VISION/'s data.yaml (0 robot, 1 nemesis). It was the other way
# round in `arc`; changed when this code was ported (2026-12-14). If it ever
# changes, change it here and re-run `extract.py <clip> --review` and
# `compose.py`.
NON_NEMESIS, NEMESIS = 0, 1
NAMES = {NON_NEMESIS: "robot", NEMESIS: "nemesis"}
