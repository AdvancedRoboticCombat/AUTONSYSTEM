"""What the threads share: the latest camera frame and the numbers on the page."""

from __future__ import annotations

import json
import threading
from typing import Optional, Tuple

import numpy as np


class FrameStore:
    """The newest frame. Readers sleep until a newer one arrives instead of polling."""

    def __init__(self):
        self._changed = threading.Condition()
        self._frame: Optional[np.ndarray] = None
        self._ts = 0.0
        self._seq = 0

    def put(self, frame: np.ndarray, ts: float):
        with self._changed:
            self._frame = frame
            self._ts = ts
            self._seq += 1
            self._changed.notify_all()

    def get(self) -> Tuple[Optional[np.ndarray], float, int]:
        with self._changed:
            return self._frame, self._ts, self._seq

    def age(self, now: float) -> Optional[float]:
        """Seconds since the newest frame was grabbed (None: there is none yet)."""
        with self._changed:
            return None if self._frame is None else now - self._ts

    def wait_newer(self, seq: int, timeout: float) -> Tuple[Optional[np.ndarray], float, int]:
        """The frame after number seq, as soon as it exists. (None, 0.0, seq) if
        none came within timeout seconds."""
        with self._changed:
            if self._seq == seq:
                self._changed.wait(timeout)
            if self._seq == seq or self._frame is None:
                return None, 0.0, seq
            return self._frame, self._ts, self._seq


class DashboardState:
    """The numbers the page shows (the shape is src/types/dashboard.ts). Any
    thread may update them; the web server sends them on when something changed.
    None means "not known": the page shows a dash.

    The sections after "vision" are filled by Dashboard.refresh() from
    derived.py before the first page can connect."""

    def __init__(self, override: bool):
        self._lock = threading.Lock()
        self._dirty = True
        self._data = {
            # True = manual (driver) control, False = autonomous. Mirrors /nemesis/override.
            "override": override,
            "vision": {"fps": None, "captureFps": None, "latencyMs": None, "inferMs": None,
                       "nemConfidence": 0, "oppConfidence": 0},
        }

    def update(self, *path: str, **values):
        """update("vision", fps=60.0) sets fields of one section;
        update(override=True) sets top-level ones."""
        with self._lock:
            section = self._data
            for key in path:
                section = section[key]
            for key, value in values.items():
                if key not in section or section[key] != value:
                    section[key] = value
                    self._dirty = True

    def vision(self, key: str):
        with self._lock:
            return self._data["vision"][key]

    def capture_fps(self) -> float:
        return self.vision("captureFps") or 0.0

    def to_json(self) -> str:
        """The whole state, as the message the page expects."""
        with self._lock:
            return json.dumps({"type": "state", "data": self._data}, allow_nan=False)

    def changed_json(self) -> Optional[str]:
        """to_json(), or None when nothing changed since the last call of this."""
        with self._lock:
            if not self._dirty:
                return None
            self._dirty = False
            return json.dumps({"type": "state", "data": self._data}, allow_nan=False)
