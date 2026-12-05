"""Traffic analytics: live counts, unique-vehicle counting, line crossing, FPS.

This module is deliberately free of any GStreamer / DeepStream imports so it can
be unit-tested on a laptop without a GPU (see tests/test_analytics.py).

Terminology
-----------
track_id      Stable ID assigned to an object by the DeepStream tracker (nvtracker).
unique count  Number of distinct track IDs seen so far (a vehicle is counted once,
              no matter how many frames it stays in view).
line crossing A vehicle is counted when the bottom-centre of its bounding box moves
              from one side of the virtual counting line to the other.
              "in"  = crossing from the negative to the positive side of the line
                      (for a left->right line that is top -> bottom of the image).
              "out" = the opposite direction.
"""
from __future__ import annotations

import threading
import time
from collections import Counter, deque
from dataclasses import dataclass
from typing import Deque, Dict, Iterable, List, Optional, Sequence, Tuple

# Ignore bbox jitter closer than this many pixels to the line (hysteresis).
LINE_DEADBAND_PX = 3.0


@dataclass
class DetectedObject:
    """One tracked detection, already extracted from DeepStream metadata."""

    track_id: int
    label: str                                   # primary detector class, e.g. "Car"
    bbox: Tuple[float, float, float, float]      # left, top, width, height (pixels)
    vehicle_type: Optional[str] = None           # secondary classifier, e.g. "sedan"


class TrafficAnalytics:
    def __init__(
        self,
        count_labels: Iterable[str],
        line_start: Sequence[float],
        line_end: Sequence[float],
        frame_w: int,
        frame_h: int,
        history_seconds: int = 120,
        max_events: int = 20,
    ) -> None:
        self._lock = threading.Lock()
        self.count_labels = {l.lower() for l in count_labels}
        self.frame_w, self.frame_h = frame_w, frame_h
        self.line_norm = (list(line_start), list(line_end))
        self.line = (
            (line_start[0] * frame_w, line_start[1] * frame_h),
            (line_end[0] * frame_w, line_end[1] * frame_h),
        )
        dx = self.line[1][0] - self.line[0][0]
        dy = self.line[1][1] - self.line[0][1]
        self._line_len = (dx * dx + dy * dy) ** 0.5 or 1.0

        self.started = time.time()
        self.frame_count = 0
        self._frame_times: Deque[float] = deque(maxlen=60)

        self.current: Counter = Counter()             # objects in the current frame
        self.unique: Dict[int, str] = {}              # track_id -> class label
        self.track_type: Dict[int, str] = {}          # track_id -> vehicle type
        self.cross = {"in": Counter(), "out": Counter()}
        self.events: Deque[dict] = deque(maxlen=max_events)
        self.history: Deque[dict] = deque(maxlen=history_seconds)

        self._prev_side: Dict[int, float] = {}
        self._last_seen: Dict[int, int] = {}
        self._last_history = 0.0

    # ------------------------------------------------------------------ geometry
    def _signed_distance(self, p: Tuple[float, float]) -> float:
        (x1, y1), (x2, y2) = self.line
        return ((x2 - x1) * (p[1] - y1) - (y2 - y1) * (p[0] - x1)) / self._line_len

    def _within_segment(self, p: Tuple[float, float]) -> bool:
        (x1, y1), (x2, y2) = self.line
        dx, dy = x2 - x1, y2 - y1
        t = ((p[0] - x1) * dx + (p[1] - y1) * dy) / (self._line_len ** 2)
        return 0.0 <= t <= 1.0

    def _check_crossing(self, obj: DetectedObject, now: float) -> None:
        left, top, w, h = obj.bbox
        point = (left + w / 2.0, top + h)             # bottom-centre ~ where the car touches the road
        dist = self._signed_distance(point)
        if abs(dist) < LINE_DEADBAND_PX:
            return                                    # too close to the line to decide a side
        prev = self._prev_side.get(obj.track_id)
        self._prev_side[obj.track_id] = dist
        if prev is None or prev * dist > 0 or not self._within_segment(point):
            return
        direction = "in" if prev < 0 < dist else "out"
        self.cross[direction][obj.label] += 1
        self.events.appendleft({
            "time": time.strftime("%H:%M:%S", time.localtime(now)),
            "track_id": obj.track_id,
            "label": obj.label,
            "type": obj.vehicle_type or self.track_type.get(obj.track_id),
            "direction": direction,
        })

    # ------------------------------------------------------------------ updates
    def process_frame(self, objects: List[DetectedObject]) -> Tuple[int, int, int, int]:
        """Update all statistics with one frame of detections.

        Returns a small tuple used for the on-screen overlay:
        (vehicles_in_view, crossed_in, crossed_out, unique_total).
        """
        now = time.time()
        with self._lock:
            self.frame_count += 1
            self._frame_times.append(now)
            current: Counter = Counter()
            for obj in objects:
                if obj.label.lower() not in self.count_labels:
                    continue
                current[obj.label] += 1
                self.unique.setdefault(obj.track_id, obj.label)
                if obj.vehicle_type:
                    self.track_type[obj.track_id] = obj.vehicle_type
                self._last_seen[obj.track_id] = self.frame_count
                self._check_crossing(obj, now)
            self.current = current

            if now - self._last_history >= 1.0:       # one history sample per second
                self._last_history = now
                self.history.append({
                    "t": round(now - self.started, 1),
                    "vehicles": sum(current.values()),
                    "fps": round(self._fps_locked(), 1),
                })
            if self.frame_count % 300 == 0:
                self._prune_locked()

            return (
                sum(current.values()),
                sum(self.cross["in"].values()),
                sum(self.cross["out"].values()),
                len(self.unique),
            )

    def _prune_locked(self, max_age_frames: int = 600) -> None:
        """Forget geometry state of tracks that have left the scene."""
        stale = [t for t, f in self._last_seen.items() if self.frame_count - f > max_age_frames]
        for t in stale:
            self._last_seen.pop(t, None)
            self._prev_side.pop(t, None)

    def _fps_locked(self) -> float:
        if len(self._frame_times) < 2:
            return 0.0
        span = self._frame_times[-1] - self._frame_times[0]
        return (len(self._frame_times) - 1) / span if span > 0 else 0.0

    # ------------------------------------------------------------------ output
    def snapshot(self) -> dict:
        """JSON-serialisable view of everything the dashboard needs."""
        with self._lock:
            by_class = Counter(self.unique.values())
            by_type = Counter(self.track_type[t] for t in self.unique if t in self.track_type)
            return {
                "timestamp": time.time(),
                "uptime_sec": round(time.time() - self.started, 1),
                "frame_count": self.frame_count,
                "fps": round(self._fps_locked(), 1),
                "current": {"total": sum(self.current.values()), "by_class": dict(self.current)},
                "unique": {
                    "total": len(self.unique),
                    "by_class": dict(by_class),
                    "by_type": dict(by_type),
                },
                "line": {
                    "start": self.line_norm[0],
                    "end": self.line_norm[1],
                    "in": {"total": sum(self.cross["in"].values()), "by_class": dict(self.cross["in"])},
                    "out": {"total": sum(self.cross["out"].values()), "by_class": dict(self.cross["out"])},
                },
                "history": list(self.history),
                "events": list(self.events),
            }
