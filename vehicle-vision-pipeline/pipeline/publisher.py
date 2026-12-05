"""Ships metrics (JSON) and annotated frames (JPEG) from the pipeline to the dashboard.

Runs in background threads so a slow or unreachable dashboard can never stall the
GStreamer streaming thread. Only the *latest* frame is kept (older ones are dropped).
"""
from __future__ import annotations

import logging
import threading
import time
from typing import Optional

import requests

from .analytics import TrafficAnalytics

log = logging.getLogger(__name__)


class DashboardPublisher:
    def __init__(self, base_url: str, analytics: TrafficAnalytics, interval: float = 0.5) -> None:
        self.base_url = base_url.rstrip("/")
        self.analytics = analytics
        self.interval = interval
        self._stop = threading.Event()
        self._frame_ready = threading.Event()
        self._frame: Optional[bytes] = None
        self._frame_lock = threading.Lock()
        self._last_warn = 0.0
        self._threads = [
            threading.Thread(target=self._metrics_loop, name="metrics-publisher", daemon=True),
            threading.Thread(target=self._frame_loop, name="frame-publisher", daemon=True),
        ]

    def start(self) -> None:
        for t in self._threads:
            t.start()
        log.info("Publishing to dashboard at %s", self.base_url)

    def stop(self) -> None:
        self._stop.set()
        self._frame_ready.set()

    def push_frame(self, jpeg: bytes) -> None:
        with self._frame_lock:
            self._frame = jpeg
        self._frame_ready.set()

    # ------------------------------------------------------------------ workers
    def _warn(self, exc: Exception) -> None:
        if time.time() - self._last_warn > 10:        # rate-limit log noise
            self._last_warn = time.time()
            log.warning("Dashboard not reachable (%s). Pipeline keeps running.", exc)

    def _metrics_loop(self) -> None:
        session = requests.Session()
        while not self._stop.wait(self.interval):
            try:
                session.post(f"{self.base_url}/api/metrics", json=self.analytics.snapshot(), timeout=2)
            except requests.RequestException as exc:
                self._warn(exc)

    def _frame_loop(self) -> None:
        session = requests.Session()
        while not self._stop.is_set():
            self._frame_ready.wait()
            self._frame_ready.clear()
            with self._frame_lock:
                frame = self._frame
            if not frame:
                continue
            try:
                session.post(f"{self.base_url}/api/frame", data=frame,
                             headers={"Content-Type": "image/jpeg"}, timeout=2)
            except requests.RequestException as exc:
                self._warn(exc)
