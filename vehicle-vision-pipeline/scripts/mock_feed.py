#!/usr/bin/env python3
"""Send synthetic metrics to the dashboard so the UI can be developed / demoed
without a GPU or DeepStream.   python3 scripts/mock_feed.py [http://127.0.0.1:8000]"""
import random
import sys
import time
from collections import Counter

import requests

URL = (sys.argv[1] if len(sys.argv) > 1 else "http://127.0.0.1:8000").rstrip("/")
TYPES = ["sedan", "suv", "truck", "coupe", "van", "largevehicle"]
start, unique, types, cin, cout = time.time(), 0, Counter(), 0, 0
history, events = [], []

while True:
    now = time.time()
    in_view = max(0, int(random.gauss(6, 2)))
    if random.random() < 0.35:
        unique += 1
        t = random.choice(TYPES)
        types[t] += 1
        direction = random.choice(["in", "out"])
        cin += direction == "in"
        cout += direction == "out"
        events.insert(0, {"time": time.strftime("%H:%M:%S"), "track_id": unique,
                          "label": "Car", "type": t, "direction": direction})
        events = events[:20]
    fps = round(random.uniform(28, 30), 1)
    history.append({"t": round(now - start, 1), "vehicles": in_view, "fps": fps})
    history = history[-120:]
    snap = {
        "timestamp": now, "uptime_sec": round(now - start, 1), "frame_count": int((now - start) * 30),
        "fps": fps, "current": {"total": in_view, "by_class": {"Car": in_view}},
        "unique": {"total": unique, "by_class": {"Car": unique}, "by_type": dict(types)},
        "line": {"start": [0.05, 0.62], "end": [0.95, 0.62],
                 "in": {"total": cin, "by_class": {}}, "out": {"total": cout, "by_class": {}}},
        "history": history, "events": events,
    }
    try:
        requests.post(f"{URL}/api/metrics", json=snap, timeout=2)
    except requests.RequestException as exc:
        print("dashboard unreachable:", exc)
    time.sleep(0.5)
