"""Unit tests for the pure-Python analytics (no GPU / DeepStream needed).
Run from the repo root:  python3 -m unittest discover -s tests -v"""
import os
import sys
import unittest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from pipeline.analytics import DetectedObject, TrafficAnalytics  # noqa: E402


def make(labels=("Car",)):
    # 1000x1000 frame, horizontal line across the middle (y = 500)
    return TrafficAnalytics(labels, (0.0, 0.5), (1.0, 0.5), 1000, 1000)


def car(tid, bottom_y, x=500, label="Car", vtype=None):
    return DetectedObject(tid, label, (x - 20, bottom_y - 40, 40, 40), vtype)


class AnalyticsTests(unittest.TestCase):
    def test_unique_count_ignores_repeated_frames(self):
        a = make()
        for _ in range(10):
            a.process_frame([car(1, 100)])
        self.assertEqual(a.snapshot()["unique"]["total"], 1)

    def test_non_vehicle_labels_are_not_counted(self):
        a = make()
        a.process_frame([car(1, 100, label="Person")])
        self.assertEqual(a.snapshot()["unique"]["total"], 0)

    def test_crossing_in_and_out(self):
        a = make()
        for y in (100, 300, 480, 520, 700):              # top -> bottom
            a.process_frame([car(1, y)])
        for y in (900, 700, 520, 480, 300):              # bottom -> top
            a.process_frame([car(2, y)])
        s = a.snapshot()["line"]
        self.assertEqual(s["in"]["total"], 1)
        self.assertEqual(s["out"]["total"], 1)

    def test_no_double_count_when_jittering_near_line(self):
        a = make()
        for y in (400, 499, 501, 499, 502, 498, 600):    # jitter inside the 3 px dead-band
            a.process_frame([car(1, y)])
        self.assertEqual(a.snapshot()["line"]["in"]["total"], 1)

    def test_crossing_outside_line_segment_is_ignored(self):
        a = TrafficAnalytics(["Car"], (0.0, 0.5), (0.5, 0.5), 1000, 1000)   # line covers left half only
        for y in (300, 700):
            a.process_frame([car(1, y, x=900)])
        self.assertEqual(a.snapshot()["line"]["in"]["total"], 0)

    def test_vehicle_type_breakdown(self):
        a = make()
        a.process_frame([car(1, 100, vtype="sedan"), car(2, 100, x=300, vtype="truck"),
                         car(3, 100, x=700, vtype="sedan")])
        self.assertEqual(a.snapshot()["unique"]["by_type"], {"sedan": 2, "truck": 1})


if __name__ == "__main__":
    unittest.main()
