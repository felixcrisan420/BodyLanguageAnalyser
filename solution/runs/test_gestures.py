"""python -m unittest test_gestures   (from solution/runs)"""
import csv
import json
import tempfile
import unittest
from pathlib import Path

import check_gestures
import gesture_style as gs
import make_test_frames
import review_gestures as review


class GestureTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.folder = Path(self.temp.name)
        make_test_frames.make(self.folder / "normal", "T01_normal", make_test_frames.NORMAL, 90, seed=2)
        make_test_frames.make(self.folder / "talk1", "T01_talk1", make_test_frames.SCRIPT, 60,
                              gap=make_test_frames.GAP)

    def tearDown(self):
        self.temp.cleanup()

    def analyse(self, name):
        out = self.folder / "out" / name
        gs.run(self.folder / name / "body_frames.csv", out)
        return out

    def test_finds_the_scripted_gestures_with_the_right_arm(self):
        out = self.analyse("talk1")
        found = check_gestures.read(out / "gesture_events.csv")
        marks = check_gestures.read(self.folder / "talk1" / "marks.csv")
        self.assertEqual(len(found), len(marks))
        for g, m in zip(found, marks):
            self.assertGreater(check_gestures.overlap(g, m), 0.5)
            self.assertEqual(g["arm"], m["arm"])

    def test_windows_use_the_body_grid_and_blank_when_nothing_is_tracked(self):
        out = self.analyse("talk1")
        with (out / "gesture_windows.csv").open(newline="") as file:
            windows = list(csv.DictReader(file))
        self.assertEqual(windows[0]["recording_id"], "T01_talk1")
        self.assertEqual([int(w["start_ms"]) for w in windows[:3]], [0, 1000, 2000])
        self.assertTrue(all(int(w["end_ms"]) - int(w["start_ms"]) == 1000 for w in windows))
        # left wrist lost 39-41 s, right still tracked: window known, valid
        self.assertEqual(windows[39]["gesture_valid"], "1.0")

    def test_repeated_beats_share_a_pattern(self):
        out = self.analyse("talk1")
        with (out / "gesture_events.csv").open(newline="") as file:
            events = list(csv.DictReader(file))
        beats = [e for e in events if e["beat_like"] == "1"]
        self.assertGreaterEqual(len(beats), 5)
        self.assertEqual({e["pattern_id"] for e in beats}, {"P1"})

    def test_review_flags_more_gestures_than_normal(self):
        normal, talk = self.analyse("normal"), self.analyse("talk1")
        baseline = review.make_baseline(normal / "gesture_style.csv", self.folder / "normal.json")
        self.assertEqual(baseline["dominant_arm"], "right")
        events = review.write_events(talk / "gesture_style.csv", self.folder / "normal.json",
                                     self.folder / "review.csv")
        self.assertIn("more_gestures", [e["event"] for e in events])
        summary = json.loads((talk / "summary.json").read_text())
        self.assertEqual(summary["gestures"], 11)


class TrackingTests(unittest.TestCase):
    def test_wrists_are_relative_to_the_chest_in_shoulder_widths(self):
        import numpy as np
        import gesture_tracking as gt
        times = np.arange(0, 2000, 1000 / 30)
        points = np.zeros((len(times), len(gt.POINTS), 2))
        points[:, 0] = [300, 200]          # left shoulder (on the right of the image)
        points[:, 1] = [200, 200]          # right shoulder: 100 px shoulder width
        points[:, 4] = [300, 300]          # left wrist one width below the left shoulder
        points[:, 5] = [200, 300]
        points[:, 5, 0] += np.linspace(0, 100, len(times))   # right wrist moves 1 width in 2 s
        points[10:13, 4] = np.nan                            # left wrist lost for 3 frames
        columns, scale = gt.wrist_tracks(times, points)
        self.assertEqual(scale, 100)
        self.assertAlmostEqual(columns["left_wrist_norm_x"][0], 0.5)
        self.assertAlmostEqual(columns["left_wrist_norm_y"][0], 1.0)
        self.assertTrue(np.isnan(columns["left_wrist_speed"][11]))
        self.assertAlmostEqual(float(np.nanmedian(columns["right_wrist_speed"])), 0.5, places=1)


if __name__ == "__main__":
    unittest.main()
