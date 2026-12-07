import csv
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from review_face import build_events
from team_outputs import write_team_tables


class WorkflowTests(unittest.TestCase):
    def test_video_timeline_uses_body_windows_and_preserves_a_gap(self):
        with tempfile.TemporaryDirectory() as temp:
            run = Path(temp)
            (run / "openface.csv").write_text("frame,AU12_r,AU45_c\n", encoding="utf-8")
            features = {
                "head_pose": {"rotation_xyz_deg": [0, 30, 0]},
                "gaze": {"angles_xy_rad": [0.2, 0]},
                "action_unit_intensity": {"AU12": 2},
                "action_unit_presence": {"AU45": 0},
            }
            records = [
                dict(frame=index, timestamp_s=(index - 1) / 30, tracking_success=success,
                     tracking_confidence=0.9 if success else 0, features=features if success else None)
                for index, success in enumerate((True, False, True), 1)
            ]
            (run / "face_frames.jsonl").write_text(
                "\n".join(map(json.dumps, records)) + "\n", encoding="utf-8"
            )
            with patch("team_outputs.video_timestamps", return_value=(x for x in (1000.0, 1800.0, 3002.0))):
                self.assertEqual(write_team_tables(run, "D01_talk1", run / "talk.mp4"), "video_pts")
            with (run / "face_frames.csv").open(newline="", encoding="utf-8") as file:
                frames = list(csv.DictReader(file))
            self.assertEqual(frames[1]["timestamp_ms"], "1800.0")
            self.assertEqual(frames[1]["head_yaw_deg"], "")
            with (run / "face_windows.csv").open(newline="", encoding="utf-8") as file:
                windows = list(csv.DictReader(file))
            self.assertEqual([row["start_ms"] for row in windows], ["1000", "2000", "3000"])
            self.assertEqual(windows[0]["head_yaw_deg_valid"], "0.5")
            self.assertEqual(windows[1]["head_yaw_deg_mean"], "")
            with patch("team_outputs.video_timestamps", return_value=(x for x in (0.0, 300.0))):
                with self.assertRaisesRegex(ValueError, "one OpenFace result per decoded frame"):
                    write_team_tables(run, "D01_talk1", run / "talk.mp4")

    def test_review_merges_contiguous_deviations_but_skips_a_single_window(self):
        rows = []
        for start, coverage, yaw in [(0, "1", "25"), (1000, "1", "30"), (2000, "0", ""),
                                     (3000, "0", ""), (5000, "1", "25")]:
            rows.append(dict(
                recording_id="D01_talk1", start_ms=str(start), end_ms=str(start + 1000),
                face_tracking_valid=coverage, head_yaw_deg_mean=yaw, head_yaw_deg_valid=coverage,
                head_pitch_deg_mean="", gaze_horizontal_rad_mean="", gaze_vertical_rad_mean="",
            ))
        events = build_events(rows, {"head_yaw_deg": 0})
        self.assertEqual([(event["event"], event["start_ms"], event["end_ms"]) for event in events],
                         [("head_turn", 0, 2000), ("face_not_tracked", 2000, 4000)])
        self.assertEqual(events[0]["value"], 30)


if __name__ == "__main__":
    unittest.main()
