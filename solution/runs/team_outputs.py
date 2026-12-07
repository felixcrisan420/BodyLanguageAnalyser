"""Write face features on the body branch's recording timeline and window grid."""

import csv
from itertools import groupby, zip_longest
import json
import math
import re
from statistics import mean

import project


WINDOW_MS = project.WINDOW_MS  # the same for every channel, set in project.py
POSE = ("head_pitch_deg", "head_yaw_deg", "head_roll_deg")
GAZE = ("gaze_horizontal_rad", "gaze_vertical_rad")
MISSING_FRAME = object()


def video_timestamps(video):
    try:
        import av
    except ImportError as error:
        raise ValueError("Install Darius/requirements.txt to use the video timeline.") from error

    with av.open(str(video)) as container:
        if not container.streams.video:
            raise ValueError(f"No video stream in {video}")
        for frame in container.decode(container.streams.video[0]):
            yield frame.time * 1000 if frame.time is not None else None


def timed_frames(records, video):
    if not video:
        for record in records:
            yield record, record["timestamp_s"] * 1000
        return

    timestamps = video_timestamps(video)
    try:
        for index, (record, timestamp_ms) in enumerate(
            zip_longest(records, timestamps, fillvalue=MISSING_FRAME), 1
        ):
            if record is MISSING_FRAME or timestamp_ms is MISSING_FRAME or index != record["frame"]:
                raise ValueError("Video alignment requires one OpenFace result per decoded frame.")
            yield record, timestamp_ms
    finally:
        timestamps.close()


def face_signals(features, intensity, presence):
    if features is None:
        return [None] * (len(POSE) + len(GAZE) + len(intensity) + len(presence))
    return [
        *(features["head_pose"]["rotation_xyz_deg"] or [None] * len(POSE)),
        *(features["gaze"]["angles_xy_rad"] or [None] * len(GAZE)),
        *(features["action_unit_intensity"][name[:4]] for name in intensity),
        *(features["action_unit_presence"][name[:4]] for name in presence),
    ]


def window_rows(records, frames, recording_id, video, intensity, presence):
    previous_ms = -math.inf
    for row, timestamp_ms in timed_frames(records, video):
        features = row["features"]
        values = face_signals(features, intensity, presence)
        frames.writerow([recording_id, timestamp_ms, row["frame"], int(row["tracking_success"]),
                         row["tracking_confidence"], *values])
        if timestamp_ms is None:
            continue
        if timestamp_ms < previous_ms:
            raise ValueError("The video frame timestamps are out of order.")
        previous_ms = timestamp_ms
        yield math.floor(timestamp_ms / WINDOW_MS) * WINDOW_MS, features is not None, values


def write_window(writer, recording_id, start_ms, signal_count, rows):
    count = len(rows)
    coverage = sum(valid for _, valid, _ in rows) / count if count else 0
    stats = []
    for index in range(signal_count):
        valid_values = [values[index] for _, _, values in rows if values[index] is not None]
        if valid_values:
            stats.extend((mean(valid_values), max(valid_values), len(valid_values) / count))
        else:
            stats.extend((None, None, 0))
    writer.writerow([recording_id, start_ms, start_ms + WINDOW_MS, coverage, *stats])


def write_team_tables(run_dir, recording_id, video=None):
    """Align the tracking result by decoded frame number and write the team CSVs."""
    with (run_dir / "openface.csv").open(encoding="utf-8-sig", newline="") as raw:
        columns = [field.strip() for field in next(csv.reader(raw))]
    intensity = sorted(field for field in columns if re.fullmatch(r"AU\d{2}_r", field))
    presence = sorted(field for field in columns if re.fullmatch(r"AU\d{2}_c", field))
    signals = [*POSE, *GAZE, *intensity, *presence]

    with (
        (run_dir / "face_frames.jsonl").open(encoding="utf-8") as source,
        (run_dir / "face_frames.csv").open("w", encoding="utf-8", newline="") as frames_file,
        (run_dir / "face_windows.csv").open("w", encoding="utf-8", newline="") as windows_file,
    ):
        frames = csv.writer(frames_file)
        windows = csv.writer(windows_file)
        frames.writerow(["recording_id", "timestamp_ms", "frame", "face_tracking_success",
                         "face_tracking_confidence", *signals])
        windows.writerow(["recording_id", "start_ms", "end_ms", "face_tracking_valid",
                          *(f"{signal}_{stat}" for signal in signals for stat in ("mean", "max", "valid"))])

        rows = window_rows(map(json.loads, source), frames, recording_id, video, intensity, presence)
        next_start = None
        for start_ms, group in groupby(rows, key=lambda row: row[0]):
            if next_start is not None:
                for empty_start in range(next_start, start_ms, WINDOW_MS):
                    write_window(windows, recording_id, empty_start, len(signals), [])
            write_window(windows, recording_id, start_ms, len(signals), list(group))
            next_start = start_ms + WINDOW_MS
        if next_start is None:
            raise ValueError("No timestamped frames available to build face windows.")

    return "video_pts" if video else "openface_csv"
