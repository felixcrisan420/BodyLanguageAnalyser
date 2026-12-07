"""Wrist tracks from the original video, with MediaPipe Pose Landmarker (the tool chosen in the paper).

The gesture component runs on its own: give it the video, it tracks one speaker and writes
gesture_frames.csv with, per frame, the wrists relative to the chest, in shoulder widths, and their speed.

Timestamps come from the video file (PyAV), the same clock the voice and face components use, so the
1 s windows line up with theirs.

  python gesture_tracking.py --video talk1.mp4 --recording-id F01_talk1 --output data/results/F01/talk1/gesture

In the combined app the gestures read the body step's body_frames.csv instead, so the video is tracked once.
The model is taken from data/checkpoints/ (downloaded there only if it is missing).
"""
import argparse
import csv
import urllib.request
from pathlib import Path

import av
import mediapipe as mp
import numpy as np

import project

HERE = Path(__file__).resolve().parent
MODELS = project.CHECKPOINTS  # the body component's models, data/checkpoints
MODEL_URLS = {
    "lite": "https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_lite/float16/latest/pose_landmarker_lite.task",
    "full": "https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_full/float16/latest/pose_landmarker_full.task",
}
POINTS = {"left_shoulder": 11, "right_shoulder": 12, "left_elbow": 13, "right_elbow": 14,
          "left_wrist": 15, "right_wrist": 16}
MIN_VISIBILITY = 0.5   # less visible = not tracked (blank)
SMOOTH_MS = 150        # moving average, restarted after every gap


def model_file(kind):
    path = MODELS / f"pose_landmarker_{kind}.task"
    if not path.is_file():
        MODELS.mkdir(parents=True, exist_ok=True)
        print(f"Downloading the {kind} pose model to {path} ...")
        urllib.request.urlretrieve(MODEL_URLS[kind], path)
    return path


def track(video, kind="lite"):
    """Return frame times in ms and an array (frames, 6 points, x/y in pixels), NaN when not seen."""
    options = mp.tasks.vision.PoseLandmarkerOptions(
        base_options=mp.tasks.BaseOptions(model_asset_path=str(model_file(kind))),
        running_mode=mp.tasks.vision.RunningMode.VIDEO, num_poses=1)
    times, points = [], []
    last = -1
    with av.open(str(video)) as container, mp.tasks.vision.PoseLandmarker.create_from_options(options) as tracker:
        stream = container.streams.video[0]
        stream.thread_type = "AUTO"
        for frame in container.decode(stream):
            if frame.time is None:
                continue
            ms = frame.time * 1000
            stamp = max(int(round(ms)), last + 1)   # MediaPipe wants strictly increasing ms
            last = stamp
            image = np.ascontiguousarray(frame.to_ndarray(format="rgb24"))
            height, width = image.shape[:2]
            result = tracker.detect_for_video(mp.Image(image_format=mp.ImageFormat.SRGB, data=image), stamp)
            row = np.full((len(POINTS), 2), np.nan)
            if result.pose_landmarks:
                marks = result.pose_landmarks[0]
                for k, index in enumerate(POINTS.values()):
                    mark = marks[index]
                    inside = 0 <= mark.x <= 1 and 0 <= mark.y <= 1
                    if inside and (mark.visibility or 0) >= MIN_VISIBILITY:
                        row[k] = mark.x * width, mark.y * height
            times.append(ms)
            points.append(row)
            if len(times) % 300 == 0:
                print(f"  {len(times)} frames ({ms / 1000:.0f} s)")
    if not times:
        raise ValueError(f"No video frames in {video}")
    return np.array(times), np.array(points)


def point(points, name):
    return points[:, list(POINTS).index(name)]


def runs(ok):
    """(start, end) of each stretch of True values."""
    edges = np.flatnonzero(np.diff(np.concatenate([[0], ok.astype(int), [0]])))
    return list(zip(edges[::2], edges[1::2]))


def moving_average(track_xy, half):
    out = np.full_like(track_xy, np.nan)
    ok = ~np.isnan(track_xy).any(axis=1)
    for start, end in runs(ok):
        part = track_xy[start:end]
        sums = np.vstack([np.zeros(2), np.cumsum(part, axis=0)])
        for i in range(len(part)):
            lo, hi = max(0, i - half), min(len(part), i + half + 1)
            out[start + i] = (sums[hi] - sums[lo]) / (hi - lo)
    return out


def wrist_tracks(times, points):
    left, right = point(points, "left_shoulder"), point(points, "right_shoulder")
    chest = (left + right) / 2
    widths = np.linalg.norm(left - right, axis=1)
    scale = float(np.nanmedian(widths)) if not np.isnan(widths).all() else np.nan
    step = np.median(np.diff(times)) if len(times) > 1 else 1000 / 30
    half = max(1, int(round(SMOOTH_MS / 2 / step)))
    columns = {"timestamp_ms": times}
    for side in ("left", "right"):
        xy = moving_average((point(points, f"{side}_wrist") - chest) / scale, half)
        speed = np.full(len(times), np.nan)
        speed[1:] = np.linalg.norm(np.diff(xy, axis=0), axis=1) / (np.diff(times) / 1000)
        columns[f"{side}_wrist_norm_x"] = xy[:, 0]
        columns[f"{side}_wrist_norm_y"] = xy[:, 1]
        columns[f"{side}_wrist_speed"] = speed
    columns["shoulder_width_px"] = widths
    return columns, scale


def write_frames(path, recording_id, columns):
    names = list(columns)
    with open(path, "w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(["recording_id", *names])
        for i in range(len(columns["timestamp_ms"])):
            writer.writerow([recording_id, *("" if np.isnan(columns[n][i]) else round(float(columns[n][i]), 4)
                                             for n in names)])


def run(video, recording_id, output, kind="lite"):
    print(f"Tracking {video} ({kind} model)")
    times, points = track(video, kind)
    columns, scale = wrist_tracks(times, points)
    output.mkdir(parents=True, exist_ok=True)
    path = output / "gesture_frames.csv"
    write_frames(path, recording_id, columns)
    seen = {side: float(np.mean(~np.isnan(columns[f"{side}_wrist_speed"]))) for side in ("left", "right")}
    print(f"{len(times)} frames, shoulder width {scale:.0f} px, wrists tracked: "
          f"left {seen['left']:.0%}, right {seen['right']:.0%}")
    return path


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--video", type=Path, required=True)
    parser.add_argument("--recording-id", required=True, help="same ID as the other components, e.g. F01_talk1")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--model", choices=sorted(MODEL_URLS), default="lite")
    args = parser.parse_args()
    try:
        run(args.video, args.recording_id, args.output, args.model)
    except (OSError, ValueError, av.error.FFmpegError) as error:
        parser.exit(1, f"Gesture tracking failed: {error}\n")


if __name__ == "__main__":
    main()
