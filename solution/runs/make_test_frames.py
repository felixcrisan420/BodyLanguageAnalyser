"""Makes a fake body_frames.csv with known gestures, to test gesture_style.py without video.

Writes two fake recordings of speaker T01 into the folder given (default: test_data/):
  normal/  90 s of calm talking (11 gestures), to build the normal style
  talk1/   60 s with more and bigger gestures (11), a gap where the left wrist is lost
Each has body_frames.csv (only the columns gesture_style.py reads, body format) and
marks.csv (the true gestures: start_ms, end_ms, arm), like gestures marked by hand.

Run:  python make_test_frames.py [folder]
"""
import csv
import sys
from pathlib import Path

import numpy as np

FPS = 30
SECONDS = 60
SMOOTH_FRAMES = 2  # like the body component's ~150 ms smoothing
REST = {"left": np.array([-0.6, 1.4]), "right": np.array([0.6, 1.4])}  # hands down by the belly

# (start s, duration s, arm, kind): beat = short up-down, sweep = sideways, raise = above shoulders
SCRIPT = [
    (3.0, 0.8, "right", "beat"), (5.0, 0.8, "right", "beat"), (7.0, 0.8, "right", "beat"),
    (11.0, 1.5, "left", "sweep"),
    (16.0, 1.2, "both", "sweep"),
    (22.0, 1.0, "right", "raise"),
    (27.0, 0.8, "left", "beat"), (29.0, 0.8, "left", "beat"),
    (35.0, 2.0, "both", "raise"),
    (44.0, 1.5, "right", "sweep"),
    (50.0, 0.8, "right", "beat"),
]
GAP = (39.0, 41.0, "left")  # left wrist not tracked here


def bump(t):
    """0 -> 1 -> 0 over t in [0, 1], smooth at both ends."""
    return np.sin(np.pi * t) ** 2


def offset(kind, t, arm):
    side = -1 if arm == "left" else 1
    if kind == "beat":
        return np.array([0.05 * side, -0.5]) * bump(t)
    if kind == "sweep":
        return np.array([0.9 * side, -0.4]) * bump(t)
    return np.array([0.3 * side, -1.8]) * bump(t)  # raise: wrist goes above the shoulders


NORMAL = [(t, 0.8 if k == "beat" else 1.4, "right" if i % 3 else "left", k)
          for i, (t, k) in enumerate(zip(range(5, 86, 8), ["beat", "sweep"] * 6))]


def make(folder, recording_id, script, seconds, gap=None, seed=1):
    folder.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)
    times = np.round(np.arange(0, seconds * 1000, 1000 / FPS)).astype(int)
    secs = times / 1000
    tracks = {}
    for arm in ["left", "right"]:
        xy = np.tile(REST[arm], (len(times), 1)) + rng.normal(0, 0.004, (len(times), 2))
        xy += np.stack([0.02 * np.sin(secs * 0.7), 0.02 * np.cos(secs * 0.5)], axis=1)  # slow sway
        for start, length, who, kind in script:
            if who in (arm, "both"):
                for i in np.where((secs >= start) & (secs < start + length))[0]:
                    xy[i] += offset(kind, (secs[i] - start) / length, arm)
        kernel = np.ones(2 * SMOOTH_FRAMES + 1) / (2 * SMOOTH_FRAMES + 1)
        padded = np.pad(xy, ((SMOOTH_FRAMES, SMOOTH_FRAMES), (0, 0)), mode="edge")
        xy = np.stack([np.convolve(padded[:, k], kernel, mode="valid") for k in range(2)], axis=1)
        if gap and arm == gap[2]:
            xy[(secs >= gap[0]) & (secs < gap[1])] = np.nan
        speed = np.full(len(times), np.nan)
        speed[1:] = np.linalg.norm(np.diff(xy, axis=0), axis=1) / (np.diff(times) / 1000)
        tracks[arm] = (xy, speed)

    names = ["recording_id", "timestamp_ms"]
    for arm in ["left", "right"]:
        names += [f"{arm}_wrist_norm_x", f"{arm}_wrist_norm_y", f"{arm}_wrist_speed"]
    with open(folder / "body_frames.csv", "w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(names)
        for i, t in enumerate(times):
            row = [recording_id, t]
            for arm in ["left", "right"]:
                xy, speed = tracks[arm]
                row += ["" if np.isnan(v) else round(float(v), 4) for v in (xy[i, 0], xy[i, 1], speed[i])]
            writer.writerow(row)
    with open(folder / "marks.csv", "w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["start_ms", "end_ms", "arm"])
        for start, length, arm, _ in script:
            writer.writerow([int(start * 1000), int((start + length) * 1000), arm])
    print(f"{recording_id}: {seconds} s, {len(script)} gestures -> {folder}")


def main():
    base = Path(sys.argv[1] if len(sys.argv) > 1 else "test_data")
    make(base / "normal", "T01_normal", NORMAL, 90, seed=2)
    make(base / "talk1", "T01_talk1", SCRIPT, SECONDS, gap=GAP)


if __name__ == "__main__":
    main()
