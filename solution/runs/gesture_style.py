"""Gesture style component: co-speech gestures from the speaker's wrist movement.

Input is the original video (--video): gesture_tracking.py follows the wrists with MediaPipe Pose and
saves gesture_frames.csv. A body_frames.csv from the body runner has the same wrist columns and can be
used instead (--frames), to skip tracking the video twice. Writes into --output:
  gesture_events.csv   one row per gesture: time, arm, size, height, speed, beat-like, pattern
  gesture_windows.csv  1 s windows [start_ms, end_ms) on the body timeline, for the emphasis model
  gesture_style.csv    style per 30 s segment and for the whole recording ("all")
  summary.json         settings and counts of the run

How it works (paper section 3, step 3, and slides 11-14):
  - a gesture = the wrist leaves rest, moves, slows down again (speed rules, no training)
  - each gesture gets observable attributes (arm, duration, amplitude, height, speed)
  - short small gestures are marked beat-like, a candidate for rhythmic emphasis beats
  - gestures with a similar path and size get the same pattern id (P1, P2...) = recurring gestures
  - style of a segment = gesture rate, dominant arm, size, share of repeated / beat-like gestures

Nothing here says what the speaker feels. It counts and measures visible arm movement.
"""
import argparse
import csv
import json
import math
from pathlib import Path

import numpy as np

import project

# speeds in shoulder widths per second, distances in shoulder widths (same units as body)
START_SPEED = 1.0       # gesture starts above this
STOP_SPEED = 0.5        # and ends when the wrist stays below this...
HOLD_MS = 250           # ...for this long
MERGE_MS = 300          # same arm, gap shorter than this = one gesture
MIN_MS = 300            # shorter = twitch or tracking noise
MIN_AMPLITUDE = 0.25    # wrist has to get at least this far from where it started
BOTH_OVERLAP = 0.5      # left + right overlapping this much of the shorter one = "both"
HIGH_Y = 0.0            # above the shoulder line (y grows downwards in the image)
LOW_Y = 1.2             # below this the hands are around the hips
BEAT_MAX_MS = 800       # beat-like: short...
BEAT_MAX_AMPLITUDE = 0.6  # ...and small
PATTERN_POINTS = 12     # path resampled to this many points before comparing
REPEAT_DISTANCE = 0.35  # path difference (relative to size) for "same pattern"
SIZE_RATIO = 1.5        # and the bigger one at most 1.5x the smaller
DOMINANT_MARGIN = 0.2   # one arm dominant when it leads by this share
TRIM_S = 3              # skip the first/last seconds (walking to the camera, stopping it)
WINDOW_MS = project.WINDOW_MS  # same as body, face and voice (set in project.py)
SEGMENT_S = 30          # style summary length
ARMS = ["left", "right"]

STYLE = ["gestures_per_min", "time_gesturing", "share_left", "share_right", "share_both",
         "mean_duration_s", "mean_amplitude", "mean_peak_speed", "share_high", "share_repeated",
         "share_beat_like"]


def number(text):
    return float(text) if text not in ("", None) else np.nan


def read_body_frames(path):
    with open(path, newline="", encoding="utf-8-sig") as file:
        rows = list(csv.DictReader(file))
    if not rows:
        raise ValueError(f"{path} is empty")
    needed = ["timestamp_ms"] + [f"{arm}_wrist_{part}" for arm in ARMS for part in ("norm_x", "norm_y", "speed")]
    missing = [name for name in needed if name not in rows[0]]
    if missing:
        raise ValueError(f"{path} has no {', '.join(missing)}. Use gesture_frames.csv (gesture_tracking.py) or body_frames.csv.")
    data = {"recording_id": rows[0].get("recording_id") or Path(path).parent.name,
            "times": np.array([number(row["timestamp_ms"]) for row in rows])}
    for arm in ARMS:
        data[arm] = {
            "xy": np.array([[number(row[f"{arm}_wrist_norm_x"]), number(row[f"{arm}_wrist_norm_y"])] for row in rows]),
            "speed": np.array([number(row[f"{arm}_wrist_speed"]) for row in rows]),
        }
    return data


# ---- finding gestures ----

def movement_stretches(times, speed):
    """Start above START_SPEED, stop after HOLD_MS under STOP_SPEED. A tracking gap ends it too."""
    found = []
    start = slow = None
    for i, value in enumerate(speed):
        if np.isnan(value):
            if start is not None:
                found.append((start, slow if slow is not None else i - 1))
            start = slow = None
        elif start is None:
            if value > START_SPEED:
                start = i
        elif value < STOP_SPEED:
            if slow is None:
                slow = i
            elif times[i] - times[slow] >= HOLD_MS:
                found.append((start, slow))
                start = slow = None
        else:
            slow = None
    if start is not None:
        found.append((start, slow if slow is not None else len(speed) - 1))
    return found


def merge_close(stretches, times):
    merged = []
    for start, end in stretches:
        if merged and times[start] - times[merged[-1][1]] < MERGE_MS:
            merged[-1] = (merged[-1][0], end)
        else:
            merged.append((start, end))
    return merged


def path_shape(points, arm):
    # relative to the start, left arm mirrored so the same movement matches on both sides
    shape = points - points[0]
    if arm == "left":
        shape = shape * [-1, 1]
    steps = np.linspace(0, len(shape) - 1, PATTERN_POINTS)
    return np.stack([np.interp(steps, np.arange(len(shape)), shape[:, k]) for k in (0, 1)], axis=1)


def measure(arm, start, end, times, track):
    xy = track["xy"][start:end + 1]
    xy = xy[~np.isnan(xy).any(axis=1)]
    if len(xy) < 2:
        return None
    speed = track["speed"][start:end + 1]
    return {
        "start_ms": int(times[start]), "end_ms": int(times[end]), "arm": arm,
        "duration_ms": int(times[end] - times[start]),
        "amplitude": float(np.max(np.linalg.norm(xy - xy[0], axis=1))),
        "path_length": float(np.sum(np.linalg.norm(np.diff(xy, axis=0), axis=1))),
        "reach": float(np.max(np.linalg.norm(xy, axis=1))),
        "top_y": float(np.min(xy[:, 1])),
        "peak_speed": float(np.nanmax(speed)),
        "mean_speed": float(np.nanmean(speed)),
        "shape": path_shape(xy, arm),
    }


def pair_arms(gestures):
    lefts = [g for g in gestures if g["arm"] == "left"]
    rights = [g for g in gestures if g["arm"] == "right"]
    taken = set()
    out = []
    for left in lefts:
        match = None
        for j, right in enumerate(rights):
            shared = min(left["end_ms"], right["end_ms"]) - max(left["start_ms"], right["start_ms"])
            shorter = min(left["duration_ms"], right["duration_ms"])
            if j not in taken and shorter > 0 and shared >= BOTH_OVERLAP * shorter:
                match = j
                break
        if match is None:
            out.append(left)
            continue
        taken.add(match)
        right = rights[match]
        start, end = min(left["start_ms"], right["start_ms"]), max(left["end_ms"], right["end_ms"])
        out.append({
            "start_ms": start, "end_ms": end, "arm": "both", "duration_ms": end - start,
            "amplitude": max(left["amplitude"], right["amplitude"]),
            "path_length": left["path_length"] + right["path_length"],
            "reach": max(left["reach"], right["reach"]),
            "top_y": min(left["top_y"], right["top_y"]),
            "peak_speed": max(left["peak_speed"], right["peak_speed"]),
            "mean_speed": (left["mean_speed"] + right["mean_speed"]) / 2,
            "shape": (left if left["amplitude"] >= right["amplitude"] else right)["shape"],
        })
    out += [r for j, r in enumerate(rights) if j not in taken]
    return sorted(out, key=lambda g: g["start_ms"])


def find_gestures(data):
    times = data["times"]
    gestures = []
    for arm in ARMS:
        for start, end in merge_close(movement_stretches(times, data[arm]["speed"]), times):
            g = measure(arm, start, end, times, data[arm])
            if g and g["duration_ms"] >= MIN_MS and g["amplitude"] >= MIN_AMPLITUDE:
                gestures.append(g)
    first, last = times[0] + TRIM_S * 1000, times[-1] - TRIM_S * 1000
    gestures = [g for g in gestures if g["start_ms"] >= first and g["end_ms"] <= last]
    gestures = pair_arms(gestures)
    for g in gestures:
        g["height"] = "high" if g["top_y"] < HIGH_Y else "low" if g["top_y"] > LOW_Y else "middle"
        g["beat_like"] = int(g["duration_ms"] <= BEAT_MAX_MS and g["amplitude"] <= BEAT_MAX_AMPLITUDE)
    return find_patterns(gestures)


def path_difference(a, b):
    size = max(np.max(np.linalg.norm(a, axis=1)), np.max(np.linalg.norm(b, axis=1)), 1e-6)
    return float(np.mean(np.linalg.norm(a - b, axis=1)) / size)


def find_patterns(gestures):
    # each new gesture is compared with the first example of every pattern so far
    examples = []
    for g in gestures:
        g["pattern"] = None
        for k, example in enumerate(examples):
            small, big = sorted([g["amplitude"], example["amplitude"]])
            if big <= SIZE_RATIO * small and path_difference(g["shape"], example["shape"]) < REPEAT_DISTANCE:
                g["pattern"] = k
                break
        if g["pattern"] is None:
            g["pattern"] = len(examples)
            examples.append(g)
    counts = {}
    for g in gestures:
        counts[g["pattern"]] = counts.get(g["pattern"], 0) + 1
    # renumber so only repeated patterns get an id, in order of appearance
    names = {}
    for g in gestures:
        if counts[g["pattern"]] > 1 and g["pattern"] not in names:
            names[g["pattern"]] = f"P{len(names) + 1}"
        g["pattern_id"] = names.get(g["pattern"], "")
        g["pattern_count"] = counts[g["pattern"]]
    return gestures


# ---- windows and style ----

def clock(ms, tenths=False):
    if tenths:
        return f"{int(ms // 60000):02d}:{(ms % 60000) / 1000:04.1f}"
    return f"{int(ms // 60000):02d}:{int(ms % 60000 // 1000):02d}"


def describe(g):
    arm = "both arms" if g["arm"] == "both" else f"{g['arm']} arm"
    text = (f"{clock(g['start_ms'], True)}-{clock(g['end_ms'], True)} {arm}, {g['duration_ms'] / 1000:.1f} s, "
            f"size {g['amplitude']:.2f} shoulder widths, {g['height']}")
    if g["beat_like"]:
        text += ", beat-like"
    if g["pattern_id"]:
        text += f", pattern {g['pattern_id']} ({g['pattern_count']}x)"
    return text


def tracked_mask(data):
    return ~np.isnan(data["left"]["speed"]) | ~np.isnan(data["right"]["speed"])


def build_windows(data, gestures):
    times = data["times"]
    tracked = tracked_mask(data)
    windows = []
    start = math.floor(times[0] / WINDOW_MS) * WINDOW_MS
    while start <= times[-1]:
        end = start + WINDOW_MS
        inside = (times >= start) & (times < end)
        t = times[inside]
        row = {"start_ms": start, "end_ms": end,
               "gesture_valid": float(tracked[inside].mean()) if inside.any() else 0.0}
        for kind in ["any", "left", "right", "both"]:
            active = np.zeros(len(t), dtype=bool)
            for g in gestures:
                if kind == "any" or g["arm"] == kind:
                    active |= (t >= g["start_ms"]) & (t <= g["end_ms"])
            row[f"gesture_{kind}_frac"] = float(active.mean()) if len(t) else np.nan
        starting = [g for g in gestures if start <= g["start_ms"] < end]
        touching = [g for g in gestures if g["start_ms"] < end and g["end_ms"] >= start]
        row["gesture_starts"] = len(starting)
        row["gesture_beat_starts"] = sum(g["beat_like"] for g in starting)
        row["gesture_amplitude_max"] = max((g["amplitude"] for g in touching), default=0.0)
        row["gesture_peak_speed_max"] = max((g["peak_speed"] for g in touching), default=0.0)
        row["gesture_repeated"] = int(any(g["pattern_id"] for g in touching))
        if row["gesture_valid"] == 0:   # nothing tracked = unknown, not "no gesture"
            for name in row:
                if name not in ("start_ms", "end_ms", "gesture_valid"):
                    row[name] = np.nan
        windows.append(row)
        start = end
    return windows


def dominant_arm(gestures):
    left = sum(g["arm"] in ("left", "both") for g in gestures)
    right = sum(g["arm"] in ("right", "both") for g in gestures)
    if left + right == 0:
        return ""
    lead = (left - right) / (left + right)
    return "left" if lead > DOMINANT_MARGIN else "right" if lead < -DOMINANT_MARGIN else "balanced"


def summarise(gestures, tracked_ms):
    n = len(gestures)

    def share(test):
        return sum(1 for g in gestures if test(g)) / n if n else np.nan

    def average(name):
        return float(np.mean([g[name] for g in gestures])) if n else np.nan

    return {
        "tracked_s": tracked_ms / 1000, "gestures": n,
        "gestures_per_min": n / (tracked_ms / 60000) if tracked_ms else np.nan,
        "time_gesturing": sum(g["duration_ms"] for g in gestures) / tracked_ms if tracked_ms else np.nan,
        "share_left": share(lambda g: g["arm"] == "left"),
        "share_right": share(lambda g: g["arm"] == "right"),
        "share_both": share(lambda g: g["arm"] == "both"),
        "mean_duration_s": average("duration_ms") / 1000 if n else np.nan,
        "mean_amplitude": average("amplitude"),
        "mean_peak_speed": average("peak_speed"),
        "share_high": share(lambda g: g["height"] == "high"),
        "share_repeated": share(lambda g: g["pattern_id"] != ""),
        "share_beat_like": share(lambda g: g["beat_like"]),
        "dominant_arm": dominant_arm(gestures),
    }


def build_style(data, gestures):
    times = data["times"]
    tracked = tracked_mask(data)
    step = np.median(np.diff(times)) if len(times) > 1 else 1000 / 30

    def tracked_ms(start, end):
        return float(tracked[(times >= start) & (times < end)].sum() * step)

    rows = []
    length = SEGMENT_S * 1000
    start = math.floor(times[0] / length) * length
    while start <= times[-1]:
        end = start + length
        part = [g for g in gestures if start <= g["start_ms"] < end]
        rows.append({"segment": f"{clock(start)}-{clock(end)}", "start_ms": start, "end_ms": end,
                     **summarise(part, tracked_ms(start, end))})
        start = end
    rows.append({"segment": "all", "start_ms": int(times[0]), "end_ms": int(times[-1]),
                 **summarise(gestures, tracked_ms(times[0], times[-1] + 1))})
    return rows


# ---- writing ----

def cell(value):
    if isinstance(value, str):
        return value
    if isinstance(value, (bool, int, np.integer)):
        return int(value)
    if value is None or np.isnan(value):
        return ""
    return round(float(value), 4)


def write_table(path, recording_id, columns, rows):
    with open(path, "w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(["recording_id", *columns])
        for row in rows:
            writer.writerow([recording_id, *(cell(row.get(c, np.nan)) for c in columns)])


EVENT_COLUMNS = ["start_ms", "end_ms", "arm", "duration_ms", "amplitude", "path_length", "reach", "height",
                 "peak_speed", "mean_speed", "beat_like", "pattern_id", "pattern_count", "message"]
STYLE_COLUMNS = ["segment", "start_ms", "end_ms", "tracked_s", "gestures", *STYLE, "dominant_arm"]


def run(frames, output, recording_id=None):
    data = read_body_frames(frames)
    recording_id = recording_id or data["recording_id"]
    gestures = find_gestures(data)
    for g in gestures:
        g["message"] = describe(g)
    windows = build_windows(data, gestures)
    style = build_style(data, gestures)

    output.mkdir(parents=True, exist_ok=True)
    write_table(output / "gesture_events.csv", recording_id, EVENT_COLUMNS, gestures)
    write_table(output / "gesture_windows.csv", recording_id, list(windows[0]), windows)
    write_table(output / "gesture_style.csv", recording_id, STYLE_COLUMNS, style)
    settings = {name: value for name, value in globals().items()
                if name.isupper() and isinstance(value, (int, float)) and not isinstance(value, bool)}
    summary = {"recording_id": recording_id, "source": str(frames), "clock": "body timestamp_ms",
               "frames": int(len(data["times"])), "gestures": len(gestures),
               "style": {k: cell(v) for k, v in style[-1].items()}, "settings": settings}
    (output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    return gestures, style


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--video", type=Path, help="original recording (tracked with MediaPipe)")
    source.add_argument("--frames", type=Path, help="gesture_frames.csv or body_frames.csv already made")
    parser.add_argument("--output", type=Path, required=True, help="results folder for this recording")
    parser.add_argument("--recording-id", help="same ID as the other components, e.g. F01_talk1")
    parser.add_argument("--model", default="lite", help="MediaPipe pose model: lite or full")
    args = parser.parse_args()
    try:
        frames = args.frames
        if args.video:
            import gesture_tracking  # only needed when tracking a video
            recording = args.recording_id or args.video.stem
            frames = gesture_tracking.run(args.video, recording, args.output, args.model)
        gestures, style = run(frames, args.output, args.recording_id)
    except (OSError, ValueError) as error:
        parser.exit(1, f"Gesture analysis failed: {error}\n")

    overall = style[-1]
    rate = overall["gestures_per_min"]
    print(f"{len(gestures)} gestures, {0 if np.isnan(rate) else rate:.1f} per minute, "
          f"dominant arm: {overall['dominant_arm'] or '-'}")
    for g in gestures[:8]:
        print("  " + g["message"])
    if len(gestures) > 8:
        print(f"  ... {len(gestures) - 8} more in gesture_events.csv")
    print(f"Saved in {args.output}")


if __name__ == "__main__":
    main()
