"""Build a speaker baseline and identify reviewable changes in a talk.

Head turns, pitch and gaze (Darius) and, from face_frames.csv, head tilts, eyebrow raises and blink rate,
the facial events listed in the paper (section 3.1, step 2).
"""

import argparse
import csv
import json
import math
from pathlib import Path
from statistics import median


MIN_VALID = 0.5
MIN_DURATION_MS = 2000
SIGNALS = {
    "head_yaw_deg": (20, "head_turn", "Head turned from normal"),
    "head_pitch_deg": (15, "head_pitch_change", "Head pitch moved from normal"),
    "head_roll_deg": (15, "head_tilt", "Head tilted towards a shoulder from normal"),
    "gaze_horizontal_rad": (0.25, "horizontal_gaze_change", "Horizontal gaze moved from normal"),
    "gaze_vertical_rad": (0.25, "vertical_gaze_change", "Vertical gaze moved from normal"),
}
EVENT_COLUMNS = ("recording_id", "start_ms", "end_ms", "event", "side", "value", "usual", "message")
BROWS = ("AU01_c", "AU02_c")  # inner and outer brow raiser, OpenFace presence (0 or 1 per frame)
BROW_MIN_MS = 300  # an eyebrow raise has to last this long
BROW_MERGE_MS = 200  # raises closer together than this are one raise
BLINK = "AU45_c"  # blink presence
BLINK_MAX_MS = 500  # eyes closed for longer than this is not counted as a blink
SEGMENT_MS = 30000  # blink rate is compared per 30 s segment, like the gesture style
BLINK_RATIO = 1.5  # at least 1.5x more or 1.5x fewer blinks per minute than normal
MIN_TRACKED_MS = 15000  # a segment, or the normal video, needs this much tracked face time


def read_windows(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def make_baseline(path, destination, frames=None):
    rows = read_windows(path)
    baseline = {}
    for signal in SIGNALS:
        values = [float(row[f"{signal}_mean"]) for row in rows
                  if row[f"{signal}_mean"] and float(row[f"{signal}_valid"]) >= MIN_VALID]
        if values:
            baseline[signal] = median(values)
    if not baseline:
        raise ValueError("The normal recording has no usable face windows.")
    if frames is not None:
        baseline.update(action_rates(read_windows(frames)))
    with destination.open("x", encoding="utf-8", newline="\n") as stream:
        stream.write(json.dumps(baseline, indent=2) + "\n")
    return baseline


def find_window_events(row, baseline):
    valid = float(row["face_tracking_valid"])
    if valid < MIN_VALID:
        yield ("face_not_tracked", ""), (valid, None, "Low face tracking coverage")
        return

    for signal, (limit, label, description) in SIGNALS.items():
        cell = row.get(f"{signal}_mean", "")
        if signal not in baseline or not cell or float(row[f"{signal}_valid"]) < MIN_VALID:
            continue
        value = float(cell)
        usual = baseline[signal]
        deviation = value - usual
        if abs(deviation) >= limit:
            side = "positive" if deviation > 0 else "negative"
            yield (label, side), (value, usual, description)


def build_events(rows, baseline):
    active = {}
    finished = []
    previous_end = None
    recording = None

    for row in rows:
        start_ms, end_ms = int(row["start_ms"]), int(row["end_ms"])
        if recording != row["recording_id"] or start_ms != previous_end:
            finished.extend(active.values())
            active.clear()
        recording = row["recording_id"]
        previous_end = end_ms
        detections = dict(find_window_events(row, baseline))
        for key in list(active):
            if key not in detections:
                finished.append(active.pop(key))
        for (event, side), (value, usual, message) in detections.items():
            key = (event, side)
            if key not in active:
                active[key] = dict(recording_id=recording, start_ms=start_ms, end_ms=end_ms,
                                   event=event, side=side, value=value, usual=usual, message=message)
            else:
                item = active[key]
                item["end_ms"] = end_ms
                if usual is None:
                    item["value"] = min(value, item["value"])
                elif abs(value - usual) > abs(item["value"] - usual):
                    item["value"] = value

    finished.extend(active.values())
    sustained = [event for event in finished if event["end_ms"] - event["start_ms"] >= MIN_DURATION_MS]
    return sorted(sustained, key=lambda event: (event["recording_id"], event["start_ms"], event["event"]))


def clock(ms):
    seconds = int(ms // 1000)
    return f"{seconds // 60:02d}:{seconds % 60:02d}"


def frame_step(rows):
    times = [float(row["timestamp_ms"]) for row in rows if row["timestamp_ms"]]
    gaps = [later - earlier for earlier, later in zip(times, times[1:]) if later > earlier]
    return median(gaps) if gaps else 0.0


def presence_runs(rows, columns):
    """[start_ms, end_ms) of each stretch of frames where one of the columns is 1. A frame without a value ends it."""
    runs = []
    start = last = None
    for row in rows:
        if not row["timestamp_ms"]:
            continue
        ms = float(row["timestamp_ms"])
        present = any(row.get(column) and float(row[column]) >= 0.5 for column in columns)
        if present and start is None:
            start = ms
        elif not present and start is not None:
            runs.append((start, ms))
            start = None
        last = ms
    if start is not None:
        runs.append((start, last + frame_step(rows)))
    return runs


def brow_raises(rows):
    raises = []
    for start, end in presence_runs(rows, BROWS):
        if raises and start - raises[-1][1] < BROW_MERGE_MS:
            raises[-1] = (raises[-1][0], end)
        else:
            raises.append((start, end))
    return [(start, end) for start, end in raises if end - start >= BROW_MIN_MS]


def blinks(rows):
    return [start for start, end in presence_runs(rows, [BLINK]) if end - start <= BLINK_MAX_MS]


def tracked_ms(rows, start=-math.inf, end=math.inf):
    """Time with a face measurement (a blink value), from start to end."""
    count = sum(1 for row in rows if row["timestamp_ms"] and row.get(BLINK)
                and start <= float(row["timestamp_ms"]) < end)
    return count * frame_step(rows)


def action_rates(rows):
    tracked = tracked_ms(rows)
    if tracked < MIN_TRACKED_MS:
        return {}
    minutes = tracked / 60000
    return {"blinks_per_min": len(blinks(rows)) / minutes, "brow_raises_per_min": len(brow_raises(rows)) / minutes}


def action_events(rows, baseline):
    """Each eyebrow raise, and the 30 s segments whose blink rate differs from the normal rate."""
    recording = rows[0]["recording_id"] if rows else ""
    events = []
    for start, end in brow_raises(rows):
        seconds = (end - start) / 1000
        events.append(dict(recording_id=recording, start_ms=int(start), end_ms=int(end), event="brow_raise",
                           side="", value=round(seconds, 2), usual=None,
                           message=f"{clock(start)}-{clock(end)} eyebrows raised for {seconds:.1f} s"))
    usual = baseline.get("blinks_per_min")
    times = [float(row["timestamp_ms"]) for row in rows if row["timestamp_ms"]]
    if not usual or not times:
        return events
    starts = blinks(rows)
    segment = math.floor(times[0] / SEGMENT_MS) * SEGMENT_MS
    while segment <= times[-1]:
        end = segment + SEGMENT_MS
        tracked = tracked_ms(rows, segment, end)
        if tracked >= MIN_TRACKED_MS:
            rate = sum(segment <= blink < end for blink in starts) / (tracked / 60000)
            kind = "more_blinks" if rate >= BLINK_RATIO * usual else "fewer_blinks" if rate <= usual / BLINK_RATIO else ""
            if kind:
                events.append(dict(recording_id=recording, start_ms=segment, end_ms=end, event=kind, side="",
                                   value=round(rate, 2), usual=round(usual, 2),
                                   message=f"{clock(segment)}-{clock(end)} {rate:.0f} blinks per minute, "
                                           f"normal is {usual:.0f}"))
        segment = end
    return events


def write_events(windows, baseline_path, destination, frames=None):
    baseline = json.loads(baseline_path.read_text(encoding="utf-8")) if baseline_path else {}
    events = build_events(read_windows(windows), baseline)
    if frames is not None:
        events = sorted(events + action_events(read_windows(frames), baseline),
                        key=lambda event: (event["recording_id"], event["start_ms"], event["event"]))
    with destination.open("x", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=EVENT_COLUMNS)
        writer.writeheader()
        writer.writerows(events)
    return events


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    normal = commands.add_parser("baseline")
    normal.add_argument("windows", type=Path)
    normal.add_argument("output", type=Path)
    normal.add_argument("--frames", type=Path, help="face_frames.csv: adds the normal blink and eyebrow-raise rates")
    review = commands.add_parser("events")
    review.add_argument("windows", type=Path)
    review.add_argument("baseline", type=Path)
    review.add_argument("output", type=Path)
    review.add_argument("--frames", type=Path, help="face_frames.csv: adds eyebrow raises and blink-rate changes")
    args = parser.parse_args()
    try:
        if args.command == "baseline":
            result = make_baseline(args.windows, args.output, args.frames)
            print(f"Saved normal values for {len(result)} face signals.")
        else:
            result = write_events(args.windows, args.baseline, args.output, args.frames)
            print(f"Saved {len(result)} review events.")
    except (OSError, ValueError, KeyError) as error:
        parser.exit(1, f"Face review failed: {error}\n")


if __name__ == "__main__":
    main()
