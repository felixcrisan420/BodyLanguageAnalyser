"""Build a speaker baseline and identify reviewable changes in a talk."""

import argparse
import csv
import json
from pathlib import Path
from statistics import median


MIN_VALID = 0.5
MIN_DURATION_MS = 2000
SIGNALS = {
    "head_yaw_deg": (20, "head_turn", "Head turned from normal"),
    "head_pitch_deg": (15, "head_pitch_change", "Head pitch moved from normal"),
    "gaze_horizontal_rad": (0.25, "horizontal_gaze_change", "Horizontal gaze moved from normal"),
    "gaze_vertical_rad": (0.25, "vertical_gaze_change", "Vertical gaze moved from normal"),
}
EVENT_COLUMNS = ("recording_id", "start_ms", "end_ms", "event", "side", "value", "usual", "message")


def read_windows(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def make_baseline(path, destination):
    rows = read_windows(path)
    baseline = {}
    for signal in SIGNALS:
        values = [float(row[f"{signal}_mean"]) for row in rows
                  if row[f"{signal}_mean"] and float(row[f"{signal}_valid"]) >= MIN_VALID]
        if values:
            baseline[signal] = median(values)
    if not baseline:
        raise ValueError("The normal recording has no usable face windows.")
    with destination.open("x", encoding="utf-8", newline="\n") as stream:
        stream.write(json.dumps(baseline, indent=2) + "\n")
    return baseline


def find_window_events(row, baseline):
    valid = float(row["face_tracking_valid"])
    if valid < MIN_VALID:
        yield ("face_not_tracked", ""), (valid, None, "Low face tracking coverage")
        return

    for signal, (limit, label, description) in SIGNALS.items():
        cell = row[f"{signal}_mean"]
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


def write_events(windows, baseline_path, destination):
    baseline = json.loads(baseline_path.read_text(encoding="utf-8"))
    events = build_events(read_windows(windows), baseline)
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
    review = commands.add_parser("events")
    review.add_argument("windows", type=Path)
    review.add_argument("baseline", type=Path)
    review.add_argument("output", type=Path)
    args = parser.parse_args()
    try:
        if args.command == "baseline":
            result = make_baseline(args.windows, args.output)
            print(f"Saved normal values for {len(result)} face signals.")
        else:
            result = write_events(args.windows, args.baseline, args.output)
            print(f"Saved {len(result)} review events.")
    except (OSError, ValueError, KeyError) as error:
        parser.exit(1, f"Face review failed: {error}\n")


if __name__ == "__main__":
    main()
