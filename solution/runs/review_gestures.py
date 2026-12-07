"""Speaker's normal gesture style, and the talk segments where the style changes.

  python review_gestures.py baseline <normal gesture_style.csv> <normal.json>
      Saves the speaker's usual style (the "all" row of the normal video): gestures per minute,
      size, arm use, share of beat-like and repeated gestures. This is the personal signature.

  python review_gestures.py events <talk gesture_style.csv> <normal.json> <gesture_review.csv>
      Compares every 30 s segment of a talk with that signature and writes the segments that
      differ, in the same columns as body_events.csv and face_events.csv.
"""
import argparse
import csv
import json
from pathlib import Path

MIN_TRACKED_S = 15      # a segment needs this much tracked time to be compared
MIN_NORMAL_GESTURES = 5  # fewer in the normal video = the signature is not reliable
RATIO = 1.5             # rate / size changes: at least 1.5x more or 1.5x less than normal
SHARE_CHANGE = 0.3      # share changes (beat-like, high, repeated): at least 30 points
EVENT_COLUMNS = ["recording_id", "start_ms", "end_ms", "event", "side", "value", "usual", "message"]
SIGNATURE = ["gestures_per_min", "time_gesturing", "mean_amplitude", "mean_duration_s", "mean_peak_speed",
             "share_left", "share_right", "share_both", "share_high", "share_repeated", "share_beat_like"]


def read_style(path):
    with Path(path).open(encoding="utf-8-sig", newline="") as file:
        return list(csv.DictReader(file))


def value(row, name):
    return float(row[name]) if row.get(name) not in ("", None) else None


def make_baseline(style_csv, destination):
    rows = [row for row in read_style(style_csv) if row["segment"] == "all"]
    if not rows:
        raise ValueError(f"{style_csv} has no 'all' row")
    row = rows[0]
    baseline = {name: value(row, name) for name in SIGNATURE}
    baseline["dominant_arm"] = row["dominant_arm"]
    baseline["gestures"] = int(row["gestures"])
    baseline["tracked_s"] = value(row, "tracked_s")
    baseline["recording_id"] = row["recording_id"]
    if baseline["gestures"] < MIN_NORMAL_GESTURES:
        print(f"Warning: only {baseline['gestures']} gestures in the normal video, the signature is weak.")
    Path(destination).parent.mkdir(parents=True, exist_ok=True)
    Path(destination).write_text(json.dumps(baseline, indent=2) + "\n", encoding="utf-8")
    return baseline


def compare(row, normal):
    """Yield (event, side, value, usual, message) for one segment."""
    rate, usual_rate = value(row, "gestures_per_min"), normal.get("gestures_per_min")
    if rate is not None and usual_rate:
        if rate >= RATIO * usual_rate:
            yield "more_gestures", "", rate, usual_rate, f"{rate:.0f} gestures/min, normal is {usual_rate:.0f}"
        elif rate <= usual_rate / RATIO:
            yield "fewer_gestures", "", rate, usual_rate, f"{rate:.0f} gestures/min, normal is {usual_rate:.0f}"

    size, usual_size = value(row, "mean_amplitude"), normal.get("mean_amplitude")
    if size is not None and usual_size:
        if size >= RATIO * usual_size:
            yield "bigger_gestures", "", size, usual_size, f"gestures {size / usual_size:.1f}x bigger than normal"
        elif size <= usual_size / RATIO:
            yield "smaller_gestures", "", size, usual_size, f"gestures {usual_size / size:.1f}x smaller than normal"

    for name, label, text in [("share_beat_like", "beat_change", "beat-like gestures"),
                              ("share_high", "height_change", "gestures above the shoulders"),
                              ("share_repeated", "repetition_change", "repeated gestures")]:
        now, usual = value(row, name), normal.get(name)
        if now is not None and usual is not None and abs(now - usual) >= SHARE_CHANGE:
            side = "more" if now > usual else "less"
            yield label, side, now, usual, f"{now:.0%} {text}, normal is {usual:.0%}"

    arm, usual_arm = row.get("dominant_arm", ""), normal.get("dominant_arm", "")
    if arm and usual_arm and arm != usual_arm and int(row["gestures"]) >= 4:
        yield "arm_change", arm, None, None, f"mostly {arm} arm, normally {usual_arm}"


def write_events(style_csv, baseline_json, destination):
    normal = json.loads(Path(baseline_json).read_text(encoding="utf-8"))
    events = []
    for row in read_style(style_csv):
        if row["segment"] == "all" or (value(row, "tracked_s") or 0) < MIN_TRACKED_S:
            continue
        start, end = int(float(row["start_ms"])), int(float(row["end_ms"]))
        for event, side, now, usual, text in compare(row, normal):
            when = f"{start // 60000:02d}:{start % 60000 // 1000:02d}-{end // 60000:02d}:{end % 60000 // 1000:02d}"
            events.append({"recording_id": row["recording_id"], "start_ms": start, "end_ms": end, "event": event,
                           "side": side, "value": "" if now is None else round(now, 4),
                           "usual": "" if usual is None else round(usual, 4), "message": f"{when} {text}"})
    with Path(destination).open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=EVENT_COLUMNS)
        writer.writeheader()
        writer.writerows(events)
    return events


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)
    normal = commands.add_parser("baseline")
    normal.add_argument("style", type=Path)
    normal.add_argument("output", type=Path)
    review = commands.add_parser("events")
    review.add_argument("style", type=Path)
    review.add_argument("baseline", type=Path)
    review.add_argument("output", type=Path)
    args = parser.parse_args()
    try:
        if args.command == "baseline":
            result = make_baseline(args.style, args.output)
            print(f"Normal style saved: {result['gestures']} gestures, "
                  f"{result['gestures_per_min'] or 0:.1f} per minute, dominant arm {result['dominant_arm'] or '-'}")
        else:
            result = write_events(args.style, args.baseline, args.output)
            print(f"{len(result)} style changes compared with normal")
            for event in result:
                print("  " + event["message"])
    except (OSError, ValueError, KeyError) as error:
        parser.exit(1, f"Gesture review failed: {error}\n")


if __name__ == "__main__":
    main()
