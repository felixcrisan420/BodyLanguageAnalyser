import csv
from pathlib import Path

EXPECTED = {  # scripted step (record_persona.STEPS): the channel events that show it
    "fast_hand": [("body", ["fast_hand"]), ("gestures", ["gesture"])],
    "still_hands": [("body", ["still_hands"])],
    "lean_left": [("body", ["lean_left"])],
    "lean_right": [("body", ["lean_right"])],
    "lean_forward": [("body", ["lean_forward"])],
    "lean_back": [("body", ["lean_back"])],
    "not_tracked": [("body", ["not_tracked"])],
    "turn_head_left": [("face", ["head_turn"])],
    "turn_head_right": [("face", ["head_turn"])],
    "look_down": [("face", ["head_pitch_change", "vertical_gaze_change"])],
    "tilt_head": [("face", ["head_tilt"])],
    "raise_eyebrows": [("face", ["brow_raise"])],
    "cover_face": [("face", ["face_not_tracked"])],
    "higher_pitch": [("voice", ["higher_pitch"])],
    "lower_pitch": [("voice", ["lower_pitch"])],
    "louder": [("voice", ["louder"])],
    "quieter": [("voice", ["quieter"])],
    "silence": [("voice", ["long_pause"])],
}
ANALYSED = {  # a channel counts as analysed when its file is there
    "body": "body_events.csv",
    "gestures": "gesture/gesture_events.csv",
    "face": "face/face_events.csv",
    "voice": "voice/voice_events.csv",
}
COLUMNS = ["step", "start_ms", "end_ms", "channel", "result", "found"]


def clock(ms):
    seconds = int(ms // 1000)
    return f"{seconds // 60:02d}:{seconds % 60:02d}"


def read(path):
    with open(path, newline="", encoding="utf-8") as file:
        return list(csv.DictReader(file))


def read_events(folder):  # all_events.csv has every channel, single gestures included
    events = []
    if (folder / "all_events.csv").exists():
        for row in read(folder / "all_events.csv"):
            events.append({"channel": row["channel"], "event": row["event"],
                           "start_ms": float(row["start_ms"]), "end_ms": float(row["end_ms"])})
    return events


def overlaps(event, start, end):
    return event["start_ms"] < end and event["end_ms"] > start


def check(folder, timeline):
    folder = Path(folder)
    events = read_events(folder)
    analysed = {channel for channel, path in ANALYSED.items() if (folder / path).exists()}
    rows = []
    extra = {"body": 0, "face": 0, "voice": 0}
    print(f"Scripted steps against the events in {folder}:")
    for step in read(timeline):
        start, end = float(step["start_s"]) * 1000, float(step["end_s"]) * 1000
        if step["event"] == "none":  # talking normally: events here are false alarms
            for event in events:
                if event["channel"] in extra and overlaps(event, start, end):
                    extra[event["channel"]] += 1
            continue
        if step["event"] not in EXPECTED:
            print(f"  {clock(start)}-{clock(end)} {step['event']}: no expected events for this step, not checked")
            continue
        for channel, kinds in EXPECTED[step["event"]]:
            found = [e for e in events if e["channel"] == channel and e["event"] in kinds and overlaps(e, start, end)]
            result = "not analysed" if channel not in analysed else "found" if found else "missed"
            names = ", ".join(sorted({e["event"] for e in found}))
            rows.append({"step": step["event"], "start_ms": round(start), "end_ms": round(end), "channel": channel,
                         "result": result, "found": names})
            print(f"  {clock(start)}-{clock(end)} {step['event']:16s} {channel:9s} {result}"
                  + (f" ({names})" if names else ""))

    print("Found per channel:")
    for channel in ANALYSED:
        mine = [row for row in rows if row["channel"] == channel]
        if not mine:
            continue
        if channel not in analysed:
            print(f"  {channel:9s} not analysed")
        else:
            print(f"  {channel:9s} {sum(row['result'] == 'found' for row in mine)} of {len(mine)} steps")
    print("Events while talking normally (false alarms): "
          + ", ".join(f"{channel} {count}" for channel, count in extra.items() if channel in analysed))

    with open(folder / "script_check.csv", "w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=COLUMNS)
        writer.writeheader()
        writer.writerows(rows)
    print(f"Saved in: {folder / 'script_check.csv'}")
    return True
