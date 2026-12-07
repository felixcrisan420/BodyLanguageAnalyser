import csv
import os
import re
from pathlib import Path

import join_windows

WINDOWS = [  # (name, file in the talk's results folder); the body windows come first, they are the video timeline
    ("body", "body_windows.csv"),
    ("gesture", "gesture/gesture_windows.csv"),
    ("face", "face/face_windows.csv"),
    ("voice", "voice/voice_windows.csv"),
]
EVENTS = [  # (channel, events file), all four use the same columns
    ("body", "body_events.csv"),
    ("gestures", "gesture/gesture_review.csv"),
    ("face", "face/face_events.csv"),
    ("voice", "voice/voice_events.csv"),
]
COLUMNS = ["recording_id", "channel", "start_ms", "end_ms", "event", "side", "value", "usual", "message"]
TIME = re.compile(r"\d\d:\d\d")  # messages start with their time, e.g. "01:27-01:28 ..."


def clock(ms):
    seconds = int(ms // 1000)
    return f"{seconds // 60:02d}:{seconds % 60:02d}"


def replace_if_changed(new, path):
    """Keep the old file, and its date, when nothing changed: the events video is then not made again."""
    if path.exists() and path.read_bytes() == new.read_bytes():
        new.unlink()
        return False
    os.replace(new, path)
    return True


def read_gestures(folder):
    """Every single gesture as an event (gesture_review.csv only has the 30 s style changes)."""
    path = folder / "gesture/gesture_events.csv"
    if not path.exists():
        return []
    return [{"recording_id": row["recording_id"], "channel": "gestures", "start_ms": row["start_ms"],
             "end_ms": row["end_ms"], "event": "gesture", "side": row["arm"], "value": row["amplitude"],
             "usual": "", "message": row["message"]} for row in join_windows.read(path)]


def read_events(folder):
    events = read_gestures(folder)
    for channel, path in EVENTS:
        if not (folder / path).exists():
            continue
        for row in join_windows.read(folder / path):
            start, end = float(row["start_ms"]), float(row["end_ms"])
            message = row["message"]
            if not TIME.match(message):  # the face events have no time in front
                message = f"{clock(start)}-{clock(end)} {message}"
            events.append({**{name: row.get(name, "") for name in COLUMNS}, "channel": channel, "message": message})
    order = [channel for channel, path in EVENTS]
    return sorted(events, key=lambda e: (float(e["start_ms"]), order.index(e["channel"]), e["event"]))


def combine(folder):
    folder = Path(folder)
    if not (folder / "body_windows.csv").exists():
        print(f"No body results in {folder}: analyse the body first (its windows are the timeline).")
        return False
    tables = []
    for name, path in WINDOWS:
        if (folder / path).exists():
            tables.append((name, join_windows.read(folder / path)))
        else:
            print(f"{name}: not analysed, its columns are left out")
    join_windows.join(tables, folder / "combined_windows.csv")

    events = read_events(folder)
    with open(folder / "all_events.new.csv", "w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=COLUMNS)
        writer.writeheader()
        writer.writerows(events)
    changed = replace_if_changed(folder / "all_events.new.csv", folder / "all_events.csv")
    counts = {channel: sum(e["channel"] == channel for e in events) for channel, path in EVENTS}
    print(f"{'Saved' if changed else 'Unchanged'} {folder / 'all_events.csv'}: {len(events)} events ("
          + ", ".join(f"{channel} {count}" for channel, count in counts.items()) + ")")
    return True
