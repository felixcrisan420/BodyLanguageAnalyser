import csv
import json
from pathlib import Path

MIN_COVERAGE = 0.5  # a window needs audio for at least half of its length
MIN_VOICED = 0.2  # pitch and loudness are compared only when at least this share of the window is voiced
PITCH_ST = 3.0  # pitch at least this many semitones above or below normal (not tuned: 2 marked 8 per minute in talk1)
LOUD_RATIO = 1.5  # voiced loudness at least 1.5x more or 1.5x less than normal
MIN_DURATION_MS = 2000  # a pitch, loudness or missing-audio change has to last this long (like the face events)
LONG_PAUSE_MS = 2000  # pauses at least this long are events
TRIM_S = 3  # ignore the first and last seconds (starting and stopping the recording), like the body events
EVENT_COLUMNS = ["recording_id", "start_ms", "end_ms", "event", "side", "value", "usual", "message"]


def number(text):
    return float(text) if text not in ("", None) else None


def clock(ms):
    seconds = int(ms // 1000)
    return f"{seconds // 60:02d}:{seconds % 60:02d}"


def hertz(semitones):
    return 27.5 * 2 ** (semitones / 12)  # eGeMAPS pitch is in semitones above 27.5 Hz


def read_csv(path):
    with open(path, newline="", encoding="utf-8") as file:
        return list(csv.DictReader(file))


def window_changes(row, pitch_base, loudness_base):
    coverage = number(row["voice_audio_coverage"]) or 0.0
    if coverage < MIN_COVERAGE:
        return [("no_audio", coverage)]
    if (number(row["voice_voiced_fraction"]) or 0.0) < MIN_VOICED:
        return []
    found = []
    delta = number(row["voice_pitch_delta_semitones"])
    if delta is not None and pitch_base is not None:
        if delta >= PITCH_ST:
            found.append(("higher_pitch", pitch_base + delta))
        elif delta <= -PITCH_ST:
            found.append(("lower_pitch", pitch_base + delta))
    delta = number(row["voice_loudness_delta"])
    if delta is not None and loudness_base:
        ratio = (loudness_base + delta) / loudness_base
        if ratio >= LOUD_RATIO:
            found.append(("louder", loudness_base + delta))
        elif ratio <= 1 / LOUD_RATIO:
            found.append(("quieter", loudness_base + delta))
    return found


def describe(kind, start, end, value, pitch_base, loudness_base, word):
    when = f"{clock(start)}-{clock(end)}"
    if kind == "no_audio":
        return f"{when} no audio, the voice is unknown here"
    if kind in ["higher_pitch", "lower_pitch"]:
        direction = "higher" if kind == "higher_pitch" else "lower"
        return (f"{when} pitch {abs(value - pitch_base):.1f} semitones {direction} than {word} "
                f"({hertz(value):.0f} Hz, {word} {hertz(pitch_base):.0f} Hz)")
    if kind == "louder":
        return f"{when} voice {value / loudness_base:.1f}x louder than {word}"
    return f"{when} voice {loudness_base / max(value, 1e-9):.1f}x quieter than {word}"


def build_events(windows, pauses, summary, word):
    if not windows:
        return []
    recording = windows[0]["recording_id"]
    pitch_base = summary.get("baseline_pitch_semitones")
    loudness_base = summary.get("baseline_loudness")
    first = int(windows[0]["start_ms"]) + TRIM_S * 1000
    last = int(windows[-1]["end_ms"]) - TRIM_S * 1000
    usual = {"no_audio": None, "higher_pitch": pitch_base, "lower_pitch": pitch_base,
             "louder": loudness_base, "quieter": loudness_base}

    finished = []
    running = {}
    previous_end = None
    for row in windows:
        start, end = int(row["start_ms"]), int(row["end_ms"])
        found = {}
        if first <= start and end <= last:
            found = dict(window_changes(row, pitch_base, loudness_base))
        if start != previous_end:  # windows are missing: nothing runs across the gap
            finished += running.values()
            running = {}
        previous_end = end
        for kind in list(running):
            if kind not in found:
                finished.append(running.pop(kind))
        for kind, value in found.items():
            if kind in running:
                running[kind]["end_ms"] = end
                running[kind]["values"].append(value)
            else:
                running[kind] = {"start_ms": start, "end_ms": end, "event": kind, "values": [value]}
    finished += running.values()

    events = []
    for item in finished:
        if item["end_ms"] - item["start_ms"] < MIN_DURATION_MS:
            continue
        kind = item["event"]
        value = sum(item["values"]) / len(item["values"])
        events.append({"recording_id": recording, "start_ms": item["start_ms"], "end_ms": item["end_ms"],
                       "event": kind, "side": "", "value": round(value, 4),
                       "usual": "" if usual[kind] is None else round(usual[kind], 4),
                       "message": describe(kind, item["start_ms"], item["end_ms"], value, pitch_base, loudness_base,
                                           word)})

    for pause in pauses:
        start, end = float(pause["start_ms"]), float(pause["end_ms"])
        if end - start >= LONG_PAUSE_MS and first <= start and end <= last:
            events.append({"recording_id": recording, "start_ms": round(start), "end_ms": round(end),
                           "event": "long_pause", "side": "", "value": round((end - start) / 1000, 2), "usual": "",
                           "message": f"{clock(start)}-{clock(end)} pause of {(end - start) / 1000:.1f} s"})
    return sorted(events, key=lambda event: (event["start_ms"], event["event"]))


def write_events(folder, destination, word="normal"):
    folder = Path(folder)
    summary = json.loads((folder / "voice_summary.json").read_text(encoding="utf-8"))
    events = build_events(read_csv(folder / "voice_windows.csv"), read_csv(folder / "voice_pauses.csv"), summary, word)
    with open(destination, "w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=EVENT_COLUMNS)
        writer.writeheader()
        writer.writerows(events)
    return events
