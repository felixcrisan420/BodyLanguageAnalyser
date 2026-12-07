import csv
import ctypes
import json
import os
import sys
import time
from pathlib import Path

import cv2  # before av, otherwise windows hang in WSL
import av
import numpy as np
import sounddevice as sd

import arbee_body as ab
import project
import record_persona

VIDEO = "data/personas/F01/talks/talk1.mp4"  # the video to show events for
PERSONA = "F01"  # the same PERSONA that the analysis used for this video
OUTPUT = project.RESULTS  # where the analysis saved the CSVs
SHOW = True  # open the player after making the events video
REMAKE = False  # make the events video again even if it is up to date
FULLSCREEN = False  # start the player in full screen (the Full screen button or F switches it any time)
SOUND = True  # play the talk's sound in the player (M or the Sound button mutes it)
SOUND_RATE = record_persona.SAMPLE_RATE  # sound samples per second, the same as the recorder's
VIDEO_BOX = (960, 540)  # the video is made smaller to fit this box (top left)
SIDE = 480  # width of the column on the right: the list of all events, then the voice graph
LIST_HEIGHT = 330  # height of the events list (the voice graph gets the rest of the box height)
LIST_ROWS = 12  # events shown in the list at a time
PANEL = 300  # height of the panel at the bottom: one bar per channel and what happens now (even, for the encoder)
HINT_HEIGHT = 22  # the strip at the very bottom of the player with the keys
LIST_TOP = 37  # the first row of the events list
ROW_HEIGHT = 22
WHEEL_ROWS = 3  # rows the events list moves for one step of the mouse wheel
LANES = ["body", "gestures", "face", "voice"]  # one timeline bar per channel, top to bottom
LANE_TOP = 12  # top of the first bar in the panel
LANE_HEIGHT = 16
LANE_GAP = 6
BAR_LEFT = 100  # the bars start here, the channel names are on their left
VOICE_BACK_MS = 6000  # the voice graph shows this much before now...
VOICE_AHEAD_MS = 1000  # ...and this much after
TRAIL_MS = 600  # during a gesture, the last 0.6 s of the wrist's path is drawn
FREQUENT = ["gesture", "brow_raise"]  # many of these: shown in the bars and the list, skipped by N/P and the pictures
JUMP_MS = 5000  # how far the arrow keys jump
SHEET_MAX = 60  # at most this many pictures in events_sheet.jpg

CHANNEL_COLORS = {"body": (0, 140, 255), "gestures": (70, 200, 70), "face": (240, 170, 40), "voice": (210, 80, 220)}
KIND_COLORS = {  # shades of the channel colour for some kinds of events (colours are blue, green, red)
    "still_hands": (0, 200, 255),
    "lean_left": (0, 90, 200),
    "lean_right": (0, 90, 200),
    "lean_forward": (40, 110, 230),
    "lean_back": (40, 110, 230),
    "brow_raise": (255, 215, 130),
    "more_blinks": (200, 120, 30),
    "fewer_blinks": (200, 120, 30),
    "louder": (240, 150, 255),
    "quieter": (240, 150, 255),
    "long_pause": (150, 60, 140),
    "not_tracked": (150, 150, 150),
    "face_not_tracked": (150, 150, 150),
    "no_audio": (150, 150, 150),
}
ARM_COLORS = {"left": (150, 240, 150), "right": (40, 150, 40), "both": (110, 210, 170)}  # single gestures by arm
HAND_COLOR = (150, 240, 150)
FACE_LINES = [(0, 17, False), (17, 22, False), (22, 27, False), (27, 31, False), (31, 36, False),
              (36, 42, True), (42, 48, True), (48, 60, True)]  # OpenFace's 68 points: jaw, brows, nose, eyes, lips
FINGERTIPS = [4, 8, 12, 16, 20]

LABELS = {
    "fast_hand": "FAST HAND",
    "still_hands": "STILL HANDS",
    "lean_left": "LEAN",
    "lean_right": "LEAN",
    "lean_forward": "LEAN",
    "lean_back": "LEAN",
    "not_tracked": "NOT TRACKED",
}

LEAN_NOTE = ("ARBEE: no body feature, posture included, predicted perceived valence, dominance or the emotion categories "
             "(R2 < 0.02); only energy (arousal) went with movement.")
HEAD_NOTE = ("OpenFace 2.0 head pose error: 2.6-3.2 deg. ARBEE: the face alone predicted perceived emotion almost as "
             "well as the whole body.")
GAZE_NOTE = "OpenFace 2.0 gaze error: about 9 deg. A gaze estimate is a likely looking direction, not eye contact."
STYLE_NOTE = "Mix-StAGE: every speaker has an own gesture style; in this segment it differs from the normal style."
NOTES = {  # what the papers found for each kind of change, shown under the events (body events carry their own)
    "lean_left": LEAN_NOTE,
    "lean_right": LEAN_NOTE,
    "lean_forward": LEAN_NOTE,
    "lean_back": LEAN_NOTE,
    "gesture": ("Co-speech gestures can be beats, iconic, metaphoric or emblematic (McNeill, in Mix-StAGE); "
                "these rules find candidates, the type is checked in the video."),
    "beat": "Beat-like: short and small. Beats mark the rhythm of speech (McNeill), a candidate for emphasis.",
    "more_gestures": "Mix-StAGE: gesture frequency is a style attribute that viewers can see.",
    "fewer_gestures": "Mix-StAGE: gesture frequency is a style attribute that viewers can see.",
    "arm_change": "Mix-StAGE: the primary arm is a style attribute that viewers can see.",
    "bigger_gestures": STYLE_NOTE,
    "smaller_gestures": STYLE_NOTE,
    "height_change": STYLE_NOTE,
    "repetition_change": STYLE_NOTE,
    "beat_change": STYLE_NOTE,
    "head_turn": HEAD_NOTE,
    "head_pitch_change": HEAD_NOTE,
    "head_tilt": HEAD_NOTE,
    "horizontal_gaze_change": GAZE_NOTE,
    "vertical_gaze_change": GAZE_NOTE,
    "brow_raise": ("AU1 + AU2, inner and outer brow raiser (OpenFace 2.0). OpenFace: facial expressions reveal intent "
                   "and express emotion."),
    "more_blinks": "AU45, blink (OpenFace 2.0). What a change in blink rate means needs labelled data.",
    "fewer_blinks": "AU45, blink (OpenFace 2.0). What a change in blink rate means needs labelled data.",
    "higher_pitch": "GeMAPS: pitch and loudness are the most consistent voice cues to arousal (perceived energy).",
    "lower_pitch": "GeMAPS: pitch and loudness are the most consistent voice cues to arousal (perceived energy).",
    "louder": "GeMAPS: loudness is a cue to arousal; arousal goes with quick, a peaceful character with slow gestures.",
    "quieter": "GeMAPS: loudness is a cue to arousal; arousal goes with quick, a peaceful character with slow gestures.",
    "long_pause": "GeMAPS: pauses are unvoiced stretches; rhythm cues such as speaking rate go with valence.",
}
FINDINGS = [  # F in the player: what each paper's tests found
    ("body", "Body - ARBEE (Luo et al.): movie clips rated by viewers", [
        "Mean hand acceleration alone explained 10% of perceived arousal (R2 0.101);",
        "hand speed, shoulder and elbow acceleration and hand jerk also went with arousal.",
        "No body feature predicted valence, dominance or the 26 categories (R2 < 0.02).",
        "Recognised best: affection, happiness, pleasure, excitement, sadness, anger, pain."]),
    ("gestures", "Gestures - Mix-StAGE (Ahuja et al.): talk show hosts, lecturers", [
        "Viewers can see four style attributes: gesture frequency, primary arm,",
        "body orientation, sitting or standing. Gestures can be beats (rhythm),",
        "iconic, metaphoric or emblematic (McNeill). Generated: PCK 0.40, mode F1 0.33."]),
    ("face", "Face - OpenFace 2.0 (Baltrusaitis et al.) and ARBEE", [
        "Errors: head pose 2.6 deg (BU), gaze 9.1 deg (MPIIGaze); AU intensity r 0.59 (DISFA).",
        "ARBEE: the face alone predicted perceived emotion almost as well as the whole",
        "body (mAP 16.2% vs 17.0%). The best raters judged valence best (R2 0.48)."]),
    ("voice", "Voice - GeMAPS (Eyben et al.): six emotional speech databases", [
        "Pitch (F0) and loudness are the most consistent cues to vocal arousal;",
        "spectral shape and speaking rate are cues to valence.",
        "eGeMAPS: 79.7% on binary arousal, 66.4% on binary valence (chance 50%)."]),
]
FINDINGS_NOTE = "Results on the papers' own data: what viewers perceived there, not what this speaker feels."

KEYS_LEFT = [ord("a"), 2424832, 65361]
KEYS_RIGHT = [ord("d"), 2555904, 65363]
HINT = ("Space pause   Click the bars or an event to jump   Mouse wheel: scroll the lists   A/D: 5 s   "
        "N/P: next/previous event   I: findings   M: sound   F: full screen   Q close")
BUTTON = (VIDEO_BOX[0] - 160, 8, VIDEO_BOX[0] - 8, 36)  # the Full screen button, top right of the video
SOUND_BUTTON = (VIDEO_BOX[0] - 290, 8, VIDEO_BOX[0] - 170, 36)  # Sound on / Muted, left of it
FONT = cv2.FONT_HERSHEY_SIMPLEX


def read_csv(path):
    with open(path, newline="", encoding="utf-8") as file:
        return list(csv.DictReader(file))


def number(text):
    return float(text) if text else np.nan


def shown(value, digits=0):
    return f"{value:.{digits}f}" if np.isfinite(value) else "-"


def body_points(row):
    return np.array([[number(row[name + "_x"]), number(row[name + "_y"])] for name in ab.JOINTS])


def split_message(message):
    text = message.split(" ", 1)[1]
    if ". " in text:
        what, meaning = text.split(". ", 1)
        return what, meaning
    return text, ""


def label(event):
    if event["event"] == "gesture":
        return "BEAT-LIKE GESTURE" if "beat-like" in event["message"] else "GESTURE"
    return LABELS.get(event["event"], event["event"].replace("_", " ").upper())


def color(event):
    if event["event"] == "gesture":
        return ARM_COLORS.get(event["side"], CHANNEL_COLORS["gestures"])
    return KIND_COLORS.get(event["event"], CHANNEL_COLORS[event["channel"]])


def note(event):
    what, meaning = split_message(event["message"])
    if meaning:
        return meaning
    if event["event"] == "gesture" and "beat-like" in event["message"]:
        return NOTES["beat"]
    return NOTES.get(event["event"], "")


def wrap(text, width, scale):
    lines = []
    line = ""
    for word in text.split():
        test = (line + " " + word).strip()
        if cv2.getTextSize(test, FONT, scale, 1)[0][0] > width and line:
            lines.append(line)
            line = word
        else:
            line = test
    if line:
        lines.append(line)
    return lines


def fit(text, width, scale):
    if cv2.getTextSize(text, FONT, scale, 1)[0][0] <= width:
        return text
    while text and cv2.getTextSize(text + "...", FONT, scale, 1)[0][0] > width:
        text = text[:-1]
    return text + "..."


def read_events(folder):
    path = folder / "all_events.csv"
    if path.exists():
        events = read_csv(path)
    else:
        path = folder / "body_events.csv"
        events = [dict(row, channel="body") for row in read_csv(path)]
    for event in events:
        event["start_ms"] = float(event["start_ms"])
        event["end_ms"] = float(event["end_ms"])
    return events, path


def read_hands(path):
    if not path.exists():
        return None
    rows = read_csv(path)
    names = [f"{side}_hand_{point}_{axis}" for side in ["left", "right"] for point in ab.HAND_POINTS for axis in "xy"]
    times = np.array([number(row["timestamp_ms"]) for row in rows])
    values = np.array([[number(row[name]) for name in names] for row in rows]).reshape(-1, 2, len(ab.HAND_POINTS), 2)
    return times, values


def read_face(folder):
    path = folder / project.CHANNELS["face"] / "face_frames.csv"
    if not path.exists():
        return None
    rows = read_csv(path)
    face = {"times": np.array([number(row["timestamp_ms"]) for row in rows])}
    for name in ["head_yaw_deg", "head_pitch_deg", "head_roll_deg", "gaze_horizontal_rad", "gaze_vertical_rad", "AU45_c"]:
        face[name] = np.array([number(row.get(name, "")) for row in rows])
    shapes = []
    path = folder / project.CHANNELS["face"] / "face_frames.jsonl"  # the landmarks, one line per face_frames.csv row
    if path.exists():
        with open(path, encoding="utf-8") as file:
            for line in file:
                features = json.loads(line)["features"]
                marks = features["landmarks_xy_px"] if features else None
                usable = marks is not None and all(mark is not None for mark in marks)
                shapes.append(np.array(marks, dtype=float) if usable else None)
    face["shapes"] = shapes if len(shapes) == len(rows) else [None] * len(rows)
    return face


def read_voice(folder):
    path = folder / project.CHANNELS["voice"] / "voice_frames.csv"
    if not path.exists():
        return None
    rows = read_csv(path)
    loudness = np.array([number(row["voice_loudness"]) for row in rows])
    voice = {"times": np.array([number(row["timestamp_ms"]) for row in rows]),
             "pitch": np.array([number(row["voice_pitch_hz"]) for row in rows]), "loudness": loudness,
             "top": float(np.nanpercentile(loudness, 99)) if np.isfinite(loudness).any() else 1.0, "base": None}
    summary = folder / project.CHANNELS["voice"] / "voice_summary.json"
    if summary.exists():
        semitones = json.loads(summary.read_text(encoding="utf-8")).get("baseline_pitch_semitones")
        voice["base"] = 27.5 * 2 ** (semitones / 12) if semitones is not None else None
    return voice


def index_at(times, ms, tolerance=200):
    index = np.searchsorted(times, ms, side="right") - 1
    if index < 0 or ms - times[index] > tolerance:
        return None
    return index


def draw_ring(image, point, color):
    if not np.isnan(point).any():
        cv2.circle(image, (int(point[0]), int(point[1])), 20, color, 3)


def draw_body(image, points, events):
    names = list(ab.JOINTS)
    for first, second in ab.BONES:
        ab.draw_line(image, points[names.index(first)], points[names.index(second)], CHANNEL_COLORS["body"], 2)
    for point in points:
        ab.draw_dot(image, point, CHANNEL_COLORS["body"], 4)

    for event in events:
        if event["channel"] != "body":
            continue
        if event["side"] in ["left", "both"]:
            draw_ring(image, points[names.index("left_wrist")], color(event))
        if event["side"] in ["right", "both"]:
            draw_ring(image, points[names.index("right_wrist")], color(event))
        if event["event"].startswith("lean"):
            shoulders = (points[names.index("left_shoulder")] + points[names.index("right_shoulder")]) / 2
            hips = (points[names.index("left_hip")] + points[names.index("right_hip")]) / 2
            ab.draw_line(image, shoulders, hips, color(event), 5)


def draw_hands(image, hands, scale):
    for hand in hands * scale:  # thin lines between the 21 points, a dot on each fingertip
        for bone in ab.HandConnections:
            ab.draw_line(image, hand[bone.start], hand[bone.end], HAND_COLOR, 1)
        for tip in FINGERTIPS:
            ab.draw_dot(image, hand[tip], HAND_COLOR, 3)


def draw_face(image, face, index, scale, brows):
    shape = face["shapes"][index]
    if shape is None:
        return
    points = np.round(shape * scale).astype(np.int32)
    blink = face["AU45_c"][index] >= 0.5
    for first, end, closed in FACE_LINES:
        bold = (brows and 17 <= first < 27) or (blink and 36 <= first < 48)  # raised brows, closed eyes
        cv2.polylines(image, [points[first:end]], closed, CHANNEL_COLORS["face"], 2 if bold else 1, cv2.LINE_AA)
    across, down = face["gaze_horizontal_rad"][index], face["gaze_vertical_rad"][index]
    if np.isfinite(across) and np.isfinite(down):
        middle = points[36:48].mean(axis=0)
        tip = middle + 0.8 * np.linalg.norm(points[16] - points[0]) * np.array([np.sin(across), np.sin(down)])
        cv2.arrowedLine(image, (int(middle[0]), int(middle[1])), (int(tip[0]), int(tip[1])), CHANNEL_COLORS["face"],
                        2, cv2.LINE_AA, tipLength=0.25)


def draw_gestures(image, wrists, times, ms, now, scale):
    for event in now:
        if event["event"] != "gesture":
            continue
        for arm in (["left", "right"] if event["side"] == "both" else [event["side"]]):
            inside = (times >= max(event["start_ms"], ms - TRAIL_MS)) & (times <= ms)
            path = wrists[arm][inside]
            path = path[~np.isnan(path).any(axis=1)] * scale
            if len(path) > 1:
                cv2.polylines(image, [np.round(path).astype(np.int32)], False, color(event), 3, cv2.LINE_AA)
            if len(path):
                cv2.putText(image, label(event).lower(), (int(path[-1][0]) + 14, int(path[-1][1]) - 14), FONT, 0.5,
                            color(event), 2, cv2.LINE_AA)


def draw_values(image, row, ms, face, voice):
    lines = [("body", f"body   wrist speed L {shown(number(row['left_wrist_speed']), 1)} "
                      f"R {shown(number(row['right_wrist_speed']), 1)} sw/s   lean {shown(number(row['torso_lean_deg']))} deg")]
    if face is not None:
        index = index_at(face["times"], ms)
        values = [face[name][index] if index is not None else np.nan
                  for name in ["head_yaw_deg", "head_pitch_deg", "head_roll_deg"]]
        lines.append(("face", f"face   yaw {shown(values[0])}   pitch {shown(values[1])}   roll {shown(values[2])} deg"))
    if voice is not None:
        index = index_at(voice["times"], ms, 50)
        hertz = voice["pitch"][index] if index is not None else np.nan
        loud = voice["loudness"][index] if index is not None else np.nan
        lines.append(("voice", f"voice  pitch {shown(hertz)} Hz   loudness {shown(loud, 2)}"))
    sizes = [cv2.getTextSize(text, FONT, 0.5, 1)[0] for channel, text in lines]
    step = sizes[0][1] + 9
    cv2.rectangle(image, (5, 5), (15 + max(size[0] for size in sizes), 12 + step * len(lines)), (0, 0, 0), -1)
    for i, (channel, text) in enumerate(lines):
        cv2.putText(image, text, (10, 5 + step * (i + 1)), FONT, 0.5, CHANNEL_COLORS[channel], 1, cv2.LINE_AA)


def list_start(events, ms):
    started = sum(e["start_ms"] <= ms for e in events)  # follows the time: the latest events, then what comes
    return max(0, min(started - 4, len(events) - LIST_ROWS))


def draw_scrollbar(canvas, first, shown, total, x, top, bottom):
    if total <= shown:
        return
    cv2.rectangle(canvas, (x - 2, top), (x + 2, bottom), (65, 65, 65), -1)
    start = top + (bottom - top) * first // total
    end = top + (bottom - top) * (first + shown) // total
    cv2.rectangle(canvas, (x - 2, start), (x + 2, max(end, start + 10)), (210, 210, 210), -1)


def draw_list(events, ms, first=None):
    """All events; first = the top row after scrolling, None = follow the video."""
    canvas = np.full((LIST_HEIGHT, SIDE, 3), 24, np.uint8)
    cv2.putText(canvas, f"All events: {len(events)}", (12, 24), FONT, 0.55, (230, 230, 230), 1, cv2.LINE_AA)
    x = 165
    for channel in LANES:
        text = f"{channel} {sum(e['channel'] == channel for e in events)}"
        cv2.putText(canvas, text, (x, 24), FONT, 0.45, CHANNEL_COLORS[channel], 1, cv2.LINE_AA)
        x += cv2.getTextSize(text, FONT, 0.45, 1)[0][0] + 14
    following = first is None
    if following:
        first = list_start(events, ms)
    y = LIST_TOP + 15
    for event in events[first:first + LIST_ROWS]:
        current = event["start_ms"] <= ms < event["end_ms"]
        past = event["end_ms"] <= ms
        if current:
            cv2.rectangle(canvas, (6, y - 15), (SIDE - 16, y + 6), (60, 60, 60), -1)
        cv2.rectangle(canvas, (10, y - 10), (18, y - 2), CHANNEL_COLORS[event["channel"]], -1)
        text_color = (110, 110, 110) if past else (255, 255, 255) if current else (190, 190, 190)
        cv2.putText(canvas, ab.clock(event["start_ms"]), (26, y), FONT, 0.42, text_color, 1, cv2.LINE_AA)
        tag = label(event)
        cv2.putText(canvas, tag, (76, y), FONT, 0.42, (110, 110, 110) if past else color(event), 1, cv2.LINE_AA)
        shift = 76 + cv2.getTextSize(tag, FONT, 0.42, 1)[0][0] + 8
        what = split_message(event["message"])[0]
        cv2.putText(canvas, fit(what, SIDE - shift - 22, 0.4), (shift, y), FONT, 0.4, text_color, 1, cv2.LINE_AA)
        y += ROW_HEIGHT
    draw_scrollbar(canvas, first, min(LIST_ROWS, len(events) - first), len(events), SIDE - 8, LIST_TOP, LIST_TOP +
                   LIST_ROWS * ROW_HEIGHT)
    hint = ("Mouse wheel: scroll   Click an event: jump to it" if following else
            "Scrolled. Click an event, or any jump, to follow the video again")
    cv2.putText(canvas, hint, (12, LIST_HEIGHT - 9), FONT, 0.4, (150, 150, 150), 1, cv2.LINE_AA)
    return canvas


def pitch_y(hertz, top, bottom):
    low, high = np.log(70), np.log(400)
    return bottom - (np.log(np.clip(hertz, 70, 400)) - low) / (high - low) * (bottom - top)


def draw_voice(voice, ms):
    height = VIDEO_BOX[1] - LIST_HEIGHT
    canvas = np.full((height, SIDE, 3), 18, np.uint8)
    purple = CHANNEL_COLORS["voice"]
    cv2.putText(canvas, "Voice: pitch (Hz) and loudness, last 6 s", (12, 22), FONT, 0.5, purple, 1, cv2.LINE_AA)
    if voice is None:
        cv2.putText(canvas, "No sound analysed for this video", (12, 60), FONT, 0.5, (150, 150, 150), 1, cv2.LINE_AA)
        return canvas
    left, right, top, bottom = 44, SIDE - 12, 36, height - 14
    for hertz in [100, 200, 400]:
        y = int(pitch_y(hertz, top, bottom))
        cv2.line(canvas, (left, y), (right, y), (45, 45, 45), 1)
        cv2.putText(canvas, str(hertz), (8, y + 4), FONT, 0.35, (130, 130, 130), 1, cv2.LINE_AA)
    start, end = ms - VOICE_BACK_MS, ms + VOICE_AHEAD_MS
    inside = (voice["times"] >= start) & (voice["times"] <= end)
    xs = left + (voice["times"][inside] - start) / (end - start) * (right - left)
    if len(xs) > 1:
        loud = np.nan_to_num(voice["loudness"][inside]) / max(voice["top"], 1e-9)
        heights = bottom - np.clip(loud, 0, 1) * 0.35 * (bottom - top)
        outline = np.column_stack([xs, heights])
        area = np.vstack([outline, [[xs[-1], bottom], [xs[0], bottom]]])
        cv2.fillPoly(canvas, [np.round(area).astype(np.int32)], (90, 40, 95))
        pitch = voice["pitch"][inside]
        voiced = np.isfinite(pitch)
        edges = np.flatnonzero(np.diff(np.concatenate([[0], voiced.astype(int), [0]])))
        for first, last in zip(edges[::2], edges[1::2]):  # one line per voiced stretch
            line = np.column_stack([xs[first:last], pitch_y(pitch[first:last], top, bottom)])
            cv2.polylines(canvas, [np.round(line).astype(np.int32)], False, purple, 2, cv2.LINE_AA)
    if voice["base"]:
        y = int(pitch_y(voice["base"], top, bottom))
        for x in range(left, right, 12):
            cv2.line(canvas, (x, y), (min(x + 6, right), y), (200, 200, 200), 1)
        cv2.putText(canvas, f"baseline {voice['base']:.0f} Hz", (right - 125, y - 5), FONT, 0.38, (200, 200, 200), 1,
                    cv2.LINE_AA)
    now = int(left + VOICE_BACK_MS / (VOICE_BACK_MS + VOICE_AHEAD_MS) * (right - left))
    cv2.line(canvas, (now, top), (now, bottom), (255, 255, 255), 1)
    return canvas


def lane_top(index):
    return LANE_TOP + index * (LANE_HEIGHT + LANE_GAP)


def lanes_bottom():
    return lane_top(len(LANES) - 1) + LANE_HEIGHT


def place(t, start, end, width):
    return int(BAR_LEFT + (t - start) / max(end - start, 1) * (width - 10 - BAR_LEFT))


def draw_panel(width, ms, start, end, events, now):
    panel = np.full((PANEL, width, 3), 30, np.uint8)
    left = 10
    right = width - 10
    for index, lane in enumerate(LANES):
        top = lane_top(index)
        bottom = top + LANE_HEIGHT
        middle = top + LANE_HEIGHT // 2
        cv2.putText(panel, lane.capitalize(), (left, bottom - 3), FONT, 0.5, CHANNEL_COLORS[lane], 1, cv2.LINE_AA)
        cv2.rectangle(panel, (BAR_LEFT, top), (right, bottom), (60, 60, 60), -1)
        for event in events:
            if event["channel"] != lane:
                continue
            if lane == "gestures":  # single gestures in the lower half, style changes in the upper half
                high, low = (middle, bottom) if event["event"] == "gesture" else (top, middle)
            else:
                high, low = top, bottom
            cv2.rectangle(panel, (place(event["start_ms"], start, end, width), high),
                          (place(event["end_ms"], start, end, width), low), color(event), -1)
    bottom = lanes_bottom()
    x = place(ms, start, end, width)
    cv2.line(panel, (x, LANE_TOP - 6), (x, bottom + 6), (255, 255, 255), 2)
    cv2.putText(panel, f"{ab.clock(ms)} / {ab.clock(end)}", (left, bottom + 24), FONT, 0.5, (200, 200, 200), 1)

    canvas, first, shown, total = draw_now(now, 0, width)
    panel[now_top():now_top() + canvas.shape[0]] = canvas
    draw_count(panel, bottom + 24, width, first, shown, total)
    return panel


def now_top():
    return lanes_bottom() + 32  # the current events start under the bars and the clock


def draw_now(now, first, width):
    """The events happening now, from number first on (scrolled with the mouse wheel)."""
    height = PANEL - now_top() - HINT_HEIGHT
    canvas = np.full((height, width, 3), 30, np.uint8)
    left, right = 10, width - 24
    events = sorted(now, key=lambda e: (LANES.index(e["channel"]), e["start_ms"]))
    if not events:
        cv2.putText(canvas, "No change from normal", (left, 20), FONT, 0.55, (150, 150, 150), 1, cv2.LINE_AA)
        return canvas, 0, 0, 0
    first = max(0, min(first, len(events) - 1))
    y = 18
    shown = 0
    for event in events[first:]:
        tag = f"{event['channel'].upper()}  {label(event)}"
        shift = cv2.getTextSize(tag, FONT, 0.55, 2)[0][0] + 12
        what = wrap(split_message(event["message"])[0], right - left - shift, 0.5)[:2]
        research = wrap(note(event), right - left - shift, 0.45)[:2]
        size = 20 * len(what) + 18 * len(research) + 4
        if shown and y - 14 + size > height:  # does not fit any more: scroll to see it
            break
        cv2.putText(canvas, tag, (left, y), FONT, 0.55, color(event), 2, cv2.LINE_AA)
        for line in what:
            cv2.putText(canvas, line, (left + shift, y), FONT, 0.5, (255, 255, 255), 1, cv2.LINE_AA)
            y += 20
        for line in research:
            cv2.putText(canvas, line, (left + shift, y), FONT, 0.45, (175, 175, 175), 1, cv2.LINE_AA)
            y += 18
        y += 4
        shown += 1
    draw_scrollbar(canvas, first, shown, len(events), width - 12, 4, height - 4)
    return canvas, first, shown, len(events)


def draw_count(image, y, width, first, shown, total):
    if total <= shown:
        return
    text = f"Happening now: {first + 1}-{first + shown} of {total}   (mouse wheel over them to scroll)"
    size = cv2.getTextSize(text, FONT, 0.45, 1)[0][0]
    cv2.putText(image, text, (width - 24 - size, y), FONT, 0.45, (210, 210, 210), 1, cv2.LINE_AA)


def compose(image, events, ms, window):
    """The player's picture: the saved frame with the list, the current events and the keys drawn live (they scroll)."""
    view = image.copy()
    height, width = view.shape[:2]
    view[:LIST_HEIGHT, VIDEO_BOX[0]:VIDEO_BOX[0] + SIDE] = draw_list(events, ms, window["list_first"])
    panel_top = height - PANEL
    now = [e for e in events if e["start_ms"] <= ms < e["end_ms"]]
    canvas, window["now_first"], shown, total = draw_now(now, window["now_first"], width)
    view[panel_top + now_top():panel_top + now_top() + canvas.shape[0]] = canvas
    line = panel_top + lanes_bottom() + 24
    cv2.rectangle(view, (260, line - 16), (width, line + 7), (30, 30, 30), -1)
    draw_count(view, line, width, window["now_first"], shown, total)
    cv2.rectangle(view, (0, height - HINT_HEIGHT), (width, height), (18, 18, 18), -1)
    cv2.putText(view, HINT, (10, height - 7), FONT, 0.42, (170, 170, 170), 1, cv2.LINE_AA)
    return view


def draw_findings(view):
    width = min(VIDEO_BOX[0], view.shape[1])
    shade = view.copy()
    cv2.rectangle(shade, (0, 0), (width, VIDEO_BOX[1]), (0, 0, 0), -1)
    view[:] = cv2.addWeighted(shade, 0.82, view, 0.18, 0)
    y = 32
    cv2.putText(view, "What the papers' tests found", (20, y), FONT, 0.7, (255, 255, 255), 2, cv2.LINE_AA)
    y += 30
    for channel, title, lines in FINDINGS:
        cv2.putText(view, title, (20, y), FONT, 0.55, CHANNEL_COLORS[channel], 2, cv2.LINE_AA)
        y += 22
        for line in lines:
            cv2.putText(view, line, (34, y), FONT, 0.47, (230, 230, 230), 1, cv2.LINE_AA)
            y += 19
        y += 8
    cv2.putText(view, FINDINGS_NOTE, (20, y + 4), FONT, 0.45, (170, 170, 170), 1, cv2.LINE_AA)


def make_tile(image, event):
    what = split_message(event["message"])[0]
    width = image.shape[1]
    caption = np.full((110, width, 3), 30, np.uint8)
    title = f"{ab.clock(event['start_ms'])}-{ab.clock(event['end_ms'])}  {event['channel'].upper()}  {label(event)}"
    cv2.putText(caption, title, (10, 25), FONT, 0.65, color(event), 2)
    y = 50
    for line in wrap(what, width - 20, 0.5)[:2]:
        cv2.putText(caption, line, (10, y), FONT, 0.5, (255, 255, 255), 1)
        y += 20
    for line in wrap(note(event), width - 20, 0.45)[:2]:
        cv2.putText(caption, line, (10, y), FONT, 0.45, (175, 175, 175), 1)
        y += 18
    return np.vstack([image, caption])


def make_sheet(tiles, path):
    columns = 3
    small = [cv2.resize(tile, (480, int(tile.shape[0] * 480 / tile.shape[1]))) for tile in tiles]
    while len(small) % columns:
        small.append(np.zeros_like(small[0]))
    rows = [np.hstack(small[i:i + columns]) for i in range(0, len(small), columns)]
    cv2.imwrite(str(path), np.vstack(rows))


def make_video(path, data, start, end):
    frames, times, events = data["frames"], data["times"], data["events"]
    print("Making the events video ...")
    recorder = None
    tiles = {}
    pictured = [e for e in events if e["event"] not in FREQUENT]
    if len(pictured) > SHEET_MAX:
        print(f"  {len(pictured)} events: pictures only for the first {SHEET_MAX} (SHEET_MAX)")
    pictured = pictured[:SHEET_MAX]
    last = -1
    done_shown = 0
    for ms, frame in ab.read_frames(VIDEO):
        row = frames[min(np.searchsorted(times, ms - 0.5), len(frames) - 1)]
        now = [e for e in events if e["start_ms"] <= ms < e["end_ms"]]
        scale = min(VIDEO_BOX[0] / frame.shape[1], VIDEO_BOX[1] / frame.shape[0])
        small = cv2.resize(cv2.cvtColor(frame, cv2.COLOR_RGB2BGR), None, fx=scale, fy=scale)
        plain = np.zeros((VIDEO_BOX[1], VIDEO_BOX[0], 3), np.uint8)
        plain[:min(small.shape[0], VIDEO_BOX[1]), :min(small.shape[1], VIDEO_BOX[0])] = \
            small[:VIDEO_BOX[1], :VIDEO_BOX[0]]
        points = body_points(row) * scale
        image = plain.copy()
        if data["hands"] is not None:
            index = index_at(data["hands"][0], ms)
            if index is not None:
                draw_hands(image, data["hands"][1][index], scale)
        draw_body(image, points, now)
        if data["face"] is not None:
            index = index_at(data["face"]["times"], ms)
            if index is not None:
                draw_face(image, data["face"], index, scale, any(e["event"] == "brow_raise" for e in now))
        draw_gestures(image, data["wrists"], times, ms, now, scale)

        for i, event in enumerate(pictured):
            middle = (event["start_ms"] + event["end_ms"]) / 2
            if i not in tiles and ms >= min(middle, times[-1]):
                tile = plain.copy()
                draw_body(tile, points, [event])
                tiles[i] = make_tile(tile, event)

        draw_values(image, row, ms, data["face"], data["voice"])
        side = np.vstack([draw_list(events, ms), draw_voice(data["voice"], ms)])
        top = np.hstack([image, side])
        view = np.vstack([top, draw_panel(top.shape[1], ms, start, end, events, now)])
        if recorder is None:
            recorder = ab.start_recording(str(path), view.shape[1], view.shape[0], keyframes=15)
        last = max(round(ms), last + 1)
        ab.save_frame(recorder, cv2.cvtColor(view, cv2.COLOR_BGR2RGB), last)

        done = int(10 * (ms - times[0]) / max(times[-1] - times[0], 1))
        if done > done_shown:
            done_shown = done
            print(f"  {done * 10}%")
    ab.stop_recording(recorder)
    sound = read_sound(VIDEO)
    if sound is not None:  # the talk's sound, on the same clock, so the video has sound in any player
        print("Adding the sound ...")
        record_persona.add_sound(path, sound[0], sound[1] * 1000)
    print(f"Video saved: {path}")
    if tiles:
        make_sheet([tiles[i] for i in sorted(tiles)], path.parent / "events_sheet.jpg")
        print(f"Event pictures saved: {path.parent / 'events_sheet.jpg'}")


def seek(container, stream, ms):
    container.seek(int(max(ms - 100, 0) / 1000 / stream.time_base), stream=stream)
    for frame in container.decode(stream):
        if frame.time is not None and frame.time * 1000 >= ms - 20:
            yield frame


def window_size(width, height):
    """The player's size when it is not full screen: the video's size, smaller if the screen is smaller."""
    if sys.platform != "win32":
        return width, height
    screen = ctypes.windll.user32.GetSystemMetrics(0), ctypes.windll.user32.GetSystemMetrics(1)
    scale = min(1, 0.9 * screen[0] / width, 0.9 * screen[1] / height)
    return int(width * scale), int(height * scale)


def fit_window(view, title):
    """Black bars so the picture keeps its shape: Windows stretches it to the window (full screen too)."""
    x, y, width, height = cv2.getWindowImageRect(title)
    if width <= 0 or height <= 0:
        return view, 0, 0
    rows, columns = view.shape[:2]
    if columns / rows > width / height:  # the window is taller than the picture: bars above and below
        extra = round(columns * height / width) - rows
        return cv2.copyMakeBorder(view, extra // 2, extra - extra // 2, 0, 0, cv2.BORDER_CONSTANT, value=0), 0, extra // 2
    extra = round(rows * width / height) - columns  # wider: bars left and right
    return cv2.copyMakeBorder(view, 0, 0, extra // 2, extra - extra // 2, cv2.BORDER_CONSTANT, value=0), extra // 2, 0


def draw_button(view, rect, text):
    x1, y1, x2, y2 = rect
    cv2.rectangle(view, (x1, y1), (x2, y2), (45, 45, 45), -1)
    cv2.rectangle(view, (x1, y1), (x2, y2), (210, 210, 210), 1)
    size = cv2.getTextSize(text, FONT, 0.5, 1)[0]
    cv2.putText(view, text, (x1 + (x2 - x1 - size[0]) // 2, y1 + (y2 - y1 + size[1]) // 2), FONT, 0.5,
                (255, 255, 255), 1, cv2.LINE_AA)


def wheel_delta(flags):
    """How far the mouse wheel turned: OpenCV keeps it in the top 16 bits of flags (positive = up)."""
    delta = (flags >> 16) & 0xFFFF
    return delta - 0x10000 if delta >= 0x8000 else delta


def read_sound(video):
    """The video's sound as one mono array, and the time of its first sample in seconds; None without sound."""
    with av.open(str(video)) as container:
        if not container.streams.audio:
            return None
        resampler = av.AudioResampler(format="flt", layout="mono", rate=SOUND_RATE)
        pieces = []
        first = None
        for frame in container.decode(container.streams.audio[0]):
            if frame.pts is None:
                continue
            if first is None:
                first = float(frame.pts * frame.time_base)
            frame.pts = None  # the samples follow each other, only the first one's time is needed
            pieces += [piece.to_ndarray().reshape(-1) for piece in resampler.resample(frame)]
        pieces += [piece.to_ndarray().reshape(-1) for piece in resampler.resample(None)]
    if first is None or not pieces:
        return None
    return np.concatenate(pieces).astype(np.float32), first


def start_sound(video):
    """Plays the video's sound in the background; the player moves it to where the picture is."""
    loaded = read_sound(video) if SOUND else None
    if loaded is None:
        return None
    sound = {"samples": loaded[0], "first": loaded[1], "next": 0, "playing": False, "muted": False}

    def fill(out, count, timing, status):
        out.fill(0)
        if not sound["playing"]:
            return
        index = sound["next"]
        sound["next"] = index + count
        low, high = max(index, 0), min(index + count, len(sound["samples"]))
        if high > low and not sound["muted"]:
            out[low - index:high - index, 0] = sound["samples"][low:high]

    try:
        sound["stream"] = sd.OutputStream(samplerate=SOUND_RATE, channels=1, dtype="float32", callback=fill)
        sound["stream"].start()
    except (sd.PortAudioError, ValueError) as error:
        print(f"Warning: the sound cannot be played ({error})")
        return None
    return sound


def play(path, source, start, end, events, title):
    container = av.open(str(path))
    stream = container.streams.video[0]
    width = stream.codec_context.width
    height = stream.codec_context.height
    panel_top = height - PANEL
    wanted = []
    jumps = [e["start_ms"] for e in events if e["event"] not in FREQUENT]
    window = {"full": False, "switch": FULLSCREEN, "left": 0, "top": 0,  # left, top: the black bars
              "mouse": (0, 0), "list_first": None, "list_scroll": 0, "now_first": 0, "pick": None}
    if SOUND:
        print("Loading the sound ...")
    sound = start_sound(source)
    late = sound["stream"].latency * 1000 if sound else 0  # the sound is heard this long after it is played
    clock = {"ms": start, "since": None}  # playing from clock["ms"] since this perf_counter time, None = paused
    half = 500 / float(stream.average_rate or 30)  # half a frame: the frame nearest to the sound is shown

    def now():
        if clock["since"] is None:
            return clock["ms"]
        return clock["ms"] + (time.perf_counter() - clock["since"]) * 1000 - late

    def go(ms, playing):
        """Picture and sound go on from ms together, playing or paused."""
        clock["ms"] = ms
        clock["since"] = time.perf_counter() if playing else None
        if sound:
            sound["next"] = round((ms / 1000 - sound["first"]) * SOUND_RATE)
            sound["playing"] = playing

    def on_mouse(event, x, y, flags, param):
        x, y = x - window["left"], y - window["top"]  # back to the video's own pixels
        if event == cv2.EVENT_MOUSEWHEEL:
            x, y = window["mouse"]  # where the mouse was last moved: the wheel's own position is not reliable
            step = -1 if wheel_delta(flags) > 0 else 1  # wheel up: earlier events
            if x >= VIDEO_BOX[0] and y < LIST_HEIGHT:
                window["list_scroll"] += step
            elif y >= panel_top + now_top():
                window["now_first"] = max(0, window["now_first"] + step)
            return
        if event == cv2.EVENT_MOUSEMOVE:
            window["mouse"] = (x, y)
        if event != cv2.EVENT_LBUTTONDOWN and not (event == cv2.EVENT_MOUSEMOVE and flags & cv2.EVENT_FLAG_LBUTTON):
            return
        x1, y1, x2, y2 = BUTTON
        if event == cv2.EVENT_LBUTTONDOWN and x1 <= x <= x2 and y1 <= y <= y2:
            window["switch"] = True
            return
        x1, y1, x2, y2 = SOUND_BUTTON
        if event == cv2.EVENT_LBUTTONDOWN and x1 <= x <= x2 and y1 <= y <= y2:
            if sound:
                sound["muted"] = not sound["muted"]
            return
        if event == cv2.EVENT_LBUTTONDOWN and x >= VIDEO_BOX[0] and LIST_TOP <= y < LIST_TOP + LIST_ROWS * ROW_HEIGHT:
            window["pick"] = (y - LIST_TOP) // ROW_HEIGHT  # a row of the events list
            return
        if panel_top + LANE_TOP - 10 <= y <= panel_top + lanes_bottom() + 10:  # the bars: click or drag
            wanted.append(start + (x - BAR_LEFT) / max(width - 10 - BAR_LEFT, 1) * (end - start))

    def frames_from(ms):
        return seek(container, stream, min(max(ms, start), end))

    def set_full(full):
        window["full"] = full
        cv2.setWindowProperty(title, cv2.WND_PROP_FULLSCREEN, cv2.WINDOW_FULLSCREEN if full else cv2.WINDOW_NORMAL)
        if not full:
            cv2.resizeWindow(title, *window_size(width, height))

    cv2.namedWindow(title, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(title, *window_size(width, height))
    cv2.setMouseCallback(title, on_mouse)
    frames = frames_from(start)
    pending = next(frames, None)  # the next frame to show
    current = None  # the frame on screen
    image = None
    position = start
    paused = False
    findings = False
    go(start, True)
    while True:
        if window["switch"]:
            window["switch"] = False
            set_full(not window["full"])
        if window["list_scroll"]:
            top_row = window["list_first"] if window["list_first"] is not None else list_start(events, position)
            top_row += WHEEL_ROWS * window["list_scroll"]
            window["list_first"] = max(0, min(top_row, len(events) - LIST_ROWS))
            window["list_scroll"] = 0
        if window["pick"] is not None:
            top_row = window["list_first"] if window["list_first"] is not None else list_start(events, position)
            if top_row + window["pick"] < len(events):
                wanted.append(events[top_row + window["pick"]]["start_ms"])
            window["pick"] = None
        if wanted:
            window["list_first"] = None  # after any jump the list follows the video again
            window["now_first"] = 0
            target = min(max(wanted[-1], start), end)
            wanted.clear()
            frames = frames_from(target)
            pending = next(frames, None)
            current = None
            go(target, not paused)

        fresh = False
        if current is None:  # just jumped: show the first frame there at once
            if pending is None:  # nothing after this point: go back a little
                frames = frames_from(max(start, position - 1000))
                pending = next(frames, None)
                if pending is None:
                    break
            current, pending = pending, next(frames, None)
            fresh = True
        if not paused:
            playhead = now() + half
            while pending is not None and pending.time * 1000 <= playhead:  # behind the sound: skip frames
                current, pending = pending, next(frames, None)
                fresh = True
            if pending is None:  # the end of the video
                paused = True
                go(current.time * 1000, False)
        if fresh:
            image = current.to_ndarray(format="bgr24")
            position = current.time * 1000

        view = compose(image, events, position, window)
        if findings:
            draw_findings(view)
        sound_text = "No sound" if not sound else "Muted (M)" if sound["muted"] else "Sound on (M)"
        draw_button(view, SOUND_BUTTON, sound_text)
        draw_button(view, BUTTON, "Exit full screen" if window["full"] else "Full screen")
        if paused:
            cv2.putText(view, "PAUSED", (VIDEO_BOX[0] // 2 - 50, 30), FONT, 0.8, (0, 220, 255), 2, cv2.LINE_AA)
        shown_view, window["left"], window["top"] = fit_window(view, title)
        cv2.imshow(title, shown_view)
        wait = 30 if paused or pending is None else int(min(max(pending.time * 1000 - now() - half, 1), 40))
        key = cv2.waitKeyEx(wait)
        if key == ord("q") or cv2.getWindowProperty(title, cv2.WND_PROP_VISIBLE) < 1:
            break
        if key == 27:  # Esc leaves full screen first, then closes
            if not window["full"]:
                break
            set_full(False)
        elif key == ord(" "):
            paused = not paused
            go(position, not paused)
        elif key == ord("f"):
            set_full(not window["full"])
        elif key == ord("i"):
            findings = not findings
        elif key == ord("m"):
            if sound:
                sound["muted"] = not sound["muted"]
        elif key in KEYS_LEFT:
            wanted.append(position - JUMP_MS)
        elif key in KEYS_RIGHT:
            wanted.append(position + JUMP_MS)
        elif key == ord("n"):
            later = [t for t in jumps if t > position + 500]
            if later:
                wanted.append(min(later))
        elif key == ord("p"):
            earlier = [t for t in jumps if t < position - 500]
            if earlier:
                wanted.append(max(earlier))
    if sound:
        sound["stream"].stop()
        sound["stream"].close()
    container.close()
    cv2.destroyAllWindows()


def main():
    os.chdir(ab.ROOT)
    recording = project.recording_id(PERSONA, Path(VIDEO).stem)
    folder = project.results_folder(PERSONA, Path(VIDEO).stem, OUTPUT)
    if not (folder / "body_events.csv").exists():
        print(f"No results in {folder}. Analyse {Path(VIDEO).name} first.")
        return False

    frames = read_csv(folder / "body_frames.csv")
    events, source = read_events(folder)
    times = np.array([float(row["timestamp_ms"]) for row in frames])
    data = {"frames": frames, "times": times, "events": events,
            "hands": read_hands(folder / "hands_frames.csv"), "face": read_face(folder), "voice": read_voice(folder),
            "wrists": {arm: np.array([[number(row[f"{arm}_wrist_x"]), number(row[f"{arm}_wrist_y"])] for row in frames])
                       for arm in ["left", "right"]}}
    start = min(times[0], min([e["start_ms"] for e in events], default=times[0]))
    end = max(times[-1], max([e["end_ms"] for e in events], default=times[-1]))

    path = folder / f"{recording}_events.mp4"
    newer = path.exists() and path.stat().st_mtime > source.stat().st_mtime
    if newer:  # a video made by an older version has another layout: make it again
        with av.open(str(path)) as container:
            size = container.streams.video[0].codec_context.width, container.streams.video[0].codec_context.height
            with_sound = bool(container.streams.audio)
        newer = size == (VIDEO_BOX[0] + SIDE, VIDEO_BOX[1] + PANEL) and (with_sound or not project.has_audio(VIDEO))
    if REMAKE or not newer:
        make_video(path, data, start, end)
    else:
        print(f"Using the saved events video (REMAKE = True makes it again): {path.name}")

    counts = ", ".join(f"{channel} {sum(e['channel'] == channel for e in events)}" for channel in LANES)
    print(f"Events: {len(events)} ({counts})")
    for event in events:
        if event["event"] not in FREQUENT:
            print(f"  {event['channel']:8s} {event['message']}")
    print(f"Single gestures and eyebrow raises are in the video and its list ({', '.join(FREQUENT)}).")
    if SHOW:
        print("Player open: click or drag the bars to jump, N/P for the next/previous event, I for the research "
              "findings, M to mute, F or the Full screen button for full screen, space to pause, q to close.")
        play(path, Path(VIDEO), start, end, events, f"BLA events - {recording}")


if __name__ == "__main__":
    main()
