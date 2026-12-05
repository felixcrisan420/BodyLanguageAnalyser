import csv
import os
from pathlib import Path

import cv2  # before av, otherwise windows hang in WSL
import av
import numpy as np

import arbee_body as ab
import project

VIDEO = "data/personas/F01/talks/talk1.mp4"  # the video to show events for
PERSONA = "F01"  # the same PERSONA that arbee_body.py used for this video
OUTPUT = project.RESULTS  # where arbee_body.py saved the CSVs
SHOW = True  # open the player after making the events video
REMAKE = False  # make the events video again even if it is up to date
WIDTH = 1280  # bigger videos are made smaller to this width
PANEL = 170  # height of the panel under the video
BAR = (12, 32)  # top and bottom of the timeline bar in the panel
JUMP_MS = 5000  # how far the arrow keys jump

COLORS = {
    "fast_hand": (0, 140, 255),
    "still_hands": (255, 170, 0),
    "lean_left": (200, 0, 200),
    "lean_right": (200, 0, 200),
    "lean_forward": (180, 105, 255),
    "lean_back": (180, 105, 255),
    "not_tracked": (140, 140, 140),
}

LABELS = {
    "fast_hand": "FAST HAND",
    "still_hands": "STILL HANDS",
    "lean_left": "LEAN",
    "lean_right": "LEAN",
    "lean_forward": "LEAN",
    "lean_back": "LEAN",
    "not_tracked": "NOT TRACKED",
}

KEYS_LEFT = [ord("a"), 2424832, 65361]
KEYS_RIGHT = [ord("d"), 2555904, 65363]
HINT = "Space pause   Click or drag the bar to jump   A/D or arrows: 5 s   N/P: next/previous event   Q close"
FONT = cv2.FONT_HERSHEY_SIMPLEX


def read_csv(path):
    with open(path, newline="") as file:
        return list(csv.DictReader(file))


def number(text):
    return float(text) if text else np.nan


def body_points(row):
    return np.array([[number(row[name + "_x"]), number(row[name + "_y"])] for name in ab.JOINTS])


def split_message(message):
    text = message.split(" ", 1)[1]
    if ". " in text:
        what, meaning = text.split(". ", 1)
        return what, meaning
    return text, ""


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


def draw_ring(image, point, color):
    if not np.isnan(point).any():
        cv2.circle(image, (int(point[0]), int(point[1])), 20, color, 3)


def draw_body(image, points, events):
    names = list(ab.JOINTS)
    for first, second in ab.BONES:
        ab.draw_line(image, points[names.index(first)], points[names.index(second)], (0, 255, 0), 2)
    for point in points:
        ab.draw_dot(image, point, (0, 255, 0), 4)

    for event in events:
        color = COLORS[event["event"]]
        if event["side"] in ["left", "both"]:
            draw_ring(image, points[names.index("left_wrist")], color)
        if event["side"] in ["right", "both"]:
            draw_ring(image, points[names.index("right_wrist")], color)
        if event["event"].startswith("lean"):
            shoulders = (points[names.index("left_shoulder")] + points[names.index("right_shoulder")]) / 2
            hips = (points[names.index("left_hip")] + points[names.index("right_hip")]) / 2
            ab.draw_line(image, shoulders, hips, color, 5)


def draw_values(image, row):
    text = (f"speed L {number(row['left_wrist_speed']):.1f} R {number(row['right_wrist_speed']):.1f} sw/s"
            f"   lean {number(row['torso_lean_deg']):.0f}   pitch {number(row['torso_pitch_deg']):.0f} deg")
    size = cv2.getTextSize(text, FONT, 0.5, 1)[0]
    cv2.rectangle(image, (5, 5), (15 + size[0], 15 + size[1]), (0, 0, 0), -1)
    cv2.putText(image, text, (10, 10 + size[1]), FONT, 0.5, (255, 255, 255), 1)


def place(t, start, end, width):
    return int(10 + (t - start) / max(end - start, 1) * (width - 20))


def draw_panel(width, ms, start, end, events, now):
    panel = np.full((PANEL, width, 3), 30, np.uint8)
    left = 10
    right = width - 10
    cv2.rectangle(panel, (left, BAR[0]), (right, BAR[1]), (70, 70, 70), -1)
    for event in events:
        cv2.rectangle(panel, (place(event["start_ms"], start, end, width), BAR[0]),
                      (place(event["end_ms"], start, end, width), BAR[1]), COLORS[event["event"]], -1)
    x = place(ms, start, end, width)
    cv2.line(panel, (x, BAR[0] - 6), (x, BAR[1] + 6), (255, 255, 255), 2)
    cv2.putText(panel, f"{ab.clock(ms)} / {ab.clock(end)}", (left, 55), FONT, 0.5, (200, 200, 200), 1)

    y = 80
    if not now:
        cv2.putText(panel, "No change from your normal", (left, y), FONT, 0.55, (150, 150, 150), 1)
    meanings = []
    for event in now:
        what, meaning = split_message(event["message"])
        label = LABELS[event["event"]]
        cv2.putText(panel, label, (left, y), FONT, 0.55, COLORS[event["event"]], 2)
        shift = cv2.getTextSize(label, FONT, 0.55, 2)[0][0] + 10
        for line in wrap(what, right - left - shift, 0.5):
            cv2.putText(panel, line, (left + shift, y), FONT, 0.5, (255, 255, 255), 1)
            y += 20
        if meaning and meaning not in meanings:
            meanings.append(meaning)
    for meaning in meanings:
        for line in wrap(meaning, right - left, 0.45):
            cv2.putText(panel, line, (left, y), FONT, 0.45, (170, 220, 255), 1)
            y += 18
    return panel


def make_tile(image, event):
    what, meaning = split_message(event["message"])
    width = image.shape[1]
    caption = np.full((110, width, 3), 30, np.uint8)
    title = f"{ab.clock(event['start_ms'])}-{ab.clock(event['end_ms'])}  {LABELS[event['event']]}"
    cv2.putText(caption, title, (10, 25), FONT, 0.65, COLORS[event["event"]], 2)
    y = 50
    for line in wrap(what, width - 20, 0.5)[:2]:
        cv2.putText(caption, line, (10, y), FONT, 0.5, (255, 255, 255), 1)
        y += 20
    for line in wrap(meaning, width - 20, 0.45)[:2]:
        cv2.putText(caption, line, (10, y), FONT, 0.45, (170, 220, 255), 1)
        y += 18
    return np.vstack([image, caption])


def make_sheet(tiles, path):
    columns = 3
    small = [cv2.resize(tile, (480, int(tile.shape[0] * 480 / tile.shape[1]))) for tile in tiles]
    while len(small) % columns:
        small.append(np.zeros_like(small[0]))
    rows = [np.hstack(small[i:i + columns]) for i in range(0, len(small), columns)]
    cv2.imwrite(str(path), np.vstack(rows))


def make_video(path, frames, events, times, start, end):
    print("Making the events video ...")
    recorder = None
    tiles = {}
    last = -1
    shown = 0
    for ms, frame in ab.read_frames(VIDEO):
        row = frames[min(np.searchsorted(times, ms - 0.5), len(frames) - 1)]
        now = [e for e in events if e["start_ms"] <= ms < e["end_ms"]]
        scale = min(1, WIDTH / frame.shape[1])
        small = cv2.resize(cv2.cvtColor(frame, cv2.COLOR_RGB2BGR), None, fx=scale, fy=scale)
        points = body_points(row) * scale
        image = small.copy()
        draw_body(image, points, now)

        for i, event in enumerate(events):
            middle = (event["start_ms"] + event["end_ms"]) / 2
            if i not in tiles and ms >= min(middle, times[-1]):
                tile = small.copy()
                draw_body(tile, points, [event])
                tiles[i] = make_tile(tile, event)

        draw_values(image, row)
        view = np.vstack([image, draw_panel(image.shape[1], ms, start, end, events, now)])
        if recorder is None:
            recorder = ab.start_recording(str(path), view.shape[1], view.shape[0], keyframes=15)
        last = max(round(ms), last + 1)
        ab.save_frame(recorder, cv2.cvtColor(view, cv2.COLOR_BGR2RGB), last)

        done = int(10 * (ms - times[0]) / max(times[-1] - times[0], 1))
        if done > shown:
            shown = done
            print(f"  {done * 10}%")
    ab.stop_recording(recorder)
    print(f"Video saved: {path}")
    if tiles:
        make_sheet([tiles[i] for i in sorted(tiles)], path.parent / "events_sheet.jpg")
        print(f"Event pictures saved: {path.parent / 'events_sheet.jpg'}")


def seek(container, stream, ms):
    container.seek(int(max(ms - 100, 0) / 1000 / stream.time_base), stream=stream)
    for frame in container.decode(stream):
        if frame.time is not None and frame.time * 1000 >= ms - 20:
            yield frame


def play(path, start, end, events, title):
    container = av.open(str(path))
    stream = container.streams.video[0]
    width = stream.codec_context.width
    top = stream.codec_context.height - PANEL
    wanted = []

    def on_mouse(event, x, y, flags, param):
        on_bar = top + BAR[0] - 15 <= y <= top + BAR[1] + 15
        dragging = event == cv2.EVENT_MOUSEMOVE and flags & cv2.EVENT_FLAG_LBUTTON
        if on_bar and (event == cv2.EVENT_LBUTTONDOWN or dragging):
            wanted.append(start + (x - 10) / max(width - 20, 1) * (end - start))

    def frames_from(ms):
        return seek(container, stream, min(max(ms, start), end))

    cv2.namedWindow(title)
    cv2.setMouseCallback(title, on_mouse)
    frames = frames_from(start)
    image = None
    position = start
    paused = False
    gap = int(1000 / float(stream.average_rate or 30))
    while True:
        if wanted:
            frames = frames_from(wanted[-1])
            wanted.clear()
            image = None
        if image is None or not paused:
            frame = next(frames, None)
            if frame is None:
                paused = True
                if image is None:
                    frames = frames_from(position)
                    continue
            else:
                image = frame.to_ndarray(format="bgr24")
                position = frame.time * 1000
        view = image.copy()
        cv2.putText(view, HINT, (10, view.shape[0] - 10), FONT, 0.42, (160, 160, 160), 1, cv2.LINE_AA)
        if paused:
            cv2.putText(view, "PAUSED", (width - 130, 30), FONT, 0.8, (0, 220, 255), 2, cv2.LINE_AA)
        cv2.imshow(title, view)
        key = cv2.waitKeyEx(30 if paused else gap)
        if key == ord("q") or key == 27 or cv2.getWindowProperty(title, cv2.WND_PROP_VISIBLE) < 1:
            break
        if key == ord(" "):
            paused = not paused
        elif key in KEYS_LEFT:
            wanted.append(position - JUMP_MS)
        elif key in KEYS_RIGHT:
            wanted.append(position + JUMP_MS)
        elif key == ord("n"):
            later = [e["start_ms"] for e in events if e["start_ms"] > position + 500]
            if later:
                wanted.append(min(later))
        elif key == ord("p"):
            earlier = [e["start_ms"] for e in events if e["start_ms"] < position - 500]
            if earlier:
                wanted.append(max(earlier))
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
    events = read_csv(folder / "body_events.csv")
    for event in events:
        event["start_ms"] = float(event["start_ms"])
        event["end_ms"] = float(event["end_ms"])
    times = np.array([float(row["timestamp_ms"]) for row in frames])
    start = min(times[0], min([e["start_ms"] for e in events], default=times[0]))
    end = max(times[-1], max([e["end_ms"] for e in events], default=times[-1]))

    path = folder / f"{recording}_events.mp4"
    newer = path.exists() and path.stat().st_mtime > (folder / "body_events.csv").stat().st_mtime
    if REMAKE or not newer:
        make_video(path, frames, events, times, start, end)
    else:
        print(f"Using the saved events video (REMAKE = True makes it again): {path.name}")

    print(f"Events: {len(events)}")
    for event in events:
        print("  " + event["message"])
    if SHOW:
        print("Player open: click or drag the timeline bar to jump, space to pause, q to close.")
        play(path, start, end, events, f"BLA events - {recording}")


if __name__ == "__main__":
    main()
