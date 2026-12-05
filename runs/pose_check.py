import csv
import os
import time
from pathlib import Path

import cv2  # before av (imported by arbee_body), otherwise windows hang in WSL
import numpy as np

import arbee_body as ab
import project

VIDEO = "data/personas/F01/talks/talk1.mp4"
PERSONA = "F01"  # results go to data/results/<PERSONA>/<video name>/
MODELS = ["lite", "full", "heavy"]
VISIBILITIES = [0.3, 0.5, 0.7, 0.9]  # MIN_VISIBILITY values to try on every model (one tracking run per model)
MARK = True  # click the real joint positions on some frames to measure the error
MARK_EVERY_MS = 3000  # one frame to mark every 3 s
OUTPUT = project.RESULTS
WIDTH = 1280  # bigger frames are shown smaller, clicks are scaled back
MIRROR = True  # show the frames like a mirror (as when recording), clicks are flipped back to the video

MARKED = ["left_shoulder", "right_shoulder", "left_wrist", "right_wrist"]
TITLE = "Mark joints - click the point, n = not visible, q = stop"
clicks = []


def on_click(event, x, y, flags, param):
    if event == cv2.EVENT_LBUTTONDOWN:
        clicks.append((x, y))


def to_screen(point, scale, width):
    x, y = point[0] * scale, point[1] * scale
    return np.array([width - 1 - x if MIRROR else x, y])


def from_screen(x, y, scale, width):
    x = width - 1 - x if MIRROR else x
    return round(x / scale), round(y / scale)


def mark_frame(frame, number, total):
    scale = min(1, WIDTH / frame.shape[1])
    image = cv2.resize(cv2.cvtColor(frame, cv2.COLOR_RGB2BGR), None, fx=scale, fy=scale)
    if MIRROR:
        image = cv2.flip(image, 1)
    width = image.shape[1]
    marks = {}
    for name in MARKED:
        clicks.clear()
        while True:
            view = image.copy()
            for done, point in marks.items():
                spot = to_screen(np.array(point, dtype=float), scale, width)
                ab.draw_dot(view, spot, (0, 0, 255), 5)
                if not np.isnan(spot).any():
                    cv2.putText(view, done.replace("_", " "), (int(spot[0]) + 8, int(spot[1]) - 8),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 1)
            who = "YOUR" if MIRROR else "the person's"
            text = f"frame {number}/{total}: click {who} {name.replace('_', ' ')}"
            cv2.putText(view, text, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2)
            if MIRROR:
                cv2.putText(view, "mirror view: your left is on the left", (10, 58),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 1)
            cv2.imshow(TITLE, view)
            key = cv2.waitKey(20) & 0xFF
            if clicks:
                x, y = clicks[-1]
                marks[name] = from_screen(x, y, scale, width)
                break
            if key == ord("n"):
                marks[name] = (np.nan, np.nan)
                break
            if key == ord("q"):
                return None
    return marks


def mark_frames(path):
    picked = []
    target = None
    for index, (ms, frame) in enumerate(ab.read_frames(VIDEO)):
        if target is None:
            target = ms
        if ms >= target:
            picked.append((index, ms, frame))
            target += MARK_EVERY_MS

    cv2.namedWindow(TITLE)
    cv2.setMouseCallback(TITLE, on_click)
    rows = []
    for number, (index, ms, frame) in enumerate(picked, start=1):
        marks = mark_frame(frame, number, len(picked))
        if marks is None:
            break
        for name, (x, y) in marks.items():
            rows.append([index, ms, name, x, y])
    cv2.destroyAllWindows()

    with open(path, "w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["frame", "timestamp_ms", "joint", "x", "y"])
        for row in rows:
            writer.writerow([ab.cell(value) for value in row])


def read_marks(path):
    marks = {}
    with open(path, newline="") as file:
        for row in csv.DictReader(file):
            x = float(row["x"]) if row["x"] else np.nan
            y = float(row["y"]) if row["y"] else np.nan
            marks.setdefault(int(row["frame"]), {})[row["joint"]] = np.array([x, y])
    return marks


def marked_width(marks):
    widths = [np.linalg.norm(frame["left_shoulder"] - frame["right_shoulder"]) for frame in marks.values()]
    widths = [width for width in widths if width > 0]
    return np.median(widths) if widths else np.nan


def compare(points, marks):
    errors = []
    missed = 0
    false = 0
    for index, frame in marks.items():
        for name, real in frame.items():
            if index >= len(points):
                continue
            found = ab.joint(points, name)[index]
            if np.isnan(real).any():
                false += not np.isnan(found).any()  # marked not visible, model still gave a point
            elif np.isnan(found).any():
                missed += 1
            else:
                errors.append(np.linalg.norm(found - real))
    return errors, missed, false


def track_scores(model):
    ab.VIDEO = VIDEO
    ab.MODEL = model
    ab.HANDS = False
    print(f"Running {model} ...")
    begin = time.perf_counter()
    times, coords, world, scores, hands = ab.track_file()
    return coords, scores, time.perf_counter() - begin


def check(model, visibility, coords, scores, took, marks, width):
    points = coords.copy()
    points[scores < visibility] = np.nan  # the same filter as MIN_VISIBILITY in arbee_body.py
    row = {"model": model, "min_visibility": visibility, "device": ab.DEVICE, "workers": ab.worker_count(), "frames": len(points),
           "seconds": took, "frames_per_s": len(points) / max(took, 1e-9)}
    for name in MARKED:
        row[name + "_coverage"] = np.mean(~np.isnan(ab.joint(points, name)).any(axis=1))
    errors, missed, false = compare(points, marks)
    row["marked_points"] = len(errors) + missed
    row["missed_points"] = missed
    row["false_points"] = false
    row["error_median_px"] = np.median(errors) if errors else np.nan
    row["error_mean_px"] = np.mean(errors) if errors else np.nan
    row["error_median_shoulder_widths"] = row["error_median_px"] / width
    return row


def main():
    os.chdir(ab.ROOT)
    folder = project.results_folder(PERSONA, Path(VIDEO).stem, OUTPUT)
    folder.mkdir(parents=True, exist_ok=True)
    marks_path = folder / "marks.csv"

    marks = {}
    if MARK:
        if not marks_path.exists() or not read_marks(marks_path):
            print("Mark the joints in the window. It is shown like a mirror: click your own left and right.")
            mark_frames(marks_path)
        marks = read_marks(marks_path)
        if not marks:
            print("No frames were marked, so the error cannot be measured this time.")
    width = marked_width(marks)

    results = []
    for model in MODELS:
        coords, scores, took = track_scores(model)
        for visibility in sorted(set(VISIBILITIES) | {ab.MIN_VISIBILITY}):
            results.append(check(model, visibility, coords, scores, took, marks, width))

    names = list(results[0])
    with open(folder / "pose_check.csv", "w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(names)
        for row in results:
            writer.writerow([ab.cell(row[name]) for name in names])

    print()
    print("model  visibility  frames/s  coverage (L sh, R sh, L wr, R wr)  error median px  missed  false")
    for row in results:
        coverage = ", ".join(f"{row[name + '_coverage']:.0%}" for name in MARKED)
        print(f"{row['model']:6s} {row['min_visibility']:10.1f} {row['frames_per_s']:9.1f}  {coverage:33s}  "
              f"{row['error_median_px']:15.1f}  {row['missed_points']:3d}/{row['marked_points']:<3d} "
              f"{row['false_points']:4d}")
    print("missed = marked visible but not tracked, false = marked not visible (n) but tracked anyway")
    hidden = sum(np.isnan(real).any() for frame in marks.values() for real in frame.values())
    if marks and not hidden:
        print("No joint was marked as not visible (n), so 'false' cannot show anything for this video.")
    print(f"Saved in: {folder / 'pose_check.csv'}")


if __name__ == "__main__":
    main()
