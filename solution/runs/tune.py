import csv
import itertools
import os
from pathlib import Path

import cv2  # before av (imported by arbee_body), otherwise windows hang in WSL
import numpy as np

import arbee_body as ab
import project
import script_check

PERSONAS = []  # personas to use, [] = all with a scripted video and a timeline

GROUPS = [  # FAST is not tuned (set it in arbee_body.py): scripted waving is milder than real gestures
    ({"STILL": [0.3, 0.4, 0.5, 0.6, 0.7],
      "STILL_MS": [1000, 2000, 3000]}, ["still_hands"]),
    ({"LEAN_DEG": [5, 7.5, 10, 12.5, 15]}, ["lean_left", "lean_right"]),
    ({"PITCH_DEG": [5, 10, 15, 20, 25]}, ["lean_forward", "lean_back"]),
]
KNOWN = ["none", "fast_hand", "still_hands", "lean_left", "lean_right", "lean_forward", "lean_back", "not_tracked"]
OTHER = [step for step, checks in script_check.EXPECTED.items()  # face and voice steps: not about the body limits
         if all(channel != "body" for channel, kinds in checks)]


def number(text):
    return float(text) if text else np.nan


def read_windows(path):
    with open(path, newline="") as file:
        rows = list(csv.DictReader(file))
    windows = []
    for row in rows:
        window = {name: number(value) for name, value in row.items() if name != "recording_id"}
        window["start_ms"] = int(window["start_ms"])
        window["end_ms"] = int(window["end_ms"])
        windows.append(window)
    return windows


def get_windows(persona):
    video = project.persona_file(persona, "scripted.mp4", ab.PERSONAS)
    folder = project.results_folder(persona, "scripted", ab.OUTPUT)
    path = folder / "body_windows.csv"
    if path.exists() and path.stat().st_mtime > video.stat().st_mtime:
        print(f"  using the saved tracking in {folder}")
        return read_windows(path)
    print(f"  tracking {video.name} (about as long as the video) ...")
    ab.SOURCE = "file"
    ab.VIDEO = str(video)
    ab.HANDS = False
    times, points, world, hands = ab.track_pose()
    columns, scale = ab.build_frames(times, points, world)
    windows = ab.build_windows(columns)
    folder.mkdir(parents=True, exist_ok=True)
    recording = project.recording_id(persona, "scripted")
    ab.write_frames(folder / "body_frames.csv", recording, columns)
    ab.write_windows(path, recording, windows)
    return windows


def read_timeline(path, windows):
    with open(path, newline="") as file:
        rows = list(csv.DictReader(file))
    truth = [None for _ in windows]  # None = not in the timeline, not scored
    for row in rows:
        if row["event"] in OTHER:
            continue
        if row["event"] not in KNOWN:
            raise ValueError(f"{path}: unknown event '{row['event']}', use one of {KNOWN}")
        start = float(row["start_s"]) * 1000
        end = float(row["end_s"]) * 1000
        for i, window in enumerate(windows):
            overlap = min(end, window["end_ms"]) - max(start, window["start_ms"])
            if overlap >= ab.WINDOW_MS / 2:
                truth[i] = truth[i] or set()
                if row["event"] != "none":
                    truth[i].add(row["event"])
    return truth


def predict(windows, persona):
    events = ab.build_events(windows, persona)
    found = [set() for _ in windows]
    for event in events:
        for i, window in enumerate(windows):
            if event["start_ms"] <= window["start_ms"] and window["end_ms"] <= event["end_ms"]:
                found[i].add(event["event"])
    return found


def score(values, kinds, people):
    for name, value in values.items():
        setattr(ab, name, value)
    counts = {kind: [0, 0, 0] for kind in kinds}  # found right, found wrong, missed
    for windows, persona, truth in people:
        for real, found in zip(truth, predict(windows, persona)):
            if real is None:
                continue
            for kind in kinds:
                counts[kind][0] += kind in real and kind in found
                counts[kind][1] += kind not in real and kind in found
                counts[kind][2] += kind in real and kind not in found
    f1 = {}
    for kind, (right, wrong, missed) in counts.items():
        f1[kind] = 1.0 if right + wrong + missed == 0 else 2 * right / (2 * right + wrong + missed)
    return float(np.mean(list(f1.values()))), f1


def search(grid, kinds, people, current):
    best = None
    for combo in itertools.product(*grid.values()):
        values = dict(zip(grid, combo))
        total, f1 = score(values, kinds, people)
        change = sum(abs(values[name] - current[name]) / current[name] for name in grid)
        if best is None or (total, -change) > (best[0], -best[2]):
            best = (total, values, change, f1)
    for name in grid:
        setattr(ab, name, current[name])
    return best[1], best[0], best[3]


def ready(persona):
    video = project.persona_file(persona, "scripted.mp4", ab.PERSONAS)
    timeline = project.persona_file(persona, "timeline.csv", ab.PERSONAS)
    return video.exists() and timeline.exists()


def main():
    os.chdir(ab.ROOT)
    ab.use_saved_limits()
    ab.use_saved_model()
    folders = sorted(path.name for path in Path(ab.PERSONAS).iterdir() if path.is_dir()) if Path(ab.PERSONAS).exists() else []
    chosen = [persona for persona in (PERSONAS or folders) if ready(persona)]
    data = {}
    for persona in chosen:
        print(f"{persona} ({project.name_of(persona)})")
        windows = get_windows(persona)
        base = None
        if project.persona_file(persona, "normal.csv", ab.PERSONAS).exists():
            base = ab.read_persona(persona)[0]
        else:
            print("  no normal values yet, comparing with the scripted video itself")
        timeline = project.persona_file(persona, "timeline.csv", ab.PERSONAS)
        data[persona] = (windows, base, read_timeline(timeline, windows))
    if not data:
        print("Nothing to tune on: record a scripted video for at least one persona first.")
        return

    names = [name for grid, kinds in GROUPS for name in grid]
    current = {name: getattr(ab, name) for name in names}
    everyone = list(data.values())

    print()
    print(f"Tuned on {len(data)} persona(s):")
    suggested = {}
    rows = []
    for grid, kinds in GROUPS:
        before, _ = score({name: current[name] for name in grid}, kinds, everyone)
        values, total, f1 = search(grid, kinds, everyone, current)
        suggested.update(values)
        detail = ", ".join(f"{kind} {value:.2f}" for kind, value in f1.items())
        print(f"  {', '.join(grid)}: F1 {before:.2f} in use -> {total:.2f} tuned ({detail})")
        if not any(kind in real for _, _, truth in everyone for real in truth if real for kind in kinds):
            print(f"    no {' or '.join(kinds)} in any timeline: only tuned to avoid false alarms")
        for name in grid:
            rows.append([name, current[name], values[name], round(before, 3), round(total, 3)])

    if len(data) > 1:
        print()
        print("Check on a persona left out of tuning:")
        for left_out in data:
            others = [data[p] for p in data if p != left_out]
            parts = []
            for grid, kinds in GROUPS:
                values, _, _ = search(grid, kinds, others, current)
                total, _ = score(values, kinds, [data[left_out]])
                parts.append(f"{', '.join(grid)} F1 {total:.2f}")
            for name in names:
                setattr(ab, name, current[name])
            print(f"  {left_out}: {' | '.join(parts)}")
    else:
        print()
        print("Only one persona: add a second take or person to check the values on someone not used for tuning.")

    path = Path(ab.OUTPUT) / "tuning.csv"
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["limit", "in_use", "suggested", "group_f1_in_use", "group_f1_tuned"])
        writer.writerows(rows)

    print()
    print("Suggested limits: " + ", ".join(f"{name} {suggested[name]}" for name in names))
    print(f"Saved in: {path}")
    print("Press 'Apply tuned limits' in the app to use them (or copy them into arbee_body.py).")


if __name__ == "__main__":
    main()
