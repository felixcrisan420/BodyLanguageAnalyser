import csv
import os

import cv2  # before av (imported by arbee_body), otherwise windows hang in WSL

import arbee_body as ab
import project

PERSONA = "F01"  # which persona to make (see data/settings.yaml)
MIN_WINDOWS = 60  # warn if the normal video has fewer usable seconds than this


def make(persona):
    os.chdir(ab.ROOT)
    name = project.name_of(persona)
    video = project.persona_file(persona, "normal.mp4", ab.PERSONAS)
    if not video.exists():
        print(f"No normal video for {persona} yet: {video}")
        return False

    ab.use_saved_model()
    ab.SOURCE = "file"
    ab.VIDEO = str(video)
    ab.HANDS = False
    print(f"Making persona {persona} ({name}) from {video.name} ...")
    times, points, world, hands = ab.track_pose()
    columns, scale = ab.build_frames(times, points, world)
    windows = ab.build_windows(columns)
    frames_folder = project.results_folder(persona, "normal", ab.OUTPUT)  # the gesture normal style reads these
    frames_folder.mkdir(parents=True, exist_ok=True)
    ab.write_frames(frames_folder / "body_frames.csv", project.recording_id(persona, "normal"), columns)
    fps = len(times) / max((times[-1] - times[0]) / 1000, 1e-9) if len(times) > 1 else 0

    folder = video.parent
    ab.write_windows(folder / "normal_windows.csv", persona, windows)
    with open(folder / "normal.csv", "w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["persona", "name", "feature", "usual", "valid_windows", "video", "fps", "model"])
        for feature in ab.FEATURES:
            valid = sum(row[feature + "_valid"] >= ab.MIN_VALID for row in windows)
            value = ab.usual(windows, feature)
            writer.writerow([persona, name, feature, ab.cell(value), valid, video.name, round(fps, 1), ab.MODEL])
            print(f"  {feature:18s} normal {value:8.3f}   from {valid} seconds")

    usable = sum(row["left_wrist_speed_valid"] >= ab.MIN_VALID for row in windows)
    lean = sum(row["torso_lean_deg_valid"] >= ab.MIN_VALID for row in windows)
    if usable < MIN_WINDOWS:
        print(f"Warning: only {usable} usable seconds, record at least {MIN_WINDOWS} s of normal talking.")
    if lean < usable / 2:
        print(f"Warning: hips were in view for only {lean} seconds, so the lean values are uncertain.")
    print(f"Video: {fps:.0f} fps. Record the talks you compare with at the same camera settings.")
    print(f"Saved in: {folder}")
    print(f"Wrist tracks of the normal video: {frames_folder / 'body_frames.csv'}")
    return True


if __name__ == "__main__":
    make(PERSONA)
