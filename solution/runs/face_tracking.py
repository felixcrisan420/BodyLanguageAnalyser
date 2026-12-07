"""Extract timestamped single-speaker face measurements with OpenFace 2.x."""

import argparse
import csv
import json
import math
import os
from pathlib import Path
import re
import shutil
import subprocess
import tempfile

from team_outputs import write_team_tables


POSE_TRANSLATION = ("pose_Tx", "pose_Ty", "pose_Tz")
POSE_ROTATION = ("pose_Rx", "pose_Ry", "pose_Rz")
GAZE_LEFT = ("gaze_0_x", "gaze_0_y", "gaze_0_z")
GAZE_RIGHT = ("gaze_1_x", "gaze_1_y", "gaze_1_z")
GAZE_ANGLES = ("gaze_angle_x", "gaze_angle_y")
LANDMARKS = tuple((f"x_{i}", f"y_{i}") for i in range(68))
REQUIRED_COLUMNS = {
    "frame", "timestamp", "confidence", "success",
    *POSE_TRANSLATION, *POSE_ROTATION, *GAZE_LEFT, *GAZE_RIGHT, *GAZE_ANGLES,
    *(column for point in LANDMARKS for column in point),
}


def confidence_threshold(value):
    threshold = float(value)
    if not 0 <= threshold <= 1:
        raise ValueError("minimum confidence must be between 0 and 1")
    return threshold


def number(row, field):
    value = float(row[field])
    return value if math.isfinite(value) else None


def vector(row, fields):
    values = [number(row, field) for field in fields]
    return values if all(value is not None for value in values) else None


def convert_frames(csv_path, jsonl_path, min_confidence):
    """Write all frames in source order, preserving gaps as null measurements."""
    frame_count = accepted = detected = 0
    last_frame = 0
    last_timestamp = None
    with csv_path.open(encoding="utf-8-sig", newline="") as source, \
            jsonl_path.open("w", encoding="utf-8", newline="\n") as destination:
        reader = csv.reader(source, skipinitialspace=True, strict=True)
        columns = [field.strip() for field in next(reader, [])]
        missing = REQUIRED_COLUMNS.difference(columns)
        if missing:
            raise ValueError(f"OpenFace CSV is missing columns: {', '.join(sorted(missing))}")
        if len(set(columns)) != len(columns):
            raise ValueError("OpenFace CSV has duplicate column names")
        intensity = sorted(field for field in columns if re.fullmatch(r"AU\d{2}_r", field))
        presence = sorted(field for field in columns if re.fullmatch(r"AU\d{2}_c", field))
        if not intensity or not presence:
            raise ValueError("OpenFace CSV needs both AU intensity and presence columns")

        for values in reader:
            if not values:
                continue
            try:
                row = dict(zip(columns, values, strict=True))
                frame = int(row["frame"])
                timestamp = number(row, "timestamp")
                confidence = number(row, "confidence")
                success_value = int(row["success"])
                if frame <= last_frame or timestamp is None or timestamp < 0:
                    raise ValueError("invalid frame number or timestamp")
                if last_timestamp is not None and timestamp < last_timestamp:
                    raise ValueError("timestamps are out of order")
                if success_value not in (0, 1):
                    raise ValueError("success must be 0 or 1")
                success = bool(success_value)
                usable = success and confidence is not None and min_confidence <= confidence <= 1
                features = None
                if usable:
                    rotation = vector(row, POSE_ROTATION)
                    features = {
                        "head_pose": {
                            "translation_xyz_mm": vector(row, POSE_TRANSLATION),
                            "rotation_xyz_deg": [math.degrees(angle) for angle in rotation]
                            if rotation is not None else None,
                        },
                        "gaze": {
                            "left_xyz": vector(row, GAZE_LEFT),
                            "right_xyz": vector(row, GAZE_RIGHT),
                            "angles_xy_rad": vector(row, GAZE_ANGLES),
                        },
                        "landmarks_xy_px": [vector(row, point) for point in LANDMARKS],
                        "action_unit_intensity": {field[:4]: number(row, field) for field in intensity},
                        "action_unit_presence": {field[:4]: number(row, field) for field in presence},
                    }
            except ValueError as error:
                raise ValueError(f"OpenFace CSV line {reader.line_num}: {error}") from error

            record = {
                "frame": frame,
                "timestamp_s": timestamp,
                "tracking_success": success,
                "tracking_confidence": confidence,
                "features": features,
            }
            destination.write(json.dumps(record, allow_nan=False, separators=(",", ":")) + "\n")
            frame_count += 1
            detected += success
            accepted += usable
            last_frame = frame
            last_timestamp = timestamp

    if not frame_count:
        raise ValueError("OpenFace CSV has no frames. Check whether OpenFace can decode the video.")
    return {
        "schema_version": 1,
        "total_frames": frame_count,
        "tracking_success_frames": detected,
        "accepted_frames": accepted,
        "accepted_frame_fraction": accepted / frame_count,
        "min_tracking_confidence": min_confidence,
        "last_timestamp_s": last_timestamp,
    }


def extract(video, executable, output_dir, tracked):
    binary_name = "FeatureExtraction.exe" if os.name == "nt" else "FeatureExtraction"
    binary = shutil.which(os.fspath(executable) if executable else binary_name)
    if not binary:
        raise ValueError(f"Cannot find {executable or binary_name}. Set --openface to its full path.")
    binary_path = Path(binary).resolve()
    command = [
        str(binary_path), "-f", str(video), "-out_dir", str(output_dir),
        "-of", "openface", "-2Dfp", "-pose", "-gaze", "-aus",
    ]
    if tracked:
        command.append("-tracked")
    subprocess.run(command, cwd=binary_path.parent, check=True)
    csv_path = output_dir / "openface.csv"
    if not csv_path.is_file():
        raise ValueError("OpenFace produced no CSV. Check the video and the OpenFace model installation.")
    if tracked and not (output_dir / "openface.avi").is_file():
        raise ValueError("OpenFace produced no tracking overlay. Check the video codec support.")
    return csv_path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--video", type=Path, help="Local recording of one speaker")
    source.add_argument("--csv", type=Path, help="Existing single-face OpenFace CSV")
    parser.add_argument("--openface", help="Path to FeatureExtraction, or set OPENFACE_BIN")
    parser.add_argument("--output", type=Path, required=True, help="New run output directory")
    parser.add_argument("--min-confidence", type=float, default=0.8)
    parser.add_argument("--tracked-video", action="store_true", help="Write an OpenFace tracking overlay")
    parser.add_argument("--recording-id", help="Team recording ID, for example F01_talk1, to write joinable CSVs")
    parser.add_argument("--reference-video", type=Path, help="Original recording for timestamp alignment of --csv")
    args = parser.parse_args()
    if args.reference_video and (not args.csv or not args.recording_id):
        parser.error("--reference-video requires --csv and --recording-id")
    if args.recording_id is not None and not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]*", args.recording_id):
        parser.error("--recording-id must use letters, numbers, underscores, or hyphens")
    if args.csv and (args.tracked_video or args.openface):
        parser.error("--tracked-video and --openface require --video")
    try:
        threshold = confidence_threshold(args.min_confidence)
        input_path = (args.video or args.csv).resolve(strict=True)
        if not input_path.is_file():
            raise ValueError(f"Expected an input file: {input_path}")
        output_dir = args.output.resolve()
        if output_dir.exists():
            raise FileExistsError(f"Output directory already exists: {output_dir}")
        output_dir.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(prefix=".openface-", dir=output_dir.parent) as temp:
            run_dir = Path(temp) / "run"
            run_dir.mkdir()
            csv_path = run_dir / "openface.csv"
            if args.video:
                extract(input_path, args.openface or os.environ.get("OPENFACE_BIN"), run_dir, args.tracked_video)
            else:
                shutil.copyfile(input_path, csv_path)
            summary = convert_frames(csv_path, run_dir / "face_frames.jsonl", threshold)
            summary["source_file"] = input_path.name
            if args.recording_id:
                video = input_path if args.video else args.reference_video
                if video:
                    video = video.resolve(strict=True)
                summary["recording_id"] = args.recording_id
                summary["team_timeline"] = write_team_tables(run_dir, args.recording_id, video)
            (run_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
            run_dir.rename(output_dir)
    except (OSError, RuntimeError, ValueError, csv.Error, subprocess.CalledProcessError) as error:
        parser.exit(1, f"Face tracking failed: {error}\n")

    print(f"Accepted {summary['accepted_frames']}/{summary['total_frames']} frames.")
    print(f"Results saved to {output_dir}")


if __name__ == "__main__":
    main()
