"""Command-line runner for the project's voice component."""

import argparse
import csv
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import av
import opensmile

if __package__:
    from .audio import SAMPLE_RATE, SAMPLES_PER_MS, find_pauses, read_audio
    from .voice_analysis import FRAME_SIGNALS, WINDOW_MS, WINDOW_SIGNALS, VoiceAnalyzer
else:
    from audio import SAMPLE_RATE, SAMPLES_PER_MS, find_pauses, read_audio
    from voice_analysis import FRAME_SIGNALS, WINDOW_MS, WINDOW_SIGNALS, VoiceAnalyzer


def write_csv(path, recording_id, columns, rows):
    with path.open("w", encoding="utf-8", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["recording_id", *columns])
        writer.writerows((recording_id, *row) for row in rows)


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--video", type=Path, required=True, help="Original recording or audio file.")
    parser.add_argument("--recording-id", required=True, help="ID used by the body and face CSVs.")
    parser.add_argument("--output", type=Path, required=True, help="Per-recording results directory.")
    parser.add_argument("--baseline", type=Path, help="Normal speaking recording for the same speaker.")
    parser.add_argument("--pause-dbfs", type=float, default=-45, help="Pause RMS threshold in dBFS.")
    parser.add_argument("--min-pause-ms", type=int, default=200, help="Shortest reported pause.")
    args = parser.parse_args()
    args.recording_id = args.recording_id.strip()
    if not args.recording_id:
        parser.error("--recording-id must not be blank.")
    if not -120 <= args.pause_dbfs < 0:
        parser.error("--pause-dbfs must be between -120 (inclusive) and 0 (exclusive).")
    if args.min_pause_ms <= 0:
        parser.error("--min-pause-ms must be positive.")
    return parser, args


def run(args):
    spans = read_audio(args.video)
    analyzer = VoiceAnalyzer()
    frames = analyzer.frames(spans)
    baseline = analyzer.baseline(analyzer.frames(read_audio(args.baseline))) if args.baseline else None
    pauses = find_pauses(spans, args.pause_dbfs, args.min_pause_ms)
    summary = {
        "recording_id": args.recording_id,
        "clock": "audio_pts",
        "sample_rate_hz": SAMPLE_RATE,
        "window_ms": WINDOW_MS,
        "feature_set": "eGeMAPSv02",
        "opensmile_version": opensmile.__version__,
        "pyav_version": av.__version__,
        "pause_threshold_dbfs": args.pause_dbfs,
        "min_pause_ms": args.min_pause_ms,
        "baseline_pitch_semitones": baseline[0] if baseline else None,
        "baseline_loudness": baseline[1] if baseline else None,
    }

    args.output.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=args.output) as directory:
        staging = Path(directory)
        write_csv(
            staging / "voice_frames.csv", args.recording_id,
            ["timestamp_ms", "end_ms", *FRAME_SIGNALS, *analyzer.feature_names],
            analyzer.frame_rows(frames),
        )
        write_csv(
            staging / "voice_windows.csv", args.recording_id,
            ["start_ms", "end_ms", *WINDOW_SIGNALS,
             *(f"egemaps_{name}" for name in analyzer.functional_names)],
            analyzer.window_rows(spans, frames, pauses, baseline),
        )
        write_csv(
            staging / "voice_pauses.csv", args.recording_id,
            ["start_ms", "end_ms", "duration_ms"],
            ((start / SAMPLES_PER_MS, end / SAMPLES_PER_MS, (end - start) / SAMPLES_PER_MS)
             for start, end in pauses),
        )
        (staging / "voice_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
        for file in staging.iterdir():
            file.replace(args.output / file.name)


def main():
    parser, args = parse_args()
    try:
        run(args)
    except (OSError, ValueError, av.error.FFmpegError) as error:
        parser.exit(1, f"Voice analysis failed: {error}\n")
    print(f"Voice analysis saved to {args.output}")


if __name__ == "__main__":
    main()
