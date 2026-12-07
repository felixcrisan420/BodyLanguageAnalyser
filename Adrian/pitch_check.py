"""Compare openSMILE F0 with a Praat cross-correlation pitch track."""

import argparse
import csv
from pathlib import Path

import numpy as np

if __package__:
    from .audio import SAMPLE_RATE, SAMPLES_PER_MS, read_audio
    from .voice_analysis import VoiceAnalyzer, pitch_hz
else:
    from audio import SAMPLE_RATE, SAMPLES_PER_MS, read_audio
    from voice_analysis import VoiceAnalyzer, pitch_hz


def compare_pitch(spans, analyzer, parselmouth):
    for span in spans:
        frames = analyzer.frames([span])
        voiced = frames.values[:, analyzer.pitch_index] > 0
        if not voiced.any():
            continue
        sound = parselmouth.Sound(span.samples.astype(float), sampling_frequency=SAMPLE_RATE)
        pitch = sound.to_pitch_cc(time_step=0.01, pitch_floor=60, pitch_ceiling=500)
        times = pitch.xs()
        frequencies = pitch.selected_array["frequency"]
        centers = (frames.start[voiced] + frames.end[voiced]) / 2
        f0 = pitch_hz(frames.values[voiced, analyzer.pitch_index])

        for center, smile_hz in zip(centers, f0, strict=True):
            relative_seconds = (center - span.start) / SAMPLE_RATE
            index = int(np.searchsorted(times, relative_seconds))
            neighbors = [i for i in (index - 1, index) if 0 <= i < len(times)]
            if not neighbors:
                continue
            nearest = min(neighbors, key=lambda i: abs(times[i] - relative_seconds))
            praat_hz = frequencies[nearest]
            if praat_hz <= 0 or abs(times[nearest] - relative_seconds) > 0.01:
                continue
            cents = 1200 * np.log2(smile_hz / praat_hz)
            yield center / SAMPLES_PER_MS, smile_hz, praat_hz, cents, int(abs(abs(cents) - 1200) <= 100)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--video", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True, help="Destination CSV.")
    args = parser.parse_args()
    try:
        import parselmouth
    except ImportError:
        parser.error("Install praat-parselmouth to run the pitch comparison.")

    rows = list(compare_pitch(read_audio(args.video), VoiceAnalyzer(), parselmouth))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(["timestamp_ms", "opensmile_hz", "praat_hz", "difference_cents", "near_octave"])
        writer.writerows(rows)

    if rows:
        errors = [abs(row[3]) for row in rows]
        print(f"{len(rows)} matched voiced frames; median absolute difference {np.median(errors):.1f} cents; "
              f"{sum(row[-1] for row in rows)} near-octave disagreements.")
    else:
        print("No voiced frames matched between openSMILE and Praat.")


if __name__ == "__main__":
    main()
