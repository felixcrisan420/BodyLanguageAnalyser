# Gesture style

Co-speech gesture component of the Body Language Analyser. It takes the original recording, follows the
speaker's wrists with MediaPipe Pose Landmarker, finds gestures with wrist-motion rules (our choice in the
paper instead of a trained model) and describes the speaker's gesture style, following Mix-StAGE's split
between speaker-level style and observable attributes. It runs on its own; it only shares the team's
conventions (recording ID, video timestamps, 1 s windows) so its tables join with body, face and voice.

## Setup

Python 3.12, 64-bit (as for the voice component). mediapipe 0.10.21 has no wheels for Python 3.13.

```
python -m pip install -r Claudio/requirements.txt
```

The first run downloads the MediaPipe pose model (lite, ~6 MB) into `Claudio/models/`.

## Desktop app

```
python Claudio/app.py
```

Three steps, like the other apps: **1. Normal style** (once per speaker, normal video),
**2. Scripted video**, **3. Analyse talk**. Each asks for the video. Results go to `Claudio/data/` (not in git).

## Command line

```
python Claudio/gesture_style.py --video normal.mp4 --recording-id F01_normal --output Claudio/data/results/F01/normal
python Claudio/review.py baseline Claudio/data/results/F01/normal/gesture_style.csv Claudio/data/personas/F01/normal.json

python Claudio/gesture_style.py --video talk1.mp4 --recording-id F01_talk1 --output Claudio/data/results/F01/talk1
python Claudio/review.py events Claudio/data/results/F01/talk1/gesture_style.csv Claudio/data/personas/F01/normal.json Claudio/data/results/F01/talk1/gesture_review.csv
python Claudio/plot_gestures.py --results Claudio/data/results/F01/talk1
```

`--frames` instead of `--video` reuses a frames file already made (ours, or the body runner's
`body_frames.csv`, which has the same wrist columns) and skips tracking.

## Outputs

| File | Contents |
|---|---|
| `gesture_frames.csv` | Per video frame: wrists relative to the chest in shoulder widths (smoothed 150 ms), wrist speed, shoulder width in px |
| `gesture_events.csv` | One row per gesture: start/end, arm (left, right, both), duration, amplitude, reach, height, peak and mean speed, beat-like, pattern id and count |
| `gesture_windows.csv` | 1 s windows `[start_ms, end_ms)`: share of the second with a gesture (any, left, right, both), gestures and beat-like gestures starting, largest amplitude and speed, repeated pattern, `gesture_valid` |
| `gesture_style.csv` | Per 30 s segment and `all`: gestures per minute, time gesturing, arm shares, dominant arm, mean duration/size/speed, share high, repeated and beat-like |
| `gesture_review.csv` | Segments whose style differs from the speaker's normal style (same columns as the other events files) |
| `summary.json`, `gestures_timeline.png` | Run settings and counts; wrist speed and gesture bars to check against the video |

Join with the other components on `recording_id,start_ms,end_ms` (`join_windows.py`, left join from the video
timeline). Blank = not tracked, 0 = tracked and no gesture.

## Checking

- `python -m unittest test_gestures` inside `Claudio/` (generated recordings, no video needed).
- `check_gestures.py <gesture_events.csv> <marks.csv>`: precision, recall, F1 and arm agreement against
  gestures marked by hand (`start_ms,end_ms,arm`), the check proposed in the paper.

Thresholds (top of `gesture_style.py` and `review.py`) are starting values. They find 11/11 gestures on the
generated recordings, which only shows the code works; they still need tuning on real recordings. The rules do
not separate iconic, metaphoric or emblematic gestures; beat-like is a candidate to check in the video.
Mix-StAGE and Speech2Gesture generate gestures, so they are not run here; an LSTM could be compared with the
rules once there are labelled gestures (slide 14).
