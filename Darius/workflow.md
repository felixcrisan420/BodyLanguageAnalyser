# Face analysis workflow

Use the same persona ID and original recording as the body component. The matching ID for persona `D01`, talk `talk1`, is `D01_talk1`.

## Once per speaker

1. Record a normal speaking clip, ideally about 90 seconds, with a fixed camera and good lighting. Keep the speaker's face clearly visible. Reuse the team's normal recording when the framing works for face tracking.
2. Open the app, enter the persona ID and choose **Make persona from normal video**. Choose the recording. The baseline uses the median head pose and gaze angle across windows with at least 50% coverage for that measurement.
3. Choose **Analyse scripted video** and load the team's practice clip. For a face-specific check, talk normally between deliberate left/right head turns, glances up/down, and a short period with your face out of view. Review the event times and overlay against what the speaker actually did.

## Each talk

1. Use the same room and camera position as the normal recording. Record with sound if the team will also analyse voice.
2. Enter the matching persona and talk ID, choose **Analyse talk**, and select the original video.
3. Use **Review events** to see flagged intervals and **Open overlay** to inspect the tracking. To open a scripted run, set the talk field to `scripted`.
4. The folder for a talk is `Darius/data/results/<persona>/<talk>/`. The normal baseline is `Darius/data/personas/<persona>/normal.json`. Use the CSVs for integration and keep the raw data local.

Each window covers `[start_ms, end_ms)`. Events require at least two consecutive one-second windows. Review rules use a head yaw change of at least 20°, a pitch change of at least 15°, a gaze angle change of at least 0.25 radians, or usable tracking below 50%. The pose and gaze rules use deviations from the persona baseline. The thresholds are defaults for human review and haven't been tuned against labelled team recordings.

## Run the steps from PowerShell

From the repository root after installing the requirements:

```powershell
$python = ".\.venv\Scripts\python.exe"
$env:OPENFACE_BIN = "D:\Work\Development\Tools\OpenFace\2.2.0\FeatureExtraction.exe"
& $python Darius/face_tracking.py --video normal.mp4 --recording-id D01_normal --output Darius/outputs/D01_normal
& $python Darius/review.py baseline Darius/outputs/D01_normal/face_windows.csv Darius/outputs/D01_normal/normal.json
& $python Darius/face_tracking.py --video talk.mp4 --recording-id D01_talk1 --output Darius/outputs/D01_talk1 --tracked-video
& $python Darius/review.py events Darius/outputs/D01_talk1/face_windows.csv Darius/outputs/D01_normal/normal.json Darius/outputs/D01_talk1/face_events.csv
```

Use a new output directory for each run. Omit `--recording-id` for the original standalone JSONL export without PyAV. The runner can also import an existing OpenFace CSV produced with `-2Dfp -pose -gaze -aus`. When generating team CSVs from it, pass `--csv` and `--reference-video` with the original recording. Without a reference video, the team tables use the OpenFace CSV clock and `summary.json` identifies that fallback.
