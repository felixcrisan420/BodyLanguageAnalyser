# Face tracking for public speaking

The face component runs OpenFace 2.2.0 on a recording of one speaker. It follows the body component's workflow: build a normal profile for a speaker, review a scripted recording, and analyse individual talks. Pose, gaze and Action Unit measurements describe observable behaviour. See [the workflow](workflow.md) for recording and analysis steps.

## Windows quick start

From the repository root, use Python 3.12 or later for the desktop workflow:

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r Darius/requirements.txt
.\.venv\Scripts\python.exe Darius/app.py
```

Install the OpenFace 2.2.0 x64 release and landmark models, then select `FeatureExtraction.exe` in the app. You can also set `OPENFACE_BIN`. On Darius's workstation the app detects the installation under `D:\Work\Development\Tools\OpenFace\2.2.0`. [Windows setup](https://github.com/TadasBaltrusaitis/OpenFace/wiki/Windows-Installation) · [OpenFace 2.2.0 x64 release](https://github.com/TadasBaltrusaitis/OpenFace/releases/download/OpenFace_2.2.0/OpenFace_2.2.0_win_x64.zip) · [Landmark models](https://github.com/TadasBaltrusaitis/OpenFace/wiki/Model-download)

## Outputs

| File | Contents |
| --- | --- |
| `face_frames.csv` | `recording_id`, video `timestamp_ms`, frame number, tracking quality, head rotation, gaze angles and Action Units. |
| `face_windows.csv` | One-second windows with `recording_id,start_ms,end_ms`, tracking coverage, and each feature's mean, maximum and valid fraction. |
| `face_events.csv` | Intervals with low tracking coverage or sustained deviations from the speaker's normal head pose or gaze. |
| `face_frames.jsonl` | Full output per OpenFace frame, including landmarks, head translation and individual eye direction vectors. |
| `openface.csv`, `summary.json` | Original OpenFace measurements and run metadata. |
| `openface.avi` | Optional overlay for checking tracking. The app produces it automatically. |

Join face and body windows on `recording_id,start_ms,end_ms`. Use the same input file and ID for both components. The team CSV path reads PyAV presentation timestamps, the same clock used by Felix's body runner. A missing measurement is blank in CSV and null in JSONL. The JSONL retains OpenFace's original timestamps. See [OpenFace's output format](https://github.com/TadasBaltrusaitis/OpenFace/wiki/Output-Format) for coordinate and Action Unit conventions.

Speaker inputs and generated facial measurements are stored locally under `Darius/data/` or `Darius/outputs/`. Both directories are ignored by Git.
