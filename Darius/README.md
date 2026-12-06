# Face tracking for public speaking

This component runs OpenFace on a local recording of one speaker. It exports facial landmarks, head pose, gaze estimates, and Facial Action Units with timestamps so the team can align them with body and audio measurements later. Use footage with one prominent face in view for the best tracking.

## Setup

- Python 3.10 or later. The wrapper uses the standard library.
- OpenFace 2.2.0, a release of the OpenFace 2.x toolkit covered in the literature review. On Windows, extract the [x64 release archive](https://github.com/TadasBaltrusaitis/OpenFace/releases/download/OpenFace_2.2.0/OpenFace_2.2.0_win_x64.zip), install the Visual C++ runtime if needed, and follow the model download instructions in the OpenFace install directory. On Linux or macOS, follow the upstream build instructions. [Windows setup](https://github.com/TadasBaltrusaitis/OpenFace/wiki/Windows-Installation) · [OpenFace installation and documentation](https://github.com/TadasBaltrusaitis/OpenFace/wiki)

## Run

From the repository root in PowerShell, point the script at the installed executable and your recording.

```powershell
python Darius/face_tracking.py --video "speaker.mp4" --openface "C:/OpenFace/FeatureExtraction.exe" --output Darius/outputs/demo --tracked-video
```

Omit `--tracked-video` to skip the overlay. Set `OPENFACE_BIN` or add `FeatureExtraction` to PATH to omit `--openface`. Use a new output directory for each run.

To export an existing OpenFace CSV without the executable, generate the CSV with OpenFace's `-2Dfp -pose -gaze -aus` flags and run the following command. [OpenFace CLI reference](https://github.com/TadasBaltrusaitis/OpenFace/wiki/Command-line-arguments)

```powershell
python Darius/face_tracking.py --csv "speaker.csv" --output Darius/outputs/imported
```

## Outputs

| File | Contents |
| --- | --- |
| `openface.csv` | Original OpenFace measurements for inspection. |
| `face_frames.jsonl` | One JSON record per frame. Use `timestamp_s` to align with other streams from the same recording. |
| `summary.json` | Schema version, source filename, frame counts, usable coverage, and confidence threshold. |
| `openface.avi` | Optional overlay for visually checking the tracking. |

Each record has `frame`, `timestamp_s`, `tracking_success`, `tracking_confidence`, and `features`. When tracking fails or confidence falls below the `--min-confidence` setting (default 0.8), the record keeps its timestamp and sets `features` to `null`. Valid records contain:

- `head_pose` with XYZ translation in millimetres and XYZ rotation in degrees, corresponding to pitch, yaw, and roll.
- `gaze` with the image-left and image-right eye direction vectors and the combined gaze angles in radians.
- `landmarks_xy_px` with 68 indexed facial landmarks in pixel coordinates.
- `action_unit_intensity` and `action_unit_presence` keyed by Action Unit ID. Presence values are 0 or 1.

Non-finite measurements become JSON `null`. Coordinate conventions follow OpenFace. The outputs describe visible behaviour. Interpreting eye contact, emotion, or speaking quality would require additional evidence and validation. Keep recordings and derived facial data out of Git. [OpenFace output format](https://github.com/TadasBaltrusaitis/OpenFace/wiki/Output-Format)
