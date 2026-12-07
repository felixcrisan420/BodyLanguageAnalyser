# Body movement workflow (ARBEE component)

All commands run in PowerShell from the project folder. The scripts are in `runs/` and work from any folder; their settings are at the top of each file.

## Where we left off (3 Dec)

- Everything below is built and tested with synthetic data, generated videos and the real camera (with nobody in front of it).
- Not yet done with a real person: Step 1 for F01. Next: run it, then send the output of `tune.py` for checking.
- `recordings/` is empty (`demo.mp4` was removed); its results are still in `outputs/demo/`.
- Detailed checklist and results: `steps.txt`. Camera and environment setup: `start.txt`.

## Once: get ready

```powershell
cd D:\Programming\Projects\BodyLanguaeAnalyser\BodyLanguageAnalyser
venv\Scripts\activate
```

- Fixed camera, good light, framed from the waist up with the hips in view. Note the spot: every video of the same person should use the same setup.
- In `runs/arbee_body.py` set `MODEL = "lite"` (pose check: as accurate as full, faster).

## Step 1: make a persona (once per person, about 5 min)

In `runs/record_persona.py`:

```python
PERSONA = "F01"   # first letter of the first name + two digits
NAME = "Felix01"  # first name + the same two digits
```

```powershell
python runs/record_persona.py
```

1. 90 s normal video: talk naturally, topics appear at the bottom of the window.
2. About 2 min scripted video: follow the text at the top. Yellow = get ready, green = do it now. `q` stops (nothing is saved).
3. Automatically: `recordings/F01_normal.mp4`, `recordings/F01_scripted.mp4`, `personas/F01/timeline.csv`, `personas/F01/normal.csv`, the persona added to `settings.yaml`, and the tuning result.

Repeat for each teammate (`G01` / `George01`, ...). It never overwrites existing videos; to redo one part, delete that video or remove the other parts from `PARTS`.

## Step 2: set the limits (after 2 or more personas)

```powershell
python runs/tune.py
```

It tunes `FAST`, `STILL`, `STILL_MS`, `LEAN_DEG`, `PITCH_DEG` on everyone and checks each persona left out of tuning. If the left-out scores hold up, copy the printed values into the top of `runs/arbee_body.py`. With only one persona, keep the defaults or use its values carefully.

## Step 3: record a talk

- Windows Camera app, Settings, Video quality: the largest option (2560x1440, 30 fps).
- Same spot, light and distance as the persona recordings.
- Save it as, for example, `recordings/F01_talk1.mp4`.

## Step 4: analyse the talk

In `runs/arbee_body.py`:

```python
SOURCE = "file"
VIDEO = "recordings/F01_talk1.mp4"
PERSONA = "F01"
```

```powershell
python runs/arbee_body.py
```

Results in `outputs/F01_talk1/`:

| File | What | For |
|---|---|---|
| `body_frames.csv` | joints, wrist tracks, speed, acceleration, leans per frame | gesture teammate |
| `body_windows.csv` | averages and valid fractions per window | group emphasis model |
| `body_events.csv` | readable moments compared with the persona's normal | review, presentation |
| `hands_frames.csv` | 21 points per hand per frame | finger work later |

## Step 5: show it

In `runs/show_events.py` set `VIDEO = "recordings/F01_talk1.mp4"`.

```powershell
python runs/show_events.py
```

A window plays the video with skeleton, event timeline and meanings (space = pause, `q` = close). It saves `F01_talk1_events.mp4` and `events_sheet.jpg` (one picture per event) for the presentation.

## Step 6: check the pose model (once, for paper section 3.2)

In `runs/pose_check.py` set `VIDEO` to one of the talks.

```powershell
python runs/pose_check.py
```

Click the shoulders and wrists on the frames shown; mark a few hidden joints with `n` so the `MIN_VISIBILITY` test has something to measure. It prints coverage, error, missed and false points for lite / full / heavy and for each `MIN_VISIBILITY` value.

## Order at a glance

```
record_persona.py (each person) -> tune.py -> copy limits into arbee_body.py
Camera app talk -> arbee_body.py (PERSONA set) -> show_events.py
                                               -> pose_check.py (once)
```

## Things to watch

- `record_persona.py` should print `Camera size: 2560x1440`. If it shows less, another app (Teams, Zoom, Camera app) is holding the camera.
- "only N usable seconds": you were partly out of frame.
- "this video is X fps, the normal video was Y fps": the talk was recorded with different camera settings than the persona. Acceleration depends on frame rate, so keep one setup per person.
- Live mode (`SOURCE = "live"`) is only for a quick look: with tracking it reaches 14-23 fps on this laptop. Record first, analyse with file mode.
- Forward/back lean (`torso_pitch_deg`) is not trusted yet: on the demo it followed the arms. The scripted take's lean steps will show whether it works.

## Later: iPhone camera

- As a webcam (Camo, iVCam, EpocCam, DroidCam): same steps with `CAMERA = 1` in `record_persona.py`, and the phone selected in the Camera app. Probe the size and frame rate that come through first.
- Recording on the phone (4K / 60 fps, best for finger micro-movements): set Formats to Most Compatible, HDR Video off, hold the phone horizontally. Needs two additions before the persona recording works: automatic rotation and a beep to sync the scripted timeline.
- Either way: one camera setup per persona.
