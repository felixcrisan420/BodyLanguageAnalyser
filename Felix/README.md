# Body Language Analyser

This repository contains the technical work for the Body Language Analyser.
It has 4 branches, one for each chapter of the paper covering ARBEE, OpenFace 2.0, Mix-StAGE, and voice analysis with openSMILE and eGeMAPS.
The branches cover body movement, facial behaviour, co-speech gestures, and vocal features, respectively.

## This branch: body movement (ARBEE)

Inspired by ARBEE (Luo et al.), where mean hand acceleration alone explained about 10% of perceived arousal.
From a recorded presentation, this component measures:

- wrist speed and acceleration (in shoulder widths per second)
- sideways lean, and an experimental forward/back lean
- moments where these change compared with the person's own normal ("events"), with a short note on what ARBEE found about energy (arousal)
- ARBEE's upper-body movement features (hands, elbows and shoulders: speed, acceleration, jerk) and pose features, for the group's model

It reports observable changes. It does not say what a person feels. Detecting perceived emphasis is the group's combined model, which uses this component's per-window features.

## Quick start

```powershell
cd D:\Programming\Projects\BodyLanguaeAnalyser\BodyLanguageAnalyser
venv\Scripts\activate
pip install -r requirements.txt
python runs/app.py
```

The models go in `data/checkpoints/`:

- `pose_landmarker_lite.task`, `pose_landmarker_full.task`, `pose_landmarker_heavy.task` from https://ai.google.dev/edge/mediapipe/solutions/vision/pose_landmarker#models
- `hand_landmarker.task` from https://ai.google.dev/edge/mediapipe/solutions/vision/hand_landmarker#models

WSL setup and camera troubleshooting are in `start.txt`. To run each script on its own, without the app, see `workflow.md`.

## The app

`python runs/app.py` opens one window. Each button runs one step in the background and its output appears at the bottom. Nothing runs by itself: you press each step when you are ready.

| Part | What it does |
|---|---|
| **Personas** | All people. **+ New** asks for a first name and gives the next free ID: first letter + number (`F01` / `Felix01`, `F02` / `Florin02`, ...). `3/3` shows how much of the setup is done. |
| **Persona setup** | The three setup steps for the selected persona, each with a mark: ✓ done, ○ to do, ! out of date (normal video newer than the normal values). |
| **Event limits** | Tunes the event limits on every persona's scripted video, applies the result, or goes back to the defaults. |
| **Talks** | The talks of the selected persona, with what has been done for each. |
| **Output** | The messages of the running step, how long it has been running, and a Stop button. |

## Step by step

### A. Once per person

1. **+ New**: type the first name. The app assigns the ID and creates `data/personas/<ID>/`.
2. **1 Record normal video** (90 s): a full screen window opens.
   - First a "get in position" screen shows live whether your shoulders, wrists and hips are in view. Stand where you will talk and press SPACE (or click) to start.
   - Talk naturally about the topic on screen. It changes every 30 s: the next topic shows large for the last 3 s,
     and the new one shows large for 2 s with a red flash, so you can read it in time.
   - The preview is mirrored like a mirror. The saved video is not.
3. **2 Record scripted video** (about 3.5 min): the same full screen window.
   - Before each step you get 10 s to get ready: the next instruction in large text and a countdown that turns red in the last 3 s.
   - When the step starts, the screen edge flashes red and the instruction stays large in green for 5 s, then moves to the top.
   - The steps: talk normally, wave one hand fast, hands still, lean left, lean right, lean forward, lean back, fast gestures, hide your right hand, talk normally.
   - The script knows when each step happened, so it writes `timeline.csv` itself.
   After each recording a review screen shows the length, size, fps, how much of the time your shoulders,
   wrists and hips were in view, and any warnings (for example "Hips out of view during 'Lean to your left'").
   **Proceed** (Enter or click) keeps it, **Start over** (R) throws it away and goes back to the start screen.
   Kept videos are registered in `data/settings.yaml` with these details: persona videos are never picked by hand.
4. **3 Make persona**: reads the normal video and saves the person's normal values (`normal.csv`).

`Q` stops a recording. Then nothing is saved and nothing is overwritten: a recording is written to a temporary file and only renamed at the end. Recording again asks before replacing.

### B. Event limits (after 2 or more personas)

5. **Tune on all personas**: tries many limit values (`STILL`, `STILL_MS`, `LEAN_DEG`, `PITCH_DEG`) against every scripted timeline. `FAST` is not tuned, see below. It reports the score (F1) before and after, and checks each persona left out of tuning.
6. **Apply tuned**: saves the suggested limits in `data/settings.yaml`. Every analysis uses them from then on. **Defaults** goes back to the values at the top of `runs/arbee_body.py`.

### C. Each talk

7. Record the talk with sound in the **Windows Camera app**. Use Settings > Video quality > the largest option, and the same spot, light and distance as the persona videos.
8. **Add video...**: copies it into `data/personas/<ID>/talks/` as `talk1`, `talk2`, ...
   - **Record here (no sound)** records a talk directly, without sound. Good for tests only: the voice component needs sound.
   - **Live view** shows the tracking live and saves it. It is for a quick look only.
9. **Analyse**: tracks the talk and compares it with the person's normal. Saves the CSV files.
10. **Show events** (or double-click the talk): makes the events video and a picture per event (only when missing or older than
    the analysis), then opens a player: click or drag the timeline bar to jump, space to pause, A/D or arrows for 5 s,
    N/P for the next/previous event, Q to close.
11. **Check pose model** (once, for paper section 3.2): click the real shoulders and wrists on a few frames (`n` = not visible).
    The frames are shown like a mirror, as when recording: click **your own** left and right as you see them. The clicks are
    flipped back to match the video. Press `n` for a joint you cannot see (behind your back, out of the frame).
    Then it tracks the video once per model and compares every model (lite / full / heavy) with every `MIN_VISIBILITY`
    value: error, coverage, missed points and false points (joints marked `n` that the model placed anyway).
12. **Open results** opens the talk's results folder.

## Speed: all CPU cores

File-mode tracking (Analyse, Make persona, Tune, Check pose model) splits the video into parts and tracks them in
separate processes at the same time, then joins the parts in order. Everything after tracking (smoothing, speeds,
ARBEE features, windows, events) runs on the joined data as before.

- **CPU processes** (top right of the app, saved in `data/settings.yaml`): how many processes track at once,
  from 1 up to the number of CPU cores. The default is 2/3 of the cores (16 of 24 on the Core Ultra 9 275HX), the
  fastest setting measured: 173 frames/s against 153 with all 24 and 23 with one process.
- **Why parts and not frames**: MediaPipe follows the person from frame to frame, so each process needs its own
  continuous piece, and sending 2560x1440 frames (11 MB each) between processes would cost more than decoding them.
- **Warm-up**: each process starts 2 s (`WARMUP_S`) before its part and drops those frames, so the tracker has settled
  when its part starts. Without it, positions jumped by 50-100 px at every part boundary.
- **Measured on talk2** (4:50 min, 8,146 frames): Analyse 319 s -> 52 s; Check pose model (3 models x 4 visibility
  values) about 18 min -> 127 s. Compared with one process, the per-second features correlate 0.99-1.00 and 70 of 78
  events are identical; the others are borderline fast-hand moments moved by a second.
- **Not parallel**: live mode and recording (they run frame by frame as the camera delivers), and making the events
  video (one video file is written in order).
- **No GPU**: MediaPipe reaches the GPU only through Vulkan; WSL has no Vulkan driver for NVIDIA cards and MediaPipe on
  Windows runs on the CPU only. The RTX 5080 would need a different tracker (CUDA), which our paper did not choose.

## Folder layout

```
runs/                       the code (see "Scripts" below)
data/                       recordings, personas and results (videos and models are not in git)
  settings.yaml             persona list (ID, name, first name, created) and tuned limits
  checkpoints/              MediaPipe .task models (not in git, download them)
  personas/F01/
    normal.mp4              normal video
    scripted.mp4            scripted video
    timeline.csv            when each scripted step happened (written by the recorder)
    normal.csv              the person's normal values
    normal_windows.csv      the per-second values behind them
    talks/talk1.mp4 ...     the talks
  results/
    tuning.csv              last tuning result
    F01/scripted/           tracking of the scripted video (used by tuning)
    F01/talk1/              results of talk1 (files below)
    no_persona/<video>/     results of videos analysed without a persona
```

Videos (`.mp4`, `.mov`, `.mkv`, `.avi`) and `data/checkpoints/` are in `.gitignore`, so the recordings of people stay local. Images (`.jpg`, e.g. `events_sheet.jpg`, which shows the speaker's face) are ignored too. The CSVs, `settings.yaml` and `tuning.csv` are committed so the group can use the results. The CSVs are still movement data of a real person, so only commit people who agreed to it.

## What happens in an analysis

1. **Read the video** with PyAV, frame by frame, keeping each frame's timestamp from the file. Every component then uses the same recording timeline.
2. **Find the body** with MediaPipe Pose Landmarker (VIDEO mode, one person). It keeps the shoulders, elbows, wrists and hips. Hand Landmarker adds 21 points per hand.
3. **Drop unreliable points**: below `MIN_VISIBILITY` or outside the image they become blank, so "not tracked" never looks like "not moving".
4. **Normalise the wrists**: wrist minus the shoulder midpoint, divided by the median shoulder width. Distance to the camera then does not matter.
5. **Smooth** each wrist track over `SMOOTH_MS` (150 ms), restarting after every tracking gap.
6. **Speed and acceleration** from the change in position and velocity divided by the real time between frames.
7. **Lean**:
   - sideways: the angle of the line from the hip midpoint to the shoulder midpoint
   - forward/back: from MediaPipe's estimated depth (experimental)
8. **Windows**: averages per `WINDOW_MS` (1 s), half open `[start_ms, end_ms)`, with the fraction of tracked frames.
9. **Events**: each window is compared with the person's normal (from `normal.csv`, or the talk itself without a persona). The limits decide what counts:
   - `FAST`: hand acceleration at least this many times the normal. Set by hand to 3.0, not tuned: deliberate waving in the scripted video reached only about 1.9x normal, while real gestures in a talk briefly reach 2-5x. At 2.0, F01's talk2 had 14.5 fast-hand events per minute; at 3.0 it marks only the strongest bursts
   - `STILL` and `STILL_MS`: both hands below this fraction of normal speed, for at least this long
   - `LEAN_DEG`, `PITCH_DEG`: lean this far from the normal posture
   - "not tracked" is reported as its own event
   - events in the first and last `TRIM_S` (3 s) are skipped, because they show the speaker starting and stopping the recording
   - events of the same kind and side less than `MERGE_MS` (2 s) apart are joined into one
10. **ARBEE features** (extra columns, computed the way ARBEE did, see below).

## What ARBEE found, and what this component takes from it

From `papers/ARBEE_BodyLanguage_Research.pdf` (Luo et al.):

- **Only arousal (perceived energy) is linked to body movement.** Section 4.3.2: no movement feature reached
  R² 0.02 for valence, dominance or the 26 emotion categories. For arousal, the strongest were hand acceleration
  (R² 0.101 on its own), hand jerk, elbow acceleration, elbow jerk, hand velocity, shoulder acceleration and
  shoulder jerk, each correlating about 0.3 with arousal (Fig. 13).
- **Valence is hard from the body.** Their models did best on arousal, while people were best at valence
  (R² 0.48 vs -0.01 for arousal). The face alone did almost as well as the whole body (Table 5).
- So the events here talk about **energy (arousal)** only. Valence comes from the face and voice components,
  and the group's combined model brings the channels together.

The `arbee_` columns follow ARBEE's Table 2 and section 4.1.1:

| Column | ARBEE feature | How |
|---|---|---|
| `arbee_hands_speed`, `_accel`, `_jerk` | f13, f16, f40 | wrists |
| `arbee_elbows_speed`, `_accel`, `_jerk` | f32, f33, f34 | elbows |
| `arbee_shoulders_speed`, `_accel`, `_jerk` | f29, f30, f31 | shoulders |
| `arbee_hands_shoulder_dist` | f2 | wrist to its shoulder |
| `arbee_hands_dist` | f3 | between the wrists |
| `arbee_torso_height` | f8 (the "torso height" in our paper) | hip midpoint to shoulder midpoint |
| `arbee_upper_body_area` | f19-f23 (shape) | bounding box of shoulders, elbows and wrists |

- **Units**: positions are divided by the median shoulder width, like ARBEE's normalised pose. Speeds are in
  shoulder widths per second (and per second squared and cubed); the area is in shoulder widths squared.
- **Time step**: speed, acceleration and jerk use a step of `STEP_MS` (500 ms, ARBEE: 15 frames), centred on
  each frame so the values line up with the video. ARBEE found steps of 1-2 frames less effective.
- **Sides**: left and right are averaged, as in ARBEE. If one side is hidden, the other side is used.
- **Per window**: mean and maximum (ARBEE summarised features by mean, max, min and standard deviation over a
  clip; Fig. 13 shows mean and max).
- **Left out**: legs, feet, gait and hip movement (not visible behind a desk or lectern), head features (the face
  component's job) and limb angles (not among ARBEE's arousal features).
- **The original wrist speed and acceleration stay**: our paper specifies them from consecutive timestamps, and
  the events and tuned limits use them.

Check on F01's scripted video (5 Dec, normal talking = 1x):

| Feature | Fast hand | Still hands |
|---|---|---|
| wrist acceleration, frame to frame | 1.86x | 0.15x |
| arbee hands speed / accel / jerk | 1.44-1.52x | 0.08-0.09x |
| arbee elbows accel / jerk | 1.61-1.71x | 0.12-0.14x |
| arbee shoulders accel / jerk | 1.28-1.42x | 0.12-0.17x |

All movement features rise for fast gestures and drop for still hands. In this one recording the 0.5 s step was
not better than frame to frame.

## Output files (data/results/<ID>/<talk>/)

| File | Contents | Used by |
|---|---|---|
| `body_frames.csv` | per frame: timestamp, joint pixels, normalised wrists, speed, acceleration, both leans, `arbee_` features | gesture teammate |
| `body_windows.csv` | per window: `start_ms`, `end_ms`, `<feature>_mean`, `<feature>_valid`, and `_max` for the `arbee_` features | group emphasis model |
| `body_events.csv` | events with start, end, value, normal value and a readable message | review, presentation |
| `hands_frames.csv` | 21 points per hand per frame, raw pixels | finger work later |
| `<ID>_<talk>_events.mp4` | the talk with skeleton, event timeline and meanings | presentation |
| `events_sheet.jpg` | one picture per event | slides |
| `marks.csv`, `pose_check.csv` | hand-marked joints and the model comparison | paper section 3.2 |

- **`recording_id`**: the first column of every CSV, `<ID>_<talk>` (e.g. `F01_talk1`). The group joins on it plus `start_ms` / `end_ms`.
- **Signs**:
  - left and right are the person's own sides
  - `torso_lean_deg` positive = shoulders toward the right of the image (the person's left)
  - `torso_pitch_deg` positive = toward the camera
- **Blank fields**: blank = not tracked, 0 = tracked and not moving.

## Scripts (runs/)

Each script has its settings at the top and can also run on its own (`python runs/<name>.py`, see `workflow.md`).

| File | Purpose |
|---|---|
| `app.py` | the window with the buttons |
| `steps.py` | one function per button; the app runs it in a separate process |
| `project.py` | folder layout, persona registry (`data/settings.yaml`), IDs, tuned limits |
| `arbee_body.py` | the analysis (all stages above), also live mode |
| `record_persona.py` | full screen guided recording: normal, scripted, talk |
| `make_persona.py` | normal values from the normal video |
| `tune.py` | tunes the event limits on the scripted timelines, writes `tuning.csv` |
| `show_events.py` | events video, playback window and event pictures |
| `pose_check.py` | coverage, error against hand-marked frames, speed, `MIN_VISIBILITY` test |

The main settings at the top of `runs/arbee_body.py`:

| Setting | Meaning |
|---|---|
| `MODEL` | `lite`, `full` or `heavy` (pose check: lite about as accurate as full and faster) |
| `HANDS` | also track fingers |
| `WINDOW_MS` | window length, to agree with the group |
| `MIN_VISIBILITY`, `SMOOTH_MS` | filtering and smoothing |
| `STEP_MS` | time step of the ARBEE speed, acceleration and jerk (500 ms) |
| `WORKERS`, `PART_S`, `WARMUP_S` | parallel tracking: processes (0 = automatic, the app's field wins), minimum part length, warm-up |
| `TRIM_S`, `MERGE_MS` | events: skip the first and last seconds, join events of the same kind closer than this |
| `FAST` | fast-hand limit, set by hand (3.0) and not tuned |
| `STILL`, `STILL_MS`, `LEAN_DEG`, `PITCH_DEG` | default event limits (tuned values in `data/settings.yaml` take priority) |

## Good recordings

- **Fixed camera, good light.** In dim light the camera drops to about 19 fps and blurs fast hands.
- **Hips in view the whole time, including while leaning.** Without hips there is no lean value at all. The get-in-position screen shows it.
- **One camera setup per person.** The normal video, scripted video and talks need the same camera, size, frame rate and distance. Acceleration depends on frame rate, and the analysis warns when they differ.
- **Live tracking is slow on this laptop** (14-23 fps). Record first, then analyse. Recording alone keeps 2560x1440 at 30 fps.

## Checks

- **Synthetic tracks**: a still wrist, constant speed, constant acceleration, uneven frame times, tracking gaps, leans, windows, events, persona normals, smoothing at 30 and 19 fps, the tuner moving limits when real events are missed, and the ARBEE features (exact speed, acceleration and jerk on constant-speed, constant-acceleration and cubic motion, sides averaged, gaps, distances, area).
- **Full runs**: on generated videos and on the 3 Dec demo.
- **Real camera**: the recorder at 2560x1440, 29-30 fps, with the timeline matching the video's timestamps.
- **Pose check on the demo**: lite / full / heavy median error 9.6 / 9.5 / 8.4 px, all joints tracked.

Details and open items are in `steps.txt`.

## Known limitations

- **Depth is guessed**: forward/back lean comes from one camera's estimated depth. In F01's 5 Dec scripted video, leaning forward showed clearly (38.5 deg vs 6.8 normally), leaning back barely (9.3 deg), and the value also rose during sideways leans. Treat it as experimental.
- **Sideways lean works when the hips are in view**: F01's 5 Dec scripted video gave +10.5 deg leaning left and -16.8 deg leaning right. In the first scripted video (4 Dec) the hips were not tracked during any lean step, so there was no value.
- **Only arousal**: following ARBEE, the body component says nothing about valence, dominance or emotion categories.
- **The ARBEE notes** in the events describe what viewers perceived in ARBEE's movie data (about 10% of arousal), not what this speaker felt.
- **Finger micro-movements** need the hands bigger in the image (closer, 1080p or more) and 30-60 fps.
