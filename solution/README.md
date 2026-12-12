# Body Language Analyser: combined solution

The four components of our paper in one app, on one recording timeline:

| Channel | Paper | Comes from | What it measures |
|---|---|---|---|
| Body | ARBEE (Luo et al.) | `Felix/` | wrist speed and acceleration, sideways lean, ARBEE's upper-body features |
| Gestures | Mix-StAGE (Ahuja et al.) | `Claudio/` | gestures found with wrist-motion rules, gesture rate, arm use, repeated and beat-like gestures |
| Face | OpenFace 2.0 (Baltrusaitis et al.) | `Darius/` | head pose, gaze, Action Units, head turns and tilts, eyebrow raises, blink rate |
| Voice | openSMILE + eGeMAPS (Eyben et al.) | `Adrian/` | pitch, loudness, pauses, the 88 eGeMAPS features |

The four original folders are unchanged. This folder holds copies of their code with the fixes listed under
"What changed", plus the glue that runs them together. It reports observable changes, not what a person feels.

## Quick start

```powershell
cd D:\Programming\Projects\BodyLanguaeAnalyser\BodyLanguageAnalyser
venv\Scripts\activate
pip install -r solution\requirements.txt
python solution\runs\app.py
```

- On the project PC everything is installed, OpenFace included (chosen with **Choose...** in the app). On another
  computer follow "Install on another machine" below; until OpenFace is set up there, the app shows "not set, the
  face channel is skipped" and everything else works.
- **Talks need sound** for the voice channel: record them in the app (**Record here** records the camera and the
  microphone) or with the Windows Camera app (Settings > Video quality > the largest option) and **Add video...**.

Every step can also run without the window: `python solution\runs\steps.py <step> <persona> [talk]`, for example
`python solution\runs\steps.py all F01 talk1.mp4`. The full order, with the button and the command for each step, is
in "Full analysis, start to finish" below.

## Install on another machine

Everything is free. Tested on Windows 11 with Python 3.11.9 (64-bit); other Python versions were not tested.

| Download | From | Size | Needed for |
|---|---|---|---|
| Python 3.11.9, 64-bit | [python-3.11.9-amd64.exe](https://www.python.org/ftp/python/3.11.9/python-3.11.9-amd64.exe) | 25 MB | everything |
| The project | `git clone https://github.com/felixcrisan420/BodyLanguageAnalyser.git` (or copy the folder) | | everything |
| Python packages | `pip install -r solution\requirements.txt` | about 620 MB installed | everything |
| MediaPipe models, 4 files | Google's links in step 4 (only if `solution\data\checkpoints\` is empty) | 54 MB | body, gestures |
| OpenFace 2.2.0 | [OpenFace_2.2.0_win_x64.zip](https://github.com/TadasBaltrusaitis/OpenFace/releases/download/OpenFace_2.2.0/OpenFace_2.2.0_win_x64.zip) | 124 MB | face |
| OpenFace landmark models, 4 files | `download_models.ps1` in the OpenFace folder (step 5) | about 410 MB | face |
| Visual C++ runtime, x64 (only if missing) | [vc_redist.x64.exe](https://aka.ms/vs/17/release/vc_redist.x64.exe) | 25 MB | OpenFace |
| The recordings | copied by hand from the old machine (step 6) | 0.8 GB for F01 | existing personas only |

Nothing else is needed: the Python packages bring their own FFmpeg (PyAV), openSMILE (`opensmile`) and Praat
(`praat-parselmouth`), and the Windows Camera app is part of Windows. Everything runs on the CPU; no graphics card is
used.

**1. Python.** Run the installer and tick **Add python.exe to PATH**.

**2. The project.** Clone it (or copy the whole folder), then open PowerShell in it.

**3. The environment and the packages:**

```powershell
py -3.11 -m venv venv
venv\Scripts\activate
pip install -r solution\requirements.txt
```

If PowerShell says running scripts is disabled, run `Set-ExecutionPolicy -Scope CurrentUser RemoteSigned` once.

**4. The MediaPipe models.** `solution\data\checkpoints\` needs `pose_landmarker_lite.task`,
`pose_landmarker_full.task`, `pose_landmarker_heavy.task` and `hand_landmarker.task`. If they are missing (they are
not in git unless someone committed them), download them (the same files as on the project PC):

```powershell
$models = "https://storage.googleapis.com/mediapipe-models"
$folder = "solution\data\checkpoints"
New-Item -ItemType Directory -Force $folder | Out-Null
Invoke-WebRequest "$models/pose_landmarker/pose_landmarker_lite/float16/latest/pose_landmarker_lite.task" -OutFile "$folder\pose_landmarker_lite.task"
Invoke-WebRequest "$models/pose_landmarker/pose_landmarker_full/float16/latest/pose_landmarker_full.task" -OutFile "$folder\pose_landmarker_full.task"
Invoke-WebRequest "$models/pose_landmarker/pose_landmarker_heavy/float16/latest/pose_landmarker_heavy.task" -OutFile "$folder\pose_landmarker_heavy.task"
Invoke-WebRequest "$models/hand_landmarker/hand_landmarker/float16/latest/hand_landmarker.task" -OutFile "$folder\hand_landmarker.task"
```

The model pages: [Pose Landmarker](https://ai.google.dev/edge/mediapipe/solutions/vision/pose_landmarker#models),
[Hand Landmarker](https://ai.google.dev/edge/mediapipe/solutions/vision/hand_landmarker#models).

**5. OpenFace (the face channel).** OpenFace is a separate Windows program, not a Python package.
1. Download `OpenFace_2.2.0_win_x64.zip` (link in the table). If its Properties show an **Unblock** box, tick it before
   unzipping, so Windows lets the program run. Unzip it to a simple folder, for example `D:\Tools\OpenFace`.
2. Download the landmark models. They are not in the zip (too large for GitHub). Open PowerShell **in the folder that
   contains `FeatureExtraction.exe`** (the script saves relative to the current folder) and run:
   ```powershell
   powershell -ExecutionPolicy Bypass -File .\download_models.ps1
   ```
   Afterwards `model\patch_experts\` holds `cen_patches_0.25_of.dat` (58 MB), `cen_patches_0.35_of.dat` (58 MB),
   `cen_patches_0.50_of.dat` (147 MB) and `cen_patches_1.00_of.dat` (147 MB). If the script fails, the same files
   have manual Dropbox, OneDrive and Google Drive links on OpenFace's
   [Model download](https://github.com/TadasBaltrusaitis/OpenFace/wiki/Model-download) page.
3. OpenFace needs the 64-bit Visual C++ runtime. If Settings > Apps has neither "Microsoft Visual C++ v14
   Redistributable (x64)" nor "Microsoft Visual C++ 2015-2022 Redistributable (x64)" (older name), install it (link
   in the table).
4. In the app press **Choose...** next to OpenFace and pick `FeatureExtraction.exe` (the label turns green). For the
   commands you can instead set `$env:OPENFACE_BIN = "D:\Tools\OpenFace\FeatureExtraction.exe"`. The app looks in
   this order: the chosen file, `OPENFACE_BIN`, `D:\Work\Development\Tools\OpenFace\2.2.0\` (Darius's PC), the PATH.
5. Under **3 Normal values** press **Face**, then **Analyse: Face** on a talk. OpenFace is slow on 2560x1440 videos.
   Check the face events against the video in **Show events**.

**6. The recordings.** Videos (`.mp4`) and pictures (`.jpg`) are kept out of git because they show real people. To use
existing personas on the new machine, copy `solution\data\personas\<ID>\` (the normal and scripted videos and
`talks\`) from the old machine, with the people's agreement. The CSVs and `solution\data\settings.yaml` travel with
git once they are committed.

**7. Camera and microphone.** The app's recorder uses camera 0 and the Windows default microphone (`CAMERA` and
`MICROPHONE` at the top of `runs/record_persona.py`; `python -m sounddevice` lists the microphones and their
numbers). Windows must let desktop apps use both: Settings > Privacy & security > Camera, and > Microphone. If the
microphone is blocked there, the recording is silent and the check screen after recording says so.

**8. Check the installation:**

```powershell
python -m unittest discover -s solution\runs -p "test_*.py"
python solution\runs\app.py
```

The tests should end with `OK`. In the app, pick a talk with sound and press **Analyse: All**: the summary at the end
of the output names every channel that ran and any that were skipped, and why.

Settings that belong to one machine are stored in `solution\data\settings.yaml`: the OpenFace path (choose it again on
each machine) and the CPU processes (limited to the cores the machine has).

## The app

One window, one button per step. Each button runs its step in the background, its output appears at the bottom, and
**Stop** ends it (including the tracking processes and OpenFace).

| Part | What it does |
|---|---|
| Top bar | **Pose model** (lite / full / heavy), **CPU processes** for tracking, **OpenFace** location, **Full screen (F11)** (Esc leaves it) |
| **Personas** | everyone recorded; **+ New** gives the next ID (`F01`, `G01`, ...); `3/3` = setup done |
| **Persona setup** | 1 normal video, 2 scripted video (**Record** in the app with the camera and microphone, or **Import...** a Camera app video), 3 normal values per channel; **Check videos again** looks at both videos once more (see below) |
| **Body event limits** | tunes the body event limits on the scripted timelines (your ARBEE tuner) |
| **Emphasis test** | the paper's hypothesis test, once label sheets exist |
| **Talks** | every talk and the persona's scripted video, with a mark per channel: ✓ done, - not yet, "no sound" |
| **Output** | the messages of the running step |

Marks: ✓ done, ○ to do, ! out of date (the normal video is newer than the values), – not possible (no OpenFace, no sound).

## Full analysis, start to finish

This is everything the project can run, in order: from an empty setup to the emphasis test of our paper. Every step
has a button in the app and the same step as a command. Run the commands from the project folder with the venv
active. `G01` stands for the persona's ID. Talk steps take the talk's file name (`talk1.mp4`), or `scripted.mp4`
for the persona's scripted video.

### 0. Once: set up and check the installation

```powershell
cd D:\Programming\Projects\BodyLanguaeAnalyser\BodyLanguageAnalyser
venv\Scripts\activate
pip install -r solution\requirements.txt
python -m unittest discover -s solution\runs -p "test_*.py"
python solution\runs\app.py
```

1. The unit tests (7) check the gesture and face code: they should end with `OK`.
2. Pose models: in `solution/data/checkpoints/` (see "Install on another machine", step 4).
3. OpenFace: **Choose...** next to OpenFace and pick `FeatureExtraction.exe`. For the commands you can instead set
   `$env:OPENFACE_BIN = "C:\path\to\FeatureExtraction.exe"`. Without OpenFace the face channel is skipped.
4. Top bar: **Pose model** (F01's normal values were made with `full`; use one model for everything) and
   **CPU processes** (the default, 2/3 of the cores, was the fastest).

### 1. Each person, once

Record both videos in the app. The recorder records the camera and the microphone, so the normal video also gives
the normal voice, and the scripted video gets its `timeline.csv` (needed for tuning and checking). A Windows Camera
app video can be imported instead, but an imported scripted video has no timeline.

The scripted video shows one instruction at a time: 10 s to get ready (the next step in large text), then about 5 s
to do it. Each step is something one channel should find, so **Check script** can test every channel:

| Channel | Steps (in this order) | Should be found as |
|---|---|---|
| Body | wave one hand fast; keep both hands still; lean left, right, towards and away from the camera; fast gestures with both hands; hide the right hand behind your back | fast hand, still hands, the four leans, hand not tracked |
| Gestures | the two fast-hand steps | gestures |
| Face | turn your head to your left, to your right; look down; tilt your head to one shoulder; raise your eyebrows a few times; cover your face with both hands | head turn, head pitch (or gaze), head tilt, eyebrow raises, face not tracked |
| Voice | talk with a higher voice, with a lower voice, louder, quietly (not whispering); stop talking | higher pitch, lower pitch, louder, quieter, a pause |

The "talk normally" steps (at the start, between the body steps and at the end) count events as false alarms.
The steps are `STEPS` at the top of
`runs/record_persona.py`, and the event each step should produce is in `runs/script_check.py`.

| Step | In the app | Command | Makes (in `data/personas/G01/`) |
|---|---|---|---|
| New persona | **+ New**, type the first name | `python -c "import sys; sys.path.insert(0, r'solution\runs'); import project; print(project.new_persona('George'))"` (prints the ID) | the folder and the ID in `data/settings.yaml` |
| Normal video | **1 Normal video > Record** (90 s of talking, with sound, Q stops) | `python solution\runs\steps.py normal G01` | `normal.mp4` |
| (or a Camera app video) | **1 Normal video > Import...** (.mp4) | `python solution\runs\steps.py import G01 normal C:\path\normal.mp4` | `normal.mp4` |
| Scripted video | **2 Scripted video > Record** (follow the screen, about 6.5 min, Q stops) | `python solution\runs\steps.py scripted G01` | `scripted.mp4`, `timeline.csv` |
| Normal values, all channels | **3 Normal values > Make all** | `python solution\runs\steps.py normal_all G01` | `normal.csv`, `gesture_normal.json`, `face_normal.json`, `voice_normal.json` |
| (one channel) | **Body**, **Gestures**, **Face** or **Voice** | `python solution\runs\steps.py normal_body G01` (`normal_gestures`, `normal_face`, `normal_voice`) | one of the files above |
| Analyse the scripted video | **Analyse: All** on the `scripted` row | `python solution\runs\steps.py all G01 scripted.mp4` | `data/results/G01/scripted/` |
| Check every channel against the script | **Check script** | `python solution\runs\steps.py script G01` | `data/results/G01/scripted/script_check.csv` |
| Check the videos again (after copying a video or `timeline.csv` in by hand) | **Check videos again** (top right of Persona setup) | `python solution\runs\steps.py check_videos G01` | the videos' details and warnings in `data/settings.yaml`, shown in the app |

- Gestures need Body first (they use its wrist tracks); Face needs OpenFace; Voice needs the normal video with sound.
- Make the normal values again when the normal video or the pose model changes (the app shows `!`).
- The command `import` replaces an existing video without asking (the app asks first).

### 2. Body event limits, after 2 or more personas

| Step | In the app | Command | Makes |
|---|---|---|---|
| Tune the limits on every recorded scripted video | **Tune on all personas** | `python solution\runs\steps.py tune` | `data/results/tuning.csv` |
| Use the tuned limits | **Apply tuned** (**Defaults** goes back) | (only in the app, or copy the printed values to the top of `arbee_body.py`) | the limits in `data/settings.yaml` |

Tuning uses only the body steps of the scripted videos. Tune on the group's scripted videos, never on the speakers
held out for the emphasis test. Then analyse the talks
(again), so their body events use the tuned limits.

### 3. Each talk

Record the talk in the app (**Record here**: camera and microphone, Q stops and saves) or with the Windows Camera app
(Settings > Video quality > the largest option) and add it. Use the same spot and light as the persona videos.

| Step | In the app | Command | Makes (in `data/results/G01/talk1/`) |
|---|---|---|---|
| Record the talk in the app | **Record here** | `python solution\runs\steps.py talk G01` | `data/personas/G01/talks/talk1.mp4` (the next free number) |
| (or add a Camera app video) | **Add video...** | `python solution\runs\steps.py add G01 C:\path\talk.mp4` | the same |
| Analyse every channel | **Analyse: All** | `python solution\runs\steps.py all G01 talk1.mp4` | everything below, and a summary of what ran |
| (one channel) | **Body**, **Gestures**, **Face**, **Voice**, **Combine** | `python solution\runs\steps.py body G01 talk1.mp4` (`gestures`, `face`, `voice`, `combine`) | `body_*.csv`, `gesture/`, `face/`, `voice/`, `combined_windows.csv`, `all_events.csv` |
| Review the talk | **Show events** (or double-click the talk) | `python solution\runs\steps.py show G01 talk1.mp4` | `G01_talk1_events.mp4`, `events_sheet.jpg`, then the player opens |
| Gesture picture | **Gesture timeline** | (made by the gesture step) | `gesture/gestures_timeline.png` |

- **All** runs Body, Gestures, Face, Voice, Combine in this order (gestures need the body's wrist tracks). A channel
  that cannot run (no OpenFace, no sound) is skipped and named in the summary.
- **Show events** first brings the combined files up to date and makes the events video only when the events changed.
  The video and the player are described in "The events video and player" below (I shows what the papers found,
  F or the **Full screen** button makes the player full screen).
- **Live view** (`steps.py live G01`) is for a quick look only: it tracks live and saves the video without sound.

### 4. Checks from the paper (section 3.2)

| Check | In the app | Command | Result |
|---|---|---|---|
| Pose model: coverage, error against clicked joints, speed of lite / full / heavy | **Check pose model** (click the real shoulders and wrists, `n` = not visible) | `python solution\runs\steps.py check G01 talk1.mp4` | `pose_check.csv`, `marks.csv` |
| Gestures against hand-marked gestures | **Check gestures...** (choose your marks CSV) | `python solution\runs\steps.py check_gestures G01 talk1.mp4 C:\path\gesture_marks.csv` | precision, recall, F1 and arm agreement in the output |
| Pitch: openSMILE against Praat | **Check pitch** | `python solution\runs\steps.py pitch G01 talk1.mp4` | `voice/voice_pitch_check.csv`, near-octave disagreements in the output |
| Every channel against the script | **Check script** (after **All** on the `scripted` row) | `python solution\runs\steps.py script G01` | per scripted step and channel: found, missed or not analysed; false alarms while talking normally; `script_check.csv` |

- The gesture marks CSV has one row per gesture you see: `start_ms,end_ms,arm` (`left`, `right` or `both`, the
  person's own side), with the times shown in the BLA player.
- Face: compare the head-turn and tilt events with the video in the player (and `face/openface.avi`).
- The pose check is needed once per camera setup; the clicks are kept in `marks.csv`.

### 5. Emphasis test (the research question)

| Step | In the app | Command | Makes |
|---|---|---|---|
| One label sheet per rater and talk | **Label sheet...** (type the rater's name) | `python solution\runs\steps.py labels G01 talk1.mp4 Ana` | `data/results/G01/talk1/labels_Ana.csv` |
| Fill it in | each rater alone, watching the talk with sound | open the CSV (Excel works, also saved with `;`), write 1 in `emphasis` for every second perceived as emphasis | |
| Run the test | **Run emphasis test** | `python solution\runs\steps.py emphasis` | agreement, macro-F1 per channel, the combined model, the interval, `data/results/emphasis.csv` |

It needs 2 or more raters per talk and talks of 3 or more speakers. Analyse the labelled talks with **All** first:
a channel that was not analysed counts as average values for that talk.

### 6. What to look at

- `all_events.csv` and the events video: what changed when, per channel.
- `combined_windows.csv`: every channel's features per second (the input of the emphasis test).
- Each channel's own files (see "Output files"), `gesture/gestures_timeline.png` and `face/openface.avi`.

### The whole run as commands

```powershell
cd D:\Programming\Projects\BodyLanguaeAnalyser\BodyLanguageAnalyser
venv\Scripts\activate
$env:OPENFACE_BIN = "C:\path\to\FeatureExtraction.exe"
python -m unittest discover -s solution\runs -p "test_*.py"

# each person (George gets G01 if no other G persona exists)
python -c "import sys; sys.path.insert(0, r'solution\runs'); import project; print(project.new_persona('George'))"
python solution\runs\steps.py normal G01      # or: import G01 normal C:\path\george_normal.mp4
python solution\runs\steps.py scripted G01
python solution\runs\steps.py normal_all G01
python solution\runs\steps.py all G01 scripted.mp4
python solution\runs\steps.py show G01 scripted.mp4
python solution\runs\steps.py script G01

# after 2 or more personas (then press Apply tuned in the app)
python solution\runs\steps.py tune

# each talk
python solution\runs\steps.py talk G01        # or: add G01 C:\path\george_talk.mp4
python solution\runs\steps.py all G01 talk1.mp4
python solution\runs\steps.py show G01 talk1.mp4
python solution\runs\steps.py pitch G01 talk1.mp4
python solution\runs\steps.py check G01 talk1.mp4
python solution\runs\steps.py labels G01 talk1.mp4 Ana
python solution\runs\steps.py labels G01 talk1.mp4 Ben

# when the label sheets of 3 or more speakers are filled in
python solution\runs\steps.py emphasis
```

`normal`, `scripted`, `talk`, `show` and `check` open windows and wait for you (record, watch, click). Times measured on this laptop
(16 processes, full model): **All** on a 1 min talk without face 24 s, body tracking of a 5 min talk 56 s, the events
video of a 1 min talk 32 s. OpenFace was not measured here (its paper reports 30-40 frames/s at 640x480 on a
desktop CPU; these videos are 2560x1440).

## Every script on its own

`steps.py` runs these for the app. Each one can also run by itself (from the project folder):

| Script | Command | What it does |
|---|---|---|
| `app.py` | `python solution\runs\app.py` | the window |
| `steps.py` | `python solution\runs\steps.py <step> [persona] [talk] [...]` | one step, as in the tables above |
| `arbee_body.py`, `make_persona.py`, `record_persona.py`, `tune.py`, `show_events.py`, `pose_check.py` | set `VIDEO`, `PERSONA`, ... at the top, then `python solution\runs\<name>.py` | the body component (Felix) |
| `gesture_style.py` | `--frames <body_frames.csv> --output <folder> --recording-id G01_talk1` | gestures, windows, style |
| `plot_gestures.py` | `--results <gesture folder> --frames <body_frames.csv>` | the gesture timeline picture |
| `review_gestures.py` | `baseline <gesture_style.csv> <normal.json>` or `events <gesture_style.csv> <normal.json> <review.csv>` | normal style, style changes |
| `check_gestures.py` | `<gesture_events.csv> <marks.csv>` | precision, recall, F1 |
| `gesture_tracking.py` | `--video <mp4> --recording-id G01_talk1 --output <folder>` | tracks the video itself (the app uses the body tracking instead) |
| `face_tracking.py` | `--video <mp4> --output <new folder> --recording-id G01_talk1 --openface <FeatureExtraction.exe> --tracked-video`, or `--csv <openface.csv> --reference-video <mp4>` for an OpenFace CSV made elsewhere | OpenFace and the face tables (the output folder must not exist yet) |
| `review_face.py` | `baseline <face_windows.csv> <normal.json> --frames <face_frames.csv>` or `events <face_windows.csv> <normal.json> <events.csv> --frames <face_frames.csv>` | normal face values, face events (does not overwrite files) |
| `voice.py` | `--video <mp4> --recording-id G01_talk1 --output <folder> --baseline <normal.mp4>` (`--pause-dbfs`, `--min-pause-ms`) | the voice tables |
| `pitch_check.py` | `--video <mp4> --output <csv>` | openSMILE against Praat |
| `join_windows.py` | `--body <body_windows.csv> --gesture <...> --face <...> --voice <...> --output <csv>` | joins the windows |
| `emphasis.py` | set `VALIDATION`, `TEST`, ... at the top, then `python solution\runs\emphasis.py` | the emphasis test |
| tests | `python -m unittest discover -s solution\runs -p "test_*.py"` | the gesture and face tests |

`combine.py`, `review_voice.py` and `script_check.py` have no command of their own: use `steps.py combine`,
`steps.py voice` and `steps.py script`.

## The events video and player

**Show events** makes `<recording>_events.mp4` once (again only when the events change) and opens it in a player.

- **Left: the video**, made smaller, with what each channel measured drawn on it in that channel's colour:
  - body (orange): the eight tracked joints and the skeleton, rings on the wrists for hand events, the torso line for leans;
  - fingers (light green): the 21 points of each hand as thin lines, with a dot on each fingertip;
  - gestures (green): during a gesture, the wrist's path of the last 0.6 s and the word "gesture";
  - face (blue): OpenFace's jaw, brows, nose, eyes and lips as thin lines, and an arrow for the gaze direction; the
    brows get thicker during an eyebrow raise, the eyes during a blink;
  - top left: wrist speed and lean, head yaw, pitch and roll, voice pitch and loudness at this moment.
- **Right: all events**, with the number per channel, following the video (current events highlighted, past ones
  grey). The **mouse wheel** over the list scrolls through all events (with a scrollbar); **clicking an event** jumps
  to it, and after any jump the list follows the video again. Below the list **the voice**: pitch (the line, in Hz) and loudness (the filled area) of the last 6 s, with the
  baseline pitch dashed.
- **Bottom: the timeline**, one bar per channel. In the gesture bar every single gesture is in the lower half (light
  green = left arm, dark green = right arm, blue-green = both) and the 30 s style changes in the upper half. Under the
  bars: every current event with its description and, in grey, what the papers found about that kind of change.
  When more happen at once than fit, "Happening now: 1-3 of 7" and a scrollbar show it: the **mouse wheel** over
  them scrolls. The keys are in their own strip at the very bottom, so nothing overlaps.
- **Sound**: the talk's own sound plays with the video, through the default speakers. Picture and sound follow one
  clock: the sound moves with every jump (bars, list, N/P, A/D) and stops when paused, and when the computer is
  slower, frames are skipped instead of the sound drifting. **M** or the **Sound on** button (next to Full screen)
  mutes it. Talks without sound show "No sound". The events video file has the sound too, for any other player.
- **Colours**: body orange, gestures green, face blue, voice magenta. Shades of the same colour mark different kinds
  (for example light blue = eyebrow raise), grey = not tracked.
- **Keys and mouse**: click or drag the bars, or click an event in the list, to jump; M mutes; the mouse wheel scrolls the
  list and the current events; N/P next or previous event (single gestures and eyebrow raises are skipped,
  there are many); A/D 5 s; space pause; **I** shows what the papers' tests found; **F** or the **Full screen**
  button (top right of the video) switches full screen, Esc leaves it; Q closes. In full screen and in a resized
  window the picture keeps its shape (black bars fill the rest), and clicks on the bars still jump to the right time.
- `events_sheet.jpg`: one picture per event, without the single gestures and eyebrow raises.

### What the papers found (I in the player, and the grey notes under the events)

| Channel | Paper and data | What their tests found |
|---|---|---|
| Body | ARBEE (Luo et al.), movie clips rated by viewers | mean hand acceleration alone explained 10% of perceived arousal (R² 0.101); hand speed, shoulder and elbow acceleration and hand jerk also went with arousal; no body feature, posture included, predicted valence, dominance or the 26 emotion categories (R² < 0.02); recognised best: affection, happiness, pleasure, excitement, sadness, anger, pain |
| Gestures | Mix-StAGE (Ahuja et al.), talk show hosts and lecturers | viewers can see four style attributes: gesture frequency, primary arm, body orientation, sitting or standing; gestures can be beats (they mark the rhythm), iconic, metaphoric or emblematic (McNeill); generated gestures reached PCK 0.40 and mode F1 0.33 |
| Face | OpenFace 2.0 (Baltrusaitis et al.), and ARBEE | errors: head pose 2.6° (BU), gaze 9.1° (MPIIGaze), Action Unit intensity correlation 0.59 (DISFA); in ARBEE the face alone predicted perceived emotion almost as well as the whole body (mAP 16.2% vs 17.0%), and the best raters judged valence best (R² 0.48; arousal -0.01) |
| Voice | GeMAPS (Eyben et al.), six emotional speech databases | pitch (F0) and loudness are the most consistent cues to vocal arousal; spectral shape and speaking rate are cues to valence; eGeMAPS reached 79.7% on binary arousal and 66.4% on binary valence (chance 50%) |

These are results on the papers' own data: what viewers perceived there, not what this speaker feels. The note shown
for each kind of event is in `NOTES` at the top of `runs/show_events.py` (body events carry ARBEE's note in their
message).

## What happens in an analysis, step by step

**Shared timeline.** PyAV reads each video frame's own timestamp from the file, and the audio samples' timestamps,
so every channel uses the same recording clock, start offsets included. Everything is summarised in the same
1 second windows `[start_ms, end_ms)` on multiples of 1000 ms, and every file starts with `recording_id`
(`<persona>_<talk>`, e.g. `F01_talk1`). A blank field means "not measured", 0 means "measured and nothing there".
The window length is one setting, `WINDOW_MS` in `runs/project.py`, used by all four channels.

**Body (ARBEE, `arbee_body.py`).**
1. MediaPipe Pose Landmarker (VIDEO mode, one person) finds the shoulders, elbows, wrists and hips in every frame.
   The video is split into parts that are tracked in parallel.
2. Points with low visibility or outside the image become blank, so lost tracking never looks like a still hand.
3. Each wrist is taken relative to the middle of the shoulders and divided by the median shoulder width, so the
   distance to the camera does not matter. Units are shoulder widths (sw).
4. Each wrist track is smoothed over 150 ms; smoothing restarts after every gap.
5. Speed = change in position / time between frames (sw/s). Acceleration = change in velocity / time between the
   middles of the two frame gaps (sw/s²).
6. Sideways lean = angle between vertical and the line from the hip middle to the shoulder middle, in the image.
   Positive = shoulders towards the right of the image (the person's left). Needs the hips in view.
7. ARBEE's features over a 0.5 s step (about ARBEE's 15 frames): speed, acceleration and jerk of hands, elbows and
   shoulders (ARBEE f13, f16, f40, f32-f34, f29-f31), hands-shoulder distance (f2), hands distance (f3),
   torso height (f24) and upper-body area (f19-f23).
8. Events compare each window with the person's normal values: fast hand, still hands, lean, hand not tracked.
   Following ARBEE, only hand movement says something about perceived energy (arousal), nothing about valence.

**Gestures (Mix-StAGE ideas, `gesture_style.py`).** Uses the body step's wrist tracks, so the video is tracked once.
A gesture starts when a wrist goes above 1 sw/s and ends after 250 ms below 0.5 sw/s; it has to last 300 ms and move
0.25 sw. Overlapping left and right gestures are "both". Short small gestures are "beat-like" (a candidate for
rhythmic beats). Gestures with a similar path get the same pattern ID (recurring gestures, like Mix-StAGE's gesture
modes). Every 30 s the style is summarised (gestures per minute, arm shares, dominant arm, size, repeated and
beat-like shares) and compared with the normal style. Mix-StAGE itself generates gestures, so it is not run.

**Face (OpenFace 2.0, `face_tracking.py`, `review_face.py`).** OpenFace tracks 68 face landmarks and estimates head
pose, gaze and Action Units (17 intensities, 18 presences) per frame. Frames below 0.8 tracking confidence stay blank. Each OpenFace row is
matched to the video's own frame timestamp. Events: head turn (yaw 20°), head pitch (15°), head tilt (roll 15°) and
gaze (0.25 rad) away from normal for at least 2 s, low face tracking, every eyebrow raise (AU01 or AU02 present for
at least 0.3 s), and 30 s segments with 1.5x more or fewer blinks (AU45) than normal.

**Voice (openSMILE eGeMAPS, `voice.py`, `review_voice.py`).** The audio is decoded to 16 kHz mono on the recording's
sample clock. openSMILE gives 25 descriptors every 10 ms (pitch, loudness, jitter, shimmer, formants, ...) and the 88
eGeMAPS features per window. Pitch is blank when unvoiced. Pauses are sustained audio quieter than -45 dBFS for
200 ms. Pitch and loudness are compared with the normal video (or, without a normal video with sound, with the talk's
own usual values). Events: pitch 3 semitones higher or lower, voice 1.5x louder or quieter (both for at least 2 s),
pauses of 2 s or more, missing audio.

**Combine (`combine.py`).** Joins the four windows files on `recording_id, start_ms, end_ms` into
`combined_windows.csv` (the body windows are the timeline; missing channels stay out) and puts all events on one
timeline in `all_events.csv`.

## Output files

`data/results/<persona>/<talk>/` (e.g. `data/results/F01/talk1/`):

| File | Contents |
|---|---|
| `body_frames.csv` | per frame: timestamp, joint pixels, normalised wrists, wrist speed and acceleration, leans, `arbee_` features |
| `body_windows.csv` | per window: `<feature>_mean`, `<feature>_valid` (share of frames with a value), `_max` for `arbee_` features |
| `body_events.csv`, `hands_frames.csv` | body events; 21 raw points per hand per frame |
| `gesture/gesture_events.csv` | one row per gesture: time, arm, duration, size, height, speed, beat-like, pattern |
| `gesture/gesture_windows.csv`, `gesture_style.csv`, `gesture_review.csv` | per window; per 30 s style; style changes compared with normal |
| `gesture/gestures_timeline.png`, `summary.json` | wrist speed and gesture bars; settings and counts |
| `face/face_frames.csv`, `face_windows.csv`, `face_events.csv` | per frame pose, gaze and AUs; per window mean / max / valid; events |
| `face/openface.csv`, `face_frames.jsonl`, `openface.avi`, `summary.json` | OpenFace's own output, landmarks, tracking overlay |
| `voice/voice_frames.csv`, `voice_windows.csv`, `voice_pauses.csv`, `voice_events.csv` | 10 ms descriptors; per window coverage, pauses, pitch, loudness, 88 eGeMAPS features; pauses; events |
| `voice/voice_summary.json`, `voice_pitch_check.csv` | settings and normal values; the Praat comparison |
| `combined_windows.csv`, `all_events.csv` | all channels per window; all events with a `channel` column, single gestures included |
| `<recording>_events.mp4`, `events_sheet.jpg` | the events video with the talk's sound (see "The events video and player") and one picture per event |
| `labels_<rater>.csv` | emphasis label sheets |

Normal values: `data/personas/<persona>/normal.csv` (body), `gesture_normal.json`, `face_normal.json`, `voice_normal.json`.

## The emphasis test (paper, section 3.2)

**What it asks.** Perceived emphasis is a moment that viewers identify as being given prominence in the delivery. The
hypothesis H1: a model that uses the body, face and voice features together finds those seconds better than the best
model that uses only one channel. H0: it does no better. Gestures count as part of the body, because they come from the
same pose tracks.

**What each dimension gives the test**, per 1 second window (every numeric column of its windows file):

| Channel | Features |
|---|---|
| Body, gestures included | wrist speed and acceleration and lean (mean and the share of frames with a value); ARBEE's speed, acceleration and jerk of hands, elbows and shoulders, hand-shoulder and hand distances, torso height and upper-body area (mean, max, share); the share of the second with a gesture (any, left, right, both), gestures and beat-like gestures starting, largest gesture size and speed, a repeated pattern |
| Face | head yaw, pitch and roll, gaze, 17 Action Unit intensities and 18 presences (mean, max, share), face tracking share |
| Voice | audio, pause and voiced shares, pitch and loudness and their change from normal, the 88 eGeMAPS features |

**How it runs:**

1. For each talk, **Label sheet...** makes `labels_<rater>.csv` with one row per window. Each rater watches the talk
   with sound, alone, and writes 1 in `emphasis` for every second they perceive as emphasis.
2. **Run emphasis test** (`runs/emphasis.py`):
   - reports agreement between raters (percent agreement and Cohen's kappa);
   - reference label: emphasis when more than half of the raters marked it;
   - whole speakers go to training, validation or test, so no speaker is in two sets (`VALIDATION` / `TEST` at
     the top, or automatically: the last third of the speakers by ID is held out for testing, at least one, and the
     speaker before them is the validation speaker);
   - one logistic regression per channel (body including gestures, face, voice) and one on all features, trained the
     same way; the validation speakers choose the strongest single channel;
   - on the test speakers: macro-F1 (the average of the F1 of "emphasis" and "no emphasis") of the combined model
     minus the strongest single channel, per speaker, and a 95% interval from resampling the test speakers.
   - H1 is supported only when the whole interval is above 0. It needs at least 3 speakers, and 2 or more test
     speakers before it draws a conclusion. Results: `data/results/emphasis.csv`.
   - For information it also shows "body without gestures" and "gestures only", so all four dimensions are visible;
     they do not take part in the test.

## Settings

Each file has its settings at the top. The main ones:

| File | Settings |
|---|---|
| `project.py` | `WINDOW_MS` (all channels), default pose `MODEL`, where OpenFace is looked for |
| `arbee_body.py` | `MIN_VISIBILITY`, `SMOOTH_MS`, `STEP_MS`, `HANDS`, body event limits (`FAST`, `STILL`, ...) |
| `gesture_style.py`, `review_gestures.py` | gesture rules and style-change limits |
| `review_face.py` | head pose and gaze limits, eyebrow and blink rules |
| `steps.py` | `FACE_OVERLAY`, `FACE_MIN_CONFIDENCE`, `PAUSE_DBFS`, `MIN_PAUSE_MS` |
| `record_persona.py` | `CAMERA`, `SOUND` (record the microphone), `MICROPHONE`, `SOUND_DELAY_MS`, the scripted steps |
| `review_voice.py` | pitch, loudness, pause and missing-audio limits |
| `show_events.py` | `SOUND` (play the sound), `FULLSCREEN` (start the player in full screen), video size (`VIDEO_BOX`), list and panel sizes, `FREQUENT` (skipped by N/P and the pictures), `TRAIL_MS`, the voice graph's time span, colours, `NOTES`, `FINDINGS` |
| `emphasis.py` | majority rule, speaker split, training, bootstrap |

## What changed compared with the four folders

| Where | Change | Why |
|---|---|---|
| `arbee_body.py` | acceleration divides by the time between the middles of the two frame gaps | the recordings have uneven frame gaps (24-73 ms); a constant acceleration of 2.0 read 1.66-2.52 before, exactly 2.00 now |
| `arbee_body.py` | every video frame is made contiguous in memory before tracking | for some widths (A01's 1552x1552 videos) PyAV pads each row, MediaPipe read a scrambled picture and found no body in any frame |
| `audio.py` | audio timestamps may jitter by up to half an audio frame | the Windows Camera app's audio jitters by ±0.3 ms; the voice component stopped with "Audio timestamps overlap" on every such recording |
| `voice_analysis.py` | pitch and loudness changes use the window median | the normal value is a median; with the window mean, octave errors made a talk compared with itself +2.2 semitones "higher" in half of all windows |
| `review_voice.py` (new) | voice events in the same columns as the other channels | the voice component had none, so the timeline could not show pitch or pause changes |
| `review_face.py` | head tilt, eyebrow raise and blink-rate events; works without normal values | the paper lists turns, tilts, eyebrow raises and blinks; only turns, pitch and gaze were reported |
| `gesture_style.py`, `gesture_tracking.py` | reads the body step's `body_frames.csv`; models from `data/checkpoints/` | the video is tracked once instead of twice |
| `project.py`, all channels | one `WINDOW_MS`; the pose model, OpenFace path and channel folders in one place | the channels must use the same windows to be joined |
| `make_persona.py` | also saves the normal video's wrist tracks | the gesture normal style needs them |
| `plot_gestures.py`, `join_windows.py` | `plot()` and `join()` functions (command lines unchanged) | so the app can call them |
| `app.py`, `steps.py`, `show_events.py` | one app for all channels; an events player with the video, the list of all events, the voice graph, a bar per channel, the landmarks of every channel and the papers' findings | the combined review timeline of the paper |
| `combine.py` | single gestures are events in `all_events.csv` | gestures were drawn but not described |
| `app.py` | **Stop** ends the whole process tree | tracking processes and OpenFace kept running before |
| `record_persona.py` | records the microphone too; the sound goes into the video on the video's clock | the app's videos had no sound, so the voice channel needed the Camera app |
| `record_persona.py`, `script_check.py` (new), `tune.py` | the scripted video also has face and voice steps; **Check script** compares every channel with them; tuning skips them | the scripted video could only check the body |

## Checks run

- Synthetic tracks: still wrist (speed 0), constant speed (0.6 sw/s exactly, acceleration 0), tracking gap (blank,
  not bridged), constant acceleration on talk2's real uneven timestamps (exactly 2.0), lean sign, window edges
  and valid fractions, the same `WINDOW_MS` in all channels.
- The teammates' own tests: `python -m unittest test_gestures test_face` in `runs/` (7 tests, pass).
- Real recordings of F01: **Analyse all** on talk1 (with sound: body, gestures, voice, combine), talk2 and the scripted
  video (no sound: body, gestures, combine); **Make all** normal values; the Praat pitch check on talk1 (86% of frames
  within 100 cents of Praat); the events videos; the app window and its buttons.
- The scripted video against its timeline: still hands, lean left, lean right, lean forward and the hidden right
  wrist are found where they happened; lean back is not (depth from one camera).
- Face, with a stand-in program that writes OpenFace's CSV format with known head turns, tilts, eyebrow raises,
  blinks and lost tracking: every one was found at the right time and the windows matched the body windows (the
  stand-in output was deleted afterwards).
- Face, with the real OpenFace 2.2.0 on F01's normal video (Normal values: Face): 2,773 of 2,793 frames accepted
  (99.3%), every OpenFace row matched its video frame's timestamp, and the normal values are plausible (head yaw
  8.8°, pitch 11.8°, roll -6.2°, 25 blinks and 11 eyebrow raises per minute).
- Face, with the real OpenFace on talk1: 1,237 of 1,242 frames accepted, 43 face events.
- Sound in the player (with a simulated speaker, nothing was played aloud): picture and sound stayed within half a
  frame (median +23 ms, 90% between -23 and +29 ms) while playing, after a 5 s jump, a pause and playing again;
  M and the Sound button mute and unmute; the events video's sound lines up with the talk's to the millisecond.
- The events player on talk1: frames checked at 3.5, 13.9 and 28.8 s (the drawings of every channel, the list
  scrolling with the time, the voice graph, the notes), the findings card, and a talk without face and voice.
- The emphasis test on generated data with known answers (a channel without information scored at chance, the
  combined model beat the best single channel).
- **Check script** on F01's new scripted video (6:18 min, recorded with sound and the face and voice steps):
  body 7 of 8 steps (lean back missed), gestures 2 of 2, face 6 of 6, voice 3 of 5 (louder, quieter and silence
  found; the higher and lower voice changed the pitch only by about 1-2 semitones, below the 3 semitone limit).
  False alarms while talking normally: body 7, face 9, voice 8. With generated events every found, missed and
  false-alarm case was counted right, and the tuner reads the new timeline and skips its face and voice steps.
- A01's normal video (1552x1552): before the fix no body was found in any of its 2,982 frames, after it the
  shoulders were found in 100% and the wrists in 99%; A01's body and gesture normal values and talk1 were made again.
- **Check videos again**: it also warns when the body normal values are empty. On a test video it reported a missing timeline, an unreadable one, one from another
  recording (its times did not fit the video) with an unknown step and no face or voice steps, and hips out of
  view during a lean step; a fitting timeline gave no warning. On F01 it found no problems.
- Recording with sound, with a simulated camera and microphone (nothing was recorded for real): a beep at a known
  moment lands within 2 ms of it; with the sound off, without a microphone and with a silent microphone the video
  is still saved, with a warning; openSMILE reads the recorded sound.

## Known limitations and open items

- **Face events depend on the normal video**: talk1 was filmed in other light and framing than F01's normal video,
  so it had 43 face events (gaze and head angles differ from normal). Make the normal values in the same spot and
  light as the talks.
- **The pitch steps were found only once in 8** (see "Results"): the speakers changed their pitch by 1-2.5
  semitones. Either change the pitch more in those steps, or lower `PITCH_ST` / `MIN_DURATION_MS` in
  `runs/review_voice.py`. The events in the "talk normally" parts of the scripted videos (see "Results") show the
  limits are not tuned yet.
- **Sound and picture in the app's recordings** are matched on the computer's clock. The camera's own delay (often
  50-150 ms for webcams) is not measured, so the sound can come slightly before the picture. Check once: clap in
  front of the camera and look at the recording frame by frame; if the clap is heard before the hands meet, set
  `SOUND_DELAY_MS` to the difference. The Windows Camera app does not have this problem. Not yet tried with the
  real camera and microphone.
- **Thresholds are not tuned** on labelled data except the body limits (suggested on all four personas, not applied,
  see "Results"). The pause threshold of
  -45 dBFS counted some quiet speech as pause in talk1; check it with your microphone.
- **Times are the video's own timestamps.** Videos recorded in the app start at a few seconds (talk2 at 16.1 s), so
  their times are later than a normal video player shows; the BLA player uses the same times as the CSVs.
- **Forward/back lean** comes from MediaPipe's estimated depth and is experimental: leaning back was found for none
  of the four people (see "Results").
- **The emphasis test** needs label sheets from 2 or more raters for talks of at least 3 speakers.

## Results

From the files in `data/` on 8 December 2026. For this section **Check script** was run for all four people (D01
had none yet) and **Tune** on all four (the earlier `tuning.csv` used F01 only and kept every limit as it was);
nothing was analysed again.

### The data

Four people, each standing in front of a camera at home:

| Person | Normal video (100 s) | Scripted video (6:18, 24 steps) | Talks |
|---|---|---|---|
| F01 (Felix) | 2560x1440, 26 fps, the app's recorder | same camera | talk1 61 s, talk2 4:50 (no sound), talk3 61 s |
| A01 (Adrian) | 1552x1552, 30 fps, imported | same camera | talk1 77 s |
| C01 (Claudio) | 1552x1552, 22 fps, whole body from afar | **another camera**: 1280x720, close up | talk1 64 s |
| D01 (Darius) | 1280x720, 30 fps | same camera | none |

In all 13 recordings: 6.7 min of normal video, 25.2 min of scripted video and 9.2 min of talks, all four channels
analysed (talk2: body and gestures only).

### Research question, part 1: are the measurements reliable?

These are the checks of the paper's "Proposed evaluation".

**Pose** (**Check pose model**: joints clicked by hand in four talks, at the visibility limit in use, 0.5):

| Talk | Clicked points | Missed: lite / full / heavy | Median error in shoulder widths: lite / full / heavy | Frames per second: lite / full / heavy |
|---|---|---|---|---|
| F01 talk2 | 388 | 2 / 0 / 7 | 0.087 / 0.077 / 0.076 | 287 / 263 / 128 |
| F01 talk3 | 84 | 0 / 0 / 0 | 0.073 / 0.073 / 0.084 | 140 / 84 / 42 |
| A01 talk1 | 97 | 0 / 0 / 0 | 0.083 / 0.075 / 0.067 | 292 / 253 / 98 |
| C01 talk1 | 85 | 0 / 0 / 0 | 0.093 / 0.080 / 0.071 | 140 / 125 / 72 |

The full model missed no clicked joint and was within 0.07-0.08 shoulder widths (about 3 cm for 40 cm shoulders).
Heavy was more accurate in two talks, the same in one and less in one, missed 7 joints in talk2 and was 1.7-2.6x
slower; lite was the least accurate in three talks. Full, the model in use, is the best balance.

The body was in view (share of frames with the joint found): in the normal videos wrists 95-100%, shoulders and
hips 95-100%; in the scripted videos wrists 95-98% for F01 and A01, 83-89% for C01 (lost mostly during the face
steps) and only **35-38% for D01**: from the lean steps on D01's wrists were often lost (in the frames checked the
arms hang at the sides, and the person is small in a 1280x720 picture), though shoulders and hips stayed at 99.8%.

**Face** (OpenFace): 93-100% of the frames were accepted (tracking confidence 0.8 or more) in the 12 recordings with
a face analysis; the lowest was A01's scripted video, which includes covering the face. All 24 face steps were
found at the right time (below). The head movements were large: turns of 38-61°, looking down 22-54°, tilts
19-74°, far above OpenFace's published head pose error of 2.6°. Small head movements were not tested.

**Gestures**: no hand-marked gesture file was made, so precision and recall against marked gestures (**Check
gestures...**) are **not measured**. A gesture was found in all 8 hand-waving steps.

**Voice** (**Check pitch**, openSMILE against Praat, four talks, 2,735-3,180 voiced 10 ms frames each): median
difference 18-30 cents (a fifth to a third of a semitone); 66-83% of the frames within half a semitone, 85-94%
within one; near-octave disagreements in 0.4-4.9% of the frames (most in F01 talk1). The 3 semitone event limit is
about ten times the usual disagreement, so a missed pitch step is not a measuring error.

### Every channel against the script (Check script)

Steps found (an event of the right kind during the 5-6 s step):

| Channel (steps per person) | F01 | A01 | C01 | D01 | All four |
|---|---|---|---|---|---|
| Body (8) | 7 | 6 | 3 | 5 | 21 of 32 (66%) |
| Gestures (2) | 2 | 2 | 2 | 2 | 8 of 8 |
| Face (6) | 6 | 6 | 6 | 6 | 24 of 24 |
| Voice (5) | 3 | 4 | 2 | 2 | 11 of 20 (55%) |
| All (21) | 18 | 18 | 13 | 15 | 64 of 84 (76%) |

Per step, out of four people:

- **always found**: fast hands (both times, in body and gestures), turn head left, turn head right, look down,
  tilt head, raise eyebrows, cover face, quieter, silence;
- **3 of 4**: still hands (A01 missed), lean right (C01), hand hidden (C01);
- **2 of 4**: lean left (F01, A01), lean forward (F01, A01), louder (F01, A01);
- **1 or 0**: higher pitch 1 (A01), lower pitch 0, lean back 0.

Why the misses happened, from the measured values:

| Step | Missed by | What the numbers show |
|---|---|---|
| Lean back | all four | Against the rest of each scripted video the forward/back angle moved only -7° (F01), -3° (A01) and about 0° (C01, D01), far from the 25° limit. Against the normal video (what the rule uses) three of the four even point forward, because the angle's level differs between videos: F01's was 16° higher in the scripted video than in the normal one, same camera, 7 minutes apart. The angle comes from MediaPipe's estimated depth with one camera in front, and sideways leans moved it too (A01 +5° and +12°). It does not measure leaning back. |
| Lean forward | C01, D01 | +16° and +6°, under the 25° limit (F01 +42° and A01 +35° were found) |
| Lean left, right | C01 both, D01 left | C01's sideways angle hardly moved (+0.7° and 0° against the rest of the scripted video): in the frames checked C01 stays upright and stands further to one side, which is not a lean. C01's normal values come from the other camera, so the usual angle (-4.8°) does not fit the scripted video either (there both steps read +3 to +4°). D01 leaned left 9.3°, just under the 10° limit (right 10.5°, found). |
| Still hands | A01 | A01's hands slowed to 0.30x the normal speed and the rule needs less than 0.3x. A01's normal hand speed (0.1 shoulder widths/s) is 2-7x lower than the others', so there was little room to get stiller. |
| Hand hidden | C01 | Both wrists were tracked through the whole step and both hands are in view in the video: the hand was not hidden. |
| Higher, lower pitch | 7 of 8 | During the steps the pitch moved mostly 1-2.5 semitones: F01 at most +1.3 up and -2.4 down, C01 +1.6 up and one second at -7.6 down, D01 went down when asked to go up. The rule needs 3 semitones for 2 s. Only A01's higher voice (+2.5 to +14) was found. |
| Louder | C01, D01 | 1.3-1.8x louder, with at most one second above 1.5x; the rule needs 1.5x for 2 s (F01 up to 2.8x and A01 up to 3.2x were found) |

Two of the "always found" steps say less than they seem: people raise their eyebrows 9-15 times a minute while
talking, so a 5 s step holds one by chance more often than not (54-70%); the same goes for gestures. The head steps,
cover face, quieter and silence are the clear successes.

For A01 and D01 the pitch also rose when speaking louder and fell when speaking quieter (D01: +2.4 against -2.7
semitones on average), as GeMAPS describes (pitch and loudness rise together with vocal arousal); F01 and C01 show
no such pattern.

**Events where the script asked for nothing** (the "talk normally" parts, about 0.7 min per person):

| Channel | F01 | A01 | C01 | D01 | Mostly |
|---|---|---|---|---|---|
| Body | 7 | 13 | 3 | 11 | A01: 10 fast hands (any movement is fast next to A01's very calm normal video); D01: fast hands and lost wrists |
| Gestures | 21 | 13 | 20 | 16 | single gestures, which belong to normal talking |
| Face | 9 | 15 | 22 | 19 | eyebrow raises (6, 9, 16, 18) |
| Voice | 8 | 5 | 3 | 11 | long pauses (6, 5, 2, 7) |

Many of these are normal behaviour rather than mistakes (gestures, eyebrow raises, pauses); the body events are the
real false alarms. Events that only overlap these parts are counted too.

### Body limits tuned on all four (Tune)

F1 per window of the body events against the scripted steps:

| Limit | In use | Suggested | F1 in use -> tuned | F1 on the person left out: A01, C01, D01, F01 |
|---|---|---|---|---|
| STILL, STILL_MS | 0.3, 3000 | 0.4, 3000 | 0.33 -> 0.37 | 0.00, 0.26, 0.60, 0.26 |
| LEAN_DEG | 10 | 7.5 | 0.75 -> 0.85 | 1.00, 0.00, 0.44, 0.95 |
| PITCH_DEG | 25 | 25 | 0.33 -> 0.33 (lean back 0.00) | 0.50, 0.00, 0.00, 0.14 |

The suggestions are saved in `data/results/tuning.csv` and **not applied**. With them A01's still hands (0.30x) and
D01's lean left (9.3°) would probably be found; C01's leans would not. The scores on the person left out swing from
0 to 1: four people are too few to fix these limits.

### The four people differ a lot (normal videos)

| | F01 | A01 | C01 | D01 |
|---|---|---|---|---|
| Hand speed, left / right (shoulder widths/s) | 0.52 / 0.74 | 0.10 / 0.09 | 0.45 / 0.55 | 0.21 / 0.23 |
| Gestures per minute | 22.7 | 4.3 | 21.1 | 7.5 |
| Share of time gesturing | 60% | 7% | 70% | 17% |
| Gestures with both arms | 58% | 100% | 62% | 64% |
| Dominant arm | balanced | balanced | balanced | right |
| Blinks per minute | 35.3 | 12.2 | 10.7 | 18.6 |
| Eyebrow raises per minute | 9.4 | 11.6 | 11.5 | 14.5 |
| Voice pitch | 131 Hz | 118 Hz | 99 Hz | 110 Hz |

Hand speed differs up to 7x, the gesture rate 5x, the blink rate 3x, and C01's usual pitch is 4.8 semitones below
F01's, more than the 3 semitone event limit. One limit for everyone would not work: F01's normal hand speed is 7x
A01's. This supports the paper's choice to compare each speaker with their own normal video, and to keep each
speaker in only one of training, validation and test.

The other side: the events are only as good as the normal video. In this data:

- C01's normal and scripted videos came from different cameras and framing, so C01's lean angles did not fit;
- A01 gestured 14 times a minute in the talk but 4.3 in the normal video, so the talk got 15 fast-hand events in
  77 s;
- loudness depends on the microphone, the distance and the way of speaking: A01's talk was 3.3x louder than A01's normal video and F01's
  talk3 2.1x, through the whole talk (one "louder" event after another). That is a change of level, not moments of
  emphasis.

### The talks

| Talk | Length | Body | Gestures: single / style changes | Face | Voice |
|---|---|---|---|---|---|
| F01 talk1 | 61 s | 1 | 20 / 0 | 43 | 3 |
| F01 talk2 | 4:50 | 18 | 109 / 12 | not analysed | no sound |
| F01 talk3 | 61 s | 0 | 18 / 1 | 19 | 13 |
| A01 talk1 | 77 s | 18 | 18 / 8 | 53 | 9 |
| C01 talk1 | 64 s | 2 | 19 / 1 | 25 | 4 |

- Gesture rates in the talks (per minute of tracked time) were close to the normal videos for F01 (18.3-25.2 vs
  22.7 a minute) and C01 (18.2 vs 21.1); A01 gestured 3x more than in the normal video (14.1 vs 4.3).
- Every number of every button, with the talks' cameras (A01's talk 1280x720, C01's talk 2880x2160 at 60 fps), is
  in the appendix of `papers/paper.tex` ("Complete Prototype Data").
- Eyebrow raises are the largest group of face events (14-23 per talk); F01 talk1's 43 come partly from its
  different light and framing (see "Known limitations").
- In F01 talk3 the voice was 2.1x louder and 1.2 semitones higher than normal throughout: a presenting voice
  against a conversational one.

### Research question, part 2: the hypothesis (H1: Δ > 0)

**Outcome: H1 is not supported, and H0 cannot be rejected.** The four of you labelled the four talks (10 sheets,
`labels_<rater>.csv`; one cell of Darius's sheet for A01 read `` `1 `` and was corrected to 1). D01 has no talk, so
there were 3 speakers and the automatic split was: training A01, validation C01, test F01.

| Talk | Raters | Agreement | Cohen's kappa | Marks within 1 s of another rater's | Seconds marked by more than half |
|---|---|---|---|---|---|
| A01 talk1 | Darius, Felix | 83% | 0.48 | 74% | 9 of 77 |
| C01 talk1 | Adrian, Felix | 70% | -0.01 | 35% | 2 of 64 |
| F01 talk1 | Adrian, Claudio, Darius, Felix | 70% | -0.04 | 30% | 1 of 62 |
| F01 talk3 | Claudio, Felix | 60% | 0.04 | 48% | 4 of 62 |

| Model | Validation (C01) | Test (F01) |
|---|---|---|
| Body (gestures included) | 0.256 | 0.301 |
| Face (strongest on validation) | 0.327 | 0.493 |
| Voice | 0.273 | 0.394 |
| Combined | 0.211 | 0.434 |
| Never emphasis (baseline) | 0.492 | 0.490 |

- Δ = combined - face = **-0.059** on the only test speaker: the combined model did worse.
- Neither model beat a model that never says "emphasis" (0.49).
- With one test speaker the interval has no width; the rule needs the whole interval above 0.
- The raters mostly did not agree on which second was emphasis (kappa about 0 on three of the four talks), though
  many marks were within a second of each other: longer segments (for example 3-5 s) would likely agree better.
- The test is in `data/results/emphasis.csv`. Choosing another split now because it gives a better Δ would be
  cherry-picking; the split was the automatic one, fixed before the labels existed.

What a conclusive test needs: labels the raters agree on (longer segments, a short shared definition), a talk from
D01 and more speakers, so that two or more speakers can be held out (`TEST` in `runs/emphasis.py`).

### Exploratory hypothesis H2 (formulated after the emphasis test)

**H2: the analyser's events coincide with the instructed changes in the scripted videos more often than expected by
chance.** It answers the first part of the research question and is reported as exploratory, because it was written
after the data were collected. Test: a permutation test. Each channel's events are shifted circularly by a random
offset within the scripted video (keeping their rate and clustering), the 84 checks of **Check script** are counted
again, 10,000 times; p is one-sided, and 0.0001 is the smallest possible value. Run it with
`python solution\runs\chance_test.py` (set `PERSONAS` at the top to leave someone out).

| Channel | Found | By chance (95% of shuffles) | p | Without F01 (body limits were tuned on F01) | p |
|---|---|---|---|---|---|
| Body | 21 of 32 | 5.4 (2-11) | 0.0001 | 14 of 24 (chance 3.9) | 0.0002 |
| Gestures | 8 of 8 | 3.5 (1-6) | 0.0016 | 6 of 6 (2.2) | 0.0030 |
| Face | 24 of 24 | 5.7 (2-11) | 0.0001 | 18 of 18 (4.5) | 0.0001 |
| Voice | 11 of 20 | 4.0 (2-7) | 0.0003 | 8 of 15 (3.0) | 0.0010 |
| All | 64 of 84 | 18.5 (12-27) | 0.0001 | 46 of 63 (13.5) | 0.0001 |

**Outcome: H2 is supported**, for every channel and also without F01. Being exploratory, it should be confirmed on
new speakers before it is presented as a finding of the study.

### What these four people show

1. **The whole pipeline ran on all four people's recordings**, from at least five camera setups, on one timeline: the
   events of every channel lined up with the scripted steps.
2. **Reliable here**: pose tracking with the full model (no missed joint, 0.07-0.08 shoulder widths), face tracking
   and head movements (all head steps found), fast hand movements (8 of 8 in body and gestures), the quieter and
   silent voice (8 of 8), and the pitch measurement (openSMILE agrees with Praat within a third of a semitone).
3. **Partly reliable**: sideways lean (5 of 8: only a real tilt counts and the 10° limit is borderline), still
   hands (3 of 4), louder voice (2 of 4).
4. **Not reliable as built**: forward/back lean (2 of 8, lean back 0 of 4: one camera in front does not see depth
   well) and pitch changes on request (1 of 8: people changed their pitch by only 1-2.5 semitones, the measurement
   itself was fine).
5. **People differ more than the changes we look for**: 7x in hand speed, 5x in gesture rate, 3x in blink rate,
   4.8 semitones in pitch. Comparing each person with their own normal video is necessary, and that video has to be
   made with the same camera, framing, microphone and way of speaking as the talks.
6. **The hypothesis is not supported.** The scripted videos show that each channel catches changes the others
   cannot see (a head turn, a lean, a pause), so together they describe the behaviour more completely than any one
   channel. But on perceived emphasis the combined model did worse than face alone on the one test speaker
   (Δ = -0.059), no model beat "never emphasis", and the raters agreed little, so H0 cannot be rejected.
7. **The analyser's events are far above chance (exploratory H2, supported).** Every channel matched the instructed
   changes far more often than chance (p ≤ 0.002), also without F01.
