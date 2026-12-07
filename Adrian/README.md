# Voice analysis for public speaking

Use the original video with sound, the same recording ID as the body and face runners, and a 64-bit Python 3.12 environment. PyAV decodes the first audio track to 16 kHz mono. openSMILE extracts eGeMAPSv02 acoustic features for reviewing a recording or using it in a separately trained perceived-emphasis model.

## Run

From the repository root, with the environment activated:

```sh
python -m pip install -r Adrian/requirements.txt
python Adrian/app.py --video talk1.mp4 --recording-id A01_talk1 --output outputs/A01_talk1 --baseline normal.mp4
```

Record the optional normal clip with the same speaker, microphone, and recording setup. The runner uses the median pitch and loudness across voiced baseline frames. The relative measures use voiced frames from the talk window. With no baseline supplied, the relative fields stay blank.

| File | Contents |
| --- | --- |
| `voice_frames.csv` | Audio presentation timestamps, voiced status, pitch in Hz, loudness, and 25 frame-level descriptors. |
| `voice_windows.csv` | One-second windows, 88 eGeMAPS functional columns, audio coverage, voiced and pause fractions, and optional speaker-relative measures. |
| `voice_pauses.csv` | Start, end, and duration of sustained low-energy audio. |
| `voice_summary.json` | Extraction settings, software versions, and reference values for speaker normalization. |

Join the windows on `recording_id,start_ms,end_ms`. Like the body and face runners, the voice runner uses presentation timestamps and half-open one-second windows. It preserves delayed audio starts and missing spans. Use a left join from the video timeline to retain windows before or after the audio track. Frame-level pitch is blank during unvoiced intervals. Pitch-related functionals are blank in windows without voiced frames. Functionals are also blank when a window contains multiple discontinuous audio spans or less than 100 ms of audio. The audio coverage column records the fraction of the window with samples.

Pause detection starts at **−45 dBFS for 200 ms**. Adjust `--pause-dbfs` and `--min-pause-ms` for the microphone and room. Missing samples do not count as pauses. Quiet speech can be counted as a pause, so check against the recording. eGeMAPS loudness is an acoustic feature and has no calibrated sound-pressure unit.

## Check pitch against Praat

Use a normal or scripted clip with clearly voiced speech. The comparison pairs voiced estimates up to 10 ms apart and reports differences in cents. Review flagged near-octave disagreements against the recording.

```sh
python -m pip install praat-parselmouth
python Adrian/pitch_check.py --video scripted.mp4 --output outputs/A01_scripted/voice_pitch_check.csv
```
