import csv
import json
import os
import re
import shutil
import subprocess
import sys
import traceback
from argparse import Namespace
from datetime import datetime
from pathlib import Path

import cv2  # before av (imported by arbee_body), otherwise windows hang in WSL
import av
import numpy as np

import arbee_body as ab
import combine
import emphasis
import gesture_style
import make_persona
import plot_gestures
import pose_check
import project
import record_persona
import review_face
import review_gestures
import review_voice
import script_check
import show_events
import tune
import voice
import voice_analysis
from audio import read_audio

HERE = Path(__file__).resolve().parent
FACE_OVERLAY = True  # OpenFace also saves openface.avi with its tracking drawn on the video (a large file)
FACE_MIN_CONFIDENCE = 0.8  # OpenFace frames below this tracking confidence stay blank (Darius's default)
PAUSE_DBFS = -45  # voice: a pause is quieter than this (Adrian's default, check it against your microphone)
MIN_PAUSE_MS = 200  # voice: the shortest pause


def video_path(persona, talk):
    if talk in ["normal.mp4", "scripted.mp4"]:
        return project.persona_file(persona, talk, ab.PERSONAS)
    return project.talks_folder(persona, ab.PERSONAS) / talk


def ids(persona, talk):
    name = Path(talk).stem
    return project.recording_id(persona, name), project.results_folder(persona, name, ab.OUTPUT)


def line(event):
    message = event["message"]
    if combine.TIME.match(message):
        return message
    return f"{combine.clock(float(event['start_ms']))}-{combine.clock(float(event['end_ms']))} {message}"


def run_script(name, *values):
    flags = subprocess.CREATE_NO_WINDOW if sys.platform == "win32" else 0
    sys.stdout.flush()
    # stdout given explicitly: on Windows a child's output is lost otherwise when the app runs this step
    done = subprocess.run([sys.executable, "-u", str(HERE / name), *map(str, values)],
                          stdout=sys.stdout, stderr=subprocess.STDOUT, creationflags=flags)
    return done.returncode == 0


def run_all(plan, *values):
    states = []
    for name, step, skip in plan:
        print()
        print(f"===== {name}")
        if skip:
            print(f"Skipped: {skip}")
            states.append(f"{name} skipped ({skip})")
            continue
        try:
            done = step(*values) is not False
        except Exception:  # one channel failing must not stop the others
            traceback.print_exc()
            done = False
        states.append(f"{name} {'done' if done else 'NOT done'}")
    print()
    print("Summary: " + ", ".join(states))
    return all("NOT done" not in state for state in states)


def video_info(path):
    with av.open(str(path)) as container:
        stream = container.streams.video[0]
        width, height = stream.codec_context.width, stream.codec_context.height
        if stream.duration is not None:
            seconds = float(stream.duration * stream.time_base)
        else:
            seconds = (container.duration or 0) / 1_000_000
        frames = stream.frames or round(seconds * float(stream.average_rate or 0))
        sound = bool(container.streams.audio)
    fps = frames / seconds if seconds else 0.0
    warnings = []
    if fps < 25:
        warnings.append(f"Only {fps:.0f} fps: add light, the camera slows down in the dark")
    if width < 1920:
        warnings.append(f"The video is only {width}x{height}")
    if not sound:
        warnings.append("No sound: the voice channel needs it")
    return {
        "file": path.relative_to(project.ROOT).as_posix() if path.is_relative_to(project.ROOT) else str(path),
        "recorded": datetime.now().strftime("%Y-%m-%d %H:%M"),
        "imported": True,
        "size": f"{width}x{height}",
        "fps": round(fps, 1),
        "seconds": round(seconds, 1),
        "sound": sound,
        "warnings": warnings,
    }


def import_video(persona, key, source):
    source = Path(source)
    if source.suffix.lower() != ".mp4":
        print("Choose an .mp4 video (the Windows Camera app saves .mp4).")
        return False
    target = project.persona_file(persona, f"{key}.mp4", ab.PERSONAS)
    target.parent.mkdir(parents=True, exist_ok=True)
    part = target.with_name(f"{key}.part.mp4")
    print(f"Copying {source.name} to {target} ...")
    shutil.copyfile(source, part)  # a new date, so the normal values show as out of date
    os.replace(part, target)
    info = video_info(target)
    project.save_video(persona, key, info)
    print(f"Imported the {key} video: {info['seconds']:.0f} s, {info['size']}, {info['fps']:.0f} fps, "
          f"sound: {'yes' if info['sound'] else 'no'}")
    for warning in info["warnings"]:
        print(f"Warning: {warning}")
    timeline = project.persona_file(persona, "timeline.csv", ab.PERSONAS)
    if key == "scripted" and timeline.exists():
        timeline.unlink()
        print("The old timeline.csv belonged to the replaced video and was removed.")
    if key == "scripted":
        print("An imported scripted video has no timeline, so tuning cannot use it (Record writes one).")
    return True


BODY_WARNINGS = ("Shoulders", "Wrists", "Hips")  # the recorder's in-view warnings start like this


def read_timeline(path):
    """The timeline's steps, or None when it cannot be read."""
    try:
        with open(path, newline="") as file:
            steps = []
            for row in csv.DictReader(file):
                if not row["event"]:
                    raise ValueError("a step without a name")
                steps.append({"event": row["event"], "start_ms": float(row["start_s"]) * 1000,
                              "end_ms": float(row["end_s"]) * 1000})
            return steps
    except (OSError, KeyError, ValueError, TypeError):
        return None


def timeline_check(persona, video):
    path = project.persona_file(persona, "timeline.csv", ab.PERSONAS)
    if not path.exists():
        return "missing", ["No timeline.csv, so tuning and Check script cannot use this video (Record writes one)"]
    steps = read_timeline(path)
    if steps is None:
        return "cannot be read", ["timeline.csv cannot be read: it needs the columns start_s, end_s and event"]
    if not steps:
        return "empty", ["timeline.csv has no steps"]
    warnings = []
    unknown = sorted({step["event"] for step in steps} - set(script_check.EXPECTED) - {"none"})
    if unknown:
        warnings.append(f"timeline.csv has steps this version does not know: {', '.join(unknown)}")
    first, last = ab.video_span(str(video))
    begin, finish = min(step["start_ms"] for step in steps), max(step["end_ms"] for step in steps)
    if begin < first - 1000 or finish > last + 1000:
        warnings.append(f"timeline.csv ({begin / 1000:.0f}-{finish / 1000:.0f} s) does not fit the video "
                        f"({first / 1000:.0f}-{last / 1000:.0f} s): it may belong to another recording")
    other = sum(step["event"] in tune.OTHER for step in steps)
    if not other:
        warnings.append("The timeline has only body steps: record the scripted video again to also check face and voice")
    return f"{len(steps)} steps, {other} of them face and voice", warnings


def body_check(persona, key, video):
    """Shoulders, wrists and hips in view, from the body tracking of this video (only if it is newer than the video)."""
    path = project.results_folder(persona, key, ab.OUTPUT) / "body_frames.csv"
    if not path.exists() or path.stat().st_mtime < video.stat().st_mtime:
        return None
    with open(path, newline="") as file:
        rows = list(csv.DictReader(file))
    if not rows:
        return None
    times = np.array([float(row["timestamp_ms"]) for row in rows])
    seen = {label: np.array([all(row[f"{joint}_x"] for joint in joints) for row in rows])
            for label, joints, limit in record_persona.CHECKS}
    shares, warnings = {}, []
    for label, joints, limit in record_persona.CHECKS:  # the recorder's limits and words
        share = float(seen[label].mean())
        shares[label.lower()] = round(share, 2)
        if share < limit:
            note = ", so lean cannot be measured then" if label == "Hips" else ""
            warnings.append(f"{label} in view only {share:.0%} of the time{note}")
    steps = read_timeline(project.persona_file(persona, "timeline.csv", ab.PERSONAS)) if key == "scripted" else None
    texts = {event: text for event, length, text in record_persona.STEPS}
    for step in steps or []:
        if step["event"].startswith("lean"):
            during = seen["Hips"][(times >= step["start_ms"]) & (times < step["end_ms"])]
            share = float(during.mean()) if len(during) else 0.0
            if share < 0.7:
                warnings.append(f"Hips out of view during '{texts.get(step['event'], step['event'])}' "
                                f"(in view {share:.0%})")
    return shares, warnings


def check_videos(persona):
    """Looks at the persona's normal and scripted videos again: details, sound, body in view and the timeline."""
    found = False
    for key in ["normal", "scripted"]:
        video = project.persona_file(persona, f"{key}.mp4", ab.PERSONAS)
        if not video.exists():
            print(f"{key.capitalize()} video: not there yet")
            continue
        found = True
        old = project.video_info(persona, key) or {}
        info = video_info(video)
        info["recorded"] = old.get("recorded", datetime.fromtimestamp(video.stat().st_mtime).strftime("%Y-%m-%d %H:%M"))
        info["imported"] = old.get("imported", not old)  # no details yet: copied in by hand
        body = body_check(persona, key, video)
        if body is not None:
            info.update(body[0])
            info["warnings"] += body[1]
            source = "from the body tracking"
        else:  # no newer tracking: keep what the recorder saw
            info.update({label.lower(): old[label.lower()] for label, joints, limit in record_persona.CHECKS
                         if label.lower() in old})
            info["warnings"] += [warning for warning in old.get("warnings", []) if warning.startswith(BODY_WARNINGS)]
            source = "from the recording"
        values = project.persona_file(persona, "normal.csv", ab.PERSONAS)
        if key == "normal" and values.exists() and not project.has_values(values):
            info["warnings"].append("The body normal values are empty: no body was found in the normal video, "
                                    "make them again (Normal values: Body)")
        timeline = ""
        if key == "scripted":
            timeline, warnings = timeline_check(persona, video)
            info["warnings"] += warnings
        info["checked"] = datetime.now().strftime("%Y-%m-%d %H:%M")
        project.save_video(persona, key, info)

        minutes, seconds = divmod(int(info["seconds"]), 60)
        print(f"{key.capitalize()} video: {minutes}:{seconds:02d}, {info['size']}, {info['fps']:.0f} fps, "
              f"sound: {'yes' if info['sound'] else 'no'}")
        if "shoulders" in info:
            print(f"  in view ({source}): shoulders {info['shoulders']:.0%}, wrists {info['wrists']:.0%}, "
                  f"hips {info['hips']:.0%}")
        else:
            print("  in view: not known yet (make the body normal values, or analyse the scripted video)")
        if timeline:
            print(f"  timeline.csv: {timeline}")
        for warning in info["warnings"]:
            print(f"  Warning: {warning}")
        if not info["warnings"]:
            print("  No problems found")
    if not found:
        print(f"{persona} has no normal or scripted video yet.")
    return found


def add_talk(persona, source):
    source = Path(source)
    target = project.next_talk(persona, source.suffix, ab.PERSONAS)
    target.parent.mkdir(parents=True, exist_ok=True)
    print(f"Copying {source.name} to {target} ...")
    shutil.copy2(source, target)
    print(f"Added talk {target.stem}")


def run_openface(video, out, recording):
    exe = project.openface()
    if exe is None:
        print("OpenFace is not set: press 'Choose...' next to OpenFace at the top and pick FeatureExtraction.exe.")
        return None
    new = out.with_name(out.name + "_new")
    if new.exists():
        shutil.rmtree(new)
    values = ["--video", video, "--output", new, "--recording-id", recording, "--openface", exe,
              "--min-confidence", FACE_MIN_CONFIDENCE]
    if FACE_OVERLAY:
        values.append("--tracked-video")
    print(f"OpenFace on {video.name} ({exe}), this takes a while ...")
    if not run_script("face_tracking.py", *values):
        print("OpenFace did not finish (see above), the earlier face results are kept.")
        return None
    if out.exists():
        shutil.rmtree(out)
    new.rename(out)
    return out


def analyse_body(persona, talk):
    ab.SOURCE = "file"
    ab.VIDEO = str(video_path(persona, talk))
    ab.PERSONA = persona
    ab.main()
    return True


def analyse_gestures(persona, talk):
    recording, folder = ids(persona, talk)
    frames = folder / "body_frames.csv"
    if not frames.exists():
        print("No body tracking for this video yet: press Body first, the gestures use its wrist tracks.")
        return False
    out = folder / project.CHANNELS["gestures"]
    print(f"Gestures of {recording} from {frames.name} ...")
    found, style = gesture_style.run(frames, out, recording)
    overall = style[-1]
    rate = overall["gestures_per_min"]
    print(f"{len(found)} gestures, {0 if np.isnan(rate) else rate:.1f} per minute, "
          f"dominant arm: {overall['dominant_arm'] or '-'}")
    plot_gestures.plot(out, frames)
    normal = project.persona_file(persona, "gesture_normal.json", ab.PERSONAS)
    review = out / "gesture_review.csv"
    review.unlink(missing_ok=True)
    if normal.exists():
        events = review_gestures.write_events(out / "gesture_style.csv", normal, review)
        print(f"{len(events)} style changes compared with {persona}'s normal gesture style")
        for event in events[:10]:
            print("  " + event["message"])
    else:
        print(f"No normal gesture style for {persona} yet (Normal values: Gestures), so no comparison.")
    print(f"Saved in: {out}")
    return True


def analyse_face(persona, talk):
    recording, folder = ids(persona, talk)
    out = run_openface(video_path(persona, talk), folder / project.CHANNELS["face"], recording)
    if out is None:
        return False
    normal = project.persona_file(persona, "face_normal.json", ab.PERSONAS)
    if not normal.exists():
        print(f"No normal face values for {persona} yet (Normal values: Face): only lost tracking and eyebrow "
              "raises are reported.")
    events = review_face.write_events(out / "face_windows.csv", normal if normal.exists() else None,
                                      out / "face_events.csv", out / "face_frames.csv")
    print(f"Face events: {len(events)}")
    for event in events[:10]:
        print("  " + line(event))
    print(f"Saved in: {out}")
    return True


def analyse_voice(persona, talk):
    recording, folder = ids(persona, talk)
    video = video_path(persona, talk)
    if not project.has_audio(video):
        print(f"{video.name} has no sound, so there is no voice analysis. Record talks with 'Record here' "
              "(camera and microphone), or with the Windows Camera app and 'Add video...'.")
        return False
    normal = project.persona_file(persona, "normal.mp4", ab.PERSONAS)
    if project.persona_file(persona, "voice_normal.json", ab.PERSONAS).exists() and project.has_audio(normal):
        baseline, word = normal, "normal"
    else:
        baseline, word = video, "usual"
        print(f"No normal voice values for {persona} (they need a normal video with sound): "
              "the talk is compared with its own usual pitch and loudness.")
    out = folder / project.CHANNELS["voice"]
    print(f"Voice of {recording}: openSMILE eGeMAPS on the audio track ...")
    voice.run(Namespace(video=video, recording_id=recording, output=out, baseline=baseline,
                        pause_dbfs=PAUSE_DBFS, min_pause_ms=MIN_PAUSE_MS))
    events = review_voice.write_events(out, out / "voice_events.csv", word)
    print(f"Voice events: {len(events)}")
    for event in events[:10]:
        print("  " + event["message"])
    print(f"Saved in: {out}")
    return True


def analyse_combine(persona, talk):
    recording, folder = ids(persona, talk)
    return combine.combine(folder)


def analyse_all(persona, talk):
    video = video_path(persona, talk)
    return run_all([
        ("Body", analyse_body, ""),
        ("Gestures", analyse_gestures, ""),
        ("Face", analyse_face, "" if project.openface() else "OpenFace is not set"),
        ("Voice", analyse_voice, "" if project.has_audio(video) else "the video has no sound"),
        ("Combine", analyse_combine, ""),
    ], persona, talk)


def normal_body(persona):
    return make_persona.make(persona)


def normal_gestures(persona):
    frames = project.results_folder(persona, "normal", ab.OUTPUT) / "body_frames.csv"
    if not frames.exists():
        print("Make the body normal values first (Body): the gestures use the wrist tracks of the normal video.")
        return False
    out = project.channel_folder(persona, "normal", "gestures", ab.OUTPUT)
    print(f"Gestures of {persona}'s normal video ...")
    gesture_style.run(frames, out, project.recording_id(persona, "normal"))
    plot_gestures.plot(out, frames)
    path = project.persona_file(persona, "gesture_normal.json", ab.PERSONAS)
    baseline = review_gestures.make_baseline(out / "gesture_style.csv", path)
    print(f"Normal gesture style of {persona}: {baseline['gestures']} gestures, "
          f"{baseline['gestures_per_min'] or 0:.1f} per minute, dominant arm {baseline['dominant_arm'] or '-'}")
    print(f"Saved in: {path}")
    return True


def normal_face(persona):
    video = project.persona_file(persona, "normal.mp4", ab.PERSONAS)
    if not video.exists():
        print(f"No normal video for {persona} yet.")
        return False
    out = run_openface(video, project.channel_folder(persona, "normal", "face", ab.OUTPUT),
                       project.recording_id(persona, "normal"))
    if out is None:
        return False
    path = project.persona_file(persona, "face_normal.json", ab.PERSONAS)
    new = path.with_name("face_normal.new.json")
    new.unlink(missing_ok=True)
    baseline = review_face.make_baseline(out / "face_windows.csv", new, out / "face_frames.csv")
    os.replace(new, path)
    print(f"Normal face values of {persona}:")
    for name, value in baseline.items():
        print(f"  {name:22s} {value:8.3f}")
    print(f"Saved in: {path}")
    return True


def normal_voice(persona):
    video = project.persona_file(persona, "normal.mp4", ab.PERSONAS)
    if not video.exists():
        print(f"No normal video for {persona} yet.")
        return False
    if not project.has_audio(video):
        print("The normal video has no sound, so there are no normal voice values. Record it again in the app "
              "(the recorder now records the microphone too) or import a Windows Camera app video.")
        return False
    print(f"Normal voice of {persona} from {video.name} ...")
    analyzer = voice_analysis.VoiceAnalyzer()
    pitch, loudness = analyzer.baseline(analyzer.frames(read_audio(video)))
    values = {"video": video.name, "pitch_semitones": round(pitch, 4),
              "pitch_hz": round(voice_analysis.pitch_hz(pitch), 2), "loudness": round(loudness, 4),
              "made": datetime.now().strftime("%Y-%m-%d %H:%M")}
    path = project.persona_file(persona, "voice_normal.json", ab.PERSONAS)
    path.write_text(json.dumps(values, indent=2) + "\n", encoding="utf-8")
    print(f"  pitch {values['pitch_hz']:.0f} Hz ({pitch:.2f} semitones), loudness {loudness:.3f}")
    print(f"Saved in: {path}")
    return True


def normal_all(persona):
    video = project.persona_file(persona, "normal.mp4", ab.PERSONAS)
    return run_all([
        ("Body", normal_body, ""),
        ("Gestures", normal_gestures, ""),
        ("Face", normal_face, "" if project.openface() else "OpenFace is not set"),
        ("Voice", normal_voice, "" if project.has_audio(video) else "the normal video has no sound"),
    ], persona)


def show(persona, talk):
    recording, folder = ids(persona, talk)
    if (folder / "body_windows.csv").exists():
        print("Putting the channels together first ...")
        combine.combine(folder)  # files only change when an analysis changed something
    show_events.VIDEO = str(video_path(persona, talk))
    show_events.PERSONA = persona
    return show_events.main()


def check(persona, talk):
    pose_check.VIDEO = str(video_path(persona, talk))
    pose_check.PERSONA = persona
    pose_check.main()


def check_script(persona):
    folder = project.results_folder(persona, "scripted", ab.OUTPUT)
    timeline = project.persona_file(persona, "timeline.csv", ab.PERSONAS)
    if not timeline.exists():
        print("No timeline.csv: record the scripted video in the app (2 Scripted video > Record).")
        return False
    if not (folder / "body_windows.csv").exists():
        print("Analyse the scripted video first (All on the 'scripted' row).")
        return False
    combine.combine(folder)  # files only change when an analysis changed something
    return script_check.check(folder, timeline)


def check_gestures(persona, talk, marks):
    recording, folder = ids(persona, talk)
    events = folder / project.CHANNELS["gestures"] / "gesture_events.csv"
    if not events.exists():
        print("Analyse the gestures of this video first.")
        return False
    print(f"Detected gestures against the hand-marked ones in {Path(marks).name}:")
    return run_script("check_gestures.py", events, marks)


def pitch(persona, talk):
    recording, folder = ids(persona, talk)
    video = video_path(persona, talk)
    if not project.has_audio(video):
        print(f"{video.name} has no sound.")
        return False
    print("Comparing openSMILE's pitch with Praat on the voiced frames ...")
    return run_script("pitch_check.py", "--video", video,
                      "--output", folder / project.CHANNELS["voice"] / "voice_pitch_check.csv")


def labels(persona, talk, rater):
    recording, folder = ids(persona, talk)
    rater = re.sub(r"[^A-Za-z0-9_-]", "", rater)
    if not rater:
        print("Give the rater a name with letters or numbers.")
        return False
    if not (folder / "body_windows.csv").exists():
        print("Analyse the body first: the label sheet has one row per window.")
        return False
    path = folder / f"labels_{rater}.csv"
    if path.exists():
        print(f"{path} already exists and was not replaced.")
        return True
    emphasis.make_sheet(folder, rater)
    print(f"Label sheet saved: {path}")
    print("Watch the talk with sound and write 1 in the emphasis column of every second you perceive as emphasis.")
    print("Leave the other rows blank. Each rater fills in their own sheet without seeing the others.")
    return True


def live(persona):
    ab.SOURCE = "live"
    ab.PERSONA = persona
    ab.main()


STEPS = {
    "normal": record_persona.record_normal,
    "scripted": record_persona.record_scripted,
    "import": import_video,
    "check_videos": check_videos,
    "normal_all": normal_all,
    "normal_body": normal_body,
    "normal_gestures": normal_gestures,
    "normal_face": normal_face,
    "normal_voice": normal_voice,
    "tune": tune.main,
    "talk": record_persona.record_talk,
    "add": add_talk,
    "all": analyse_all,
    "body": analyse_body,
    "gestures": analyse_gestures,
    "face": analyse_face,
    "voice": analyse_voice,
    "combine": analyse_combine,
    "show": show,
    "check": check,
    "check_gestures": check_gestures,
    "script": check_script,
    "pitch": pitch,
    "labels": labels,
    "emphasis": emphasis.main,
    "live": live,
}


if __name__ == "__main__":
    step, *values = sys.argv[1:]
    result = STEPS[step](*values)
    sys.exit(1 if result is False else 0)
