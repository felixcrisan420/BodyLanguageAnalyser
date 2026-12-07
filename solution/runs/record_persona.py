import csv
import math
import os
import time
from datetime import datetime
from fractions import Fraction
from pathlib import Path

import cv2  # before av (imported by arbee_body), otherwise windows hang in WSL
import av
import mediapipe as mp
import numpy as np
import sounddevice as sd

import arbee_body as ab
import project

PERSONA = "F01"  # who to record (create new personas in the app: python runs/app.py)
PARTS = ["normal", "scripted"]  # what to record when this file is run on its own
CAMERA = 0
NORMAL_S = 90  # length of the normal video in seconds
TOPIC_S = 30  # the normal video changes topic every this many seconds
GAP_S = 10  # seconds to get ready before each step, not used for tuning
SHOW_S = 5  # seconds the instruction stays big when a step starts
FLASH_S = 1.5  # seconds the screen edge flashes red when something changes
CHECK_EVERY = 5  # check which joints are in view every this many frames
MIRROR = True  # show the preview like a mirror (the saved video is not mirrored)
FULLSCREEN = True
PREVIEW = 1280  # width the preview is drawn at, the window stretches it to the screen
TITLE = "BLA recording"
SOUND = True  # also record the microphone into the video (False = video only)
MICROPHONE = None  # None = the Windows default microphone, or a device number from: python -m sounddevice
SAMPLE_RATE = 48000
FRAME_SAMPLES = 1024  # samples per AAC sound frame
SILENT = 0.001  # loudest sample below this (-60 dBFS) = the microphone gave only silence
SOUND_DELAY_MS = 0  # moves the sound later, if a clap test shows the clap is heard before it is seen

TOPICS = [
    "Talk about your day",
    "Explain your project to a friend",
    "Describe your favourite place",
]

STEPS = [
    ("none", 10, "Talk normally, as in a presentation"),
    ("fast_hand", 5, "Wave one hand fast"),
    ("none", 8, "Talk normally"),
    ("still_hands", 6, "Keep both hands completely still"),
    ("none", 8, "Talk normally"),
    ("lean_left", 5, "Lean to your left and stay there"),
    ("lean_right", 5, "Lean to your right and stay there"),
    ("lean_forward", 5, "Lean towards the camera and stay there"),
    ("lean_back", 5, "Lean away from the camera and stay there"),
    ("none", 8, "Stand upright and talk normally"),
    ("fast_hand", 5, "Make fast gestures with both hands"),
    ("not_tracked", 5, "Hide your right hand behind your back"),
    ("turn_head_left", 5, "Turn your head to your left and keep talking"),  # face steps
    ("turn_head_right", 5, "Turn your head to your right and keep talking"),
    ("look_down", 5, "Look down at the floor and keep talking"),
    ("tilt_head", 5, "Tilt your head towards one shoulder and keep talking"),
    ("raise_eyebrows", 5, "Raise your eyebrows a few times while talking"),
    ("cover_face", 5, "Cover your face with both hands"),
    ("higher_pitch", 5, "Keep talking with a higher voice"),  # voice steps
    ("lower_pitch", 5, "Keep talking with a lower, deeper voice"),
    ("louder", 5, "Talk louder, as if to the back of a big room"),
    ("quieter", 5, "Talk quietly (do not whisper)"),
    ("silence", 5, "Stop talking and stay silent"),
    ("none", 8, "Talk normally"),
]

FONT = cv2.FONT_HERSHEY_DUPLEX
WHITE = (255, 255, 255)
GREY = (170, 170, 170)
GREEN = (100, 220, 100)
YELLOW = (0, 210, 255)
RED = (70, 70, 235)
DARK = (30, 30, 30)
CHECKS = [
    ("Shoulders", ["left_shoulder", "right_shoulder"], 0.9),
    ("Wrists", ["left_wrist", "right_wrist"], 0.8),
    ("Hips", ["left_hip", "right_hip"], 0.8),
]
BUTTONS = {"proceed": (340, 560, 620, 630), "again": (660, 560, 940, 630)}
clicked = []


def on_click(event, x, y, flags, param):
    if event == cv2.EVENT_LBUTTONDOWN:
        clicked.append((x, y))


def open_window():
    cv2.namedWindow(TITLE, cv2.WINDOW_NORMAL)
    if FULLSCREEN:
        cv2.setWindowProperty(TITLE, cv2.WND_PROP_FULLSCREEN, cv2.WINDOW_FULLSCREEN)
    cv2.setMouseCallback(TITLE, on_click)


def preview(frame):
    scale = PREVIEW / frame.shape[1]
    image = cv2.resize(cv2.cvtColor(frame, cv2.COLOR_RGB2BGR), None, fx=scale, fy=scale)
    return cv2.flip(image, 1) if MIRROR else image


def shade(image, top, bottom, amount=0.35):
    image[top:bottom] = (image[top:bottom] * amount).astype(np.uint8)


def write(image, words, x, y, size, color, thick=2, center=False, shadow=False):
    if center:
        x = (image.shape[1] - cv2.getTextSize(words, FONT, size, thick)[0][0]) // 2
    if shadow:
        cv2.putText(image, words, (x + 4, y + 4), FONT, size, (0, 0, 0), thick, cv2.LINE_AA)
    cv2.putText(image, words, (x, y), FONT, size, color, thick, cv2.LINE_AA)


def wrap(words, width, size, thick):
    lines = []
    line = ""
    for word in words.split():
        test = (line + " " + word).strip()
        if line and cv2.getTextSize(test, FONT, size, thick)[0][0] > width:
            lines.append(line)
            line = word
        else:
            line = test
    return lines + [line] if line else lines


def big_text(image, words, color, middle):
    size, thick = 2.0, 4
    lines = wrap(words, image.shape[1] - 200, size, thick)
    step = cv2.getTextSize("Ag", FONT, size, thick)[0][1] + 30
    top = middle - len(lines) * step // 2 - 25
    bottom = top + len(lines) * step + 40
    shade(image[:, 60:-60], top, bottom)
    for i, line in enumerate(lines):
        write(image, line, 0, top + 20 + (i + 1) * step - 10, size, color, thick, center=True)


def flash(image, since):
    if since < FLASH_S and int(since * 6) % 2 == 0:
        cv2.rectangle(image, (0, 0), (image.shape[1] - 1, image.shape[0] - 1), RED, 24)


def pressed():
    key = cv2.waitKey(1) & 0xFF
    closed = cv2.getWindowProperty(TITLE, cv2.WND_PROP_VISIBLE) < 1
    return key, closed


def in_view(landmarker, frame, ms, clock):
    small = cv2.resize(frame, (640, round(640 * frame.shape[0] / frame.shape[1])))
    clock["last"] = max(round(ms), clock["last"] + 1)
    result = landmarker.detect_for_video(mp.Image(image_format=mp.ImageFormat.SRGB, data=small), clock["last"])
    row, _ = ab.read_landmarks(result, small.shape[1], small.shape[0])
    names = list(ab.JOINTS)
    return [all(not np.isnan(row[names.index(joint)]).any() for joint in joints) for label, joints, limit in CHECKS]


def wait_for_start(frames, title, landmarker, clock):
    seen = [False] * len(CHECKS)
    clicked.clear()
    for count, (ms, frame) in enumerate(frames):
        if count % 3 == 0:
            seen = in_view(landmarker, frame, ms, clock)
        image = preview(frame)
        height = image.shape[0]
        shade(image, 0, 200)
        write(image, title, 30, 55, 1.4, WHITE, 2)
        write(image, "Stand where you will talk: shoulders, wrists and hips in view", 30, 100, 0.75, GREY, 1)
        x = 30
        for (label, joints, limit), ok in zip(CHECKS, seen):
            cv2.circle(image, (x + 12, 155), 12, GREEN if ok else RED, -1, cv2.LINE_AA)
            write(image, label, x + 34, 165, 0.8, WHITE, 1)
            x += 200
        shade(image, height - 70, height)
        write(image, "SPACE or click = start        Q = cancel", 0, height - 25, 0.9, WHITE, 1, center=True)
        cv2.imshow(TITLE, image)
        key, closed = pressed()
        if key == ord(" ") or clicked:
            return True
        if key == ord("q") or closed:
            return False
    return False


def make_plan(steps):
    plan = []
    second = 0
    for event, length, text in steps:
        plan.append((second, second + GAP_S, None, text))
        second += GAP_S
        plan.append((second, second + length, event, text))
        second += length
    return plan


def draw(frame, plan, index, second, label, topics):
    image = preview(frame)
    width, height = image.shape[1], image.shape[0]
    start, end, event, text = plan[index]
    left = end - second
    since = second - start
    blink = int(second * 4) % 2 == 0
    shade(image, 0, 130)
    if event is None:
        write(image, f"Get ready   {label}", 30, 45, 0.8, YELLOW, 1)
        write(image, "Next step", 30, 100, 1.3, WHITE, 2)
        big_text(image, TOPICS[0] if topics else text, WHITE, height // 2 + 60)
        color = RED if left <= 3 and blink else YELLOW
        write(image, str(math.ceil(left)), 0, height - 110, 3.5, color, 8, center=True, shadow=True)
    else:
        write(image, label, 30, 45, 0.8, GREY, 1)
        write(image, text, 30, 100, 1.3, GREEN, 2)
        if left < 1e6:
            seconds = f"{math.ceil(left)} s"
            size = cv2.getTextSize(seconds, FONT, 1.6, 3)[0][0]
            write(image, seconds, width - size - 30, 95, 1.6, GREEN, 3)
        if topics:
            number = int(since // TOPIC_S)
            into = since - number * TOPIC_S
            more = (number + 1) * TOPIC_S < end - start
            if into >= TOPIC_S - 3 and more:
                big_text(image, "Next: " + TOPICS[(number + 1) % len(TOPICS)], YELLOW, height - 170)
            elif into < (SHOW_S if number == 0 else 2):
                big_text(image, TOPICS[number % len(TOPICS)], GREEN, height - 170)
                flash(image, into)
            else:
                write(image, TOPICS[number % len(TOPICS)], 0, height - 75, 0.9, WHITE, 1, center=True)
        elif since < SHOW_S:
            big_text(image, text, GREEN, height - 170)
            flash(image, since)
    if left < 1e6:
        done = int(width * (second - start) / max(end - start, 1e-9))
        cv2.rectangle(image, (0, 126), (done, 132), YELLOW if event is None else GREEN, -1)
        total = int(width * second / plan[-1][1])
        cv2.rectangle(image, (0, height - 6), (total, height), WHITE, -1)

    shade(image, height - 60, height - 6)
    cv2.circle(image, (40, height - 33), 10, RED, -1, cv2.LINE_AA)
    write(image, f"REC {int(second // 60):02d}:{int(second % 60):02d}", 60, height - 23, 0.8, WHITE, 1)
    write(image, "Q = stop", width - 150, height - 23, 0.8, GREY, 1)
    return image


def start_microphone():
    if not SOUND:
        return None
    sound = {"blocks": [], "start": None, "lost": False}

    def keep(block, count, timing, status):
        if sound["start"] is None:  # when the first sample was heard, on the clock of the camera frames
            sound["start"] = time.perf_counter() - count / SAMPLE_RATE - sound["stream"].latency
        sound["lost"] = sound["lost"] or bool(status.input_overflow)
        sound["blocks"].append(block[:, 0].copy())

    try:
        sound["stream"] = sd.InputStream(samplerate=SAMPLE_RATE, channels=1, dtype="float32", device=MICROPHONE,
                                         latency="low", callback=keep)
        sound["stream"].start()
    except (sd.PortAudioError, ValueError) as error:
        print(f"Warning: no sound, the microphone could not be opened ({error})")
        return None
    return sound


def stop_microphone(sound):
    sound["stream"].stop()
    sound["stream"].close()
    samples = np.concatenate(sound["blocks"]) if sound["blocks"] else np.zeros(0, np.float32)
    return {"samples": samples, "start": sound["start"], "lost": sound["lost"],
            "peak": float(np.abs(samples).max()) if samples.size else 0.0}


def sound_frame(samples, start, offset):
    chunk = np.ascontiguousarray(samples[start:start + FRAME_SAMPLES], dtype=np.float32)
    frame = av.AudioFrame.from_ndarray(chunk.reshape(1, -1), format="fltp", layout="mono")
    frame.sample_rate = SAMPLE_RATE
    frame.pts = offset + start
    frame.time_base = Fraction(1, SAMPLE_RATE)
    return frame


def add_sound(path, samples, start_ms):
    """Copies the video into a new file with the sound as a second track, starting at start_ms on the video's clock."""
    temp = path.with_name(path.stem + ".sound" + path.suffix)
    offset = round(start_ms / 1000 * SAMPLE_RATE)  # the first sample, counted in samples on the video's clock
    starts = list(range(0, len(samples), FRAME_SAMPLES))
    index = 0
    with av.open(str(path)) as source, av.open(str(temp), "w") as target:
        video = source.streams.video[0]
        video_out = target.add_stream_from_template(video)
        audio_out = target.add_stream("aac", rate=SAMPLE_RATE, layout="mono")
        for packet in source.demux(video):
            if packet.dts is None:
                continue
            while index < len(starts) and (offset + starts[index]) / SAMPLE_RATE <= packet.dts * packet.time_base:
                for sound_packet in audio_out.encode(sound_frame(samples, starts[index], offset)):
                    target.mux(sound_packet)  # sound and picture stay in time order in the file
                index += 1
            packet.stream = video_out
            target.mux(packet)
        for start in starts[index:]:
            for sound_packet in audio_out.encode(sound_frame(samples, start, offset)):
                target.mux(sound_packet)
        for sound_packet in audio_out.encode():
            target.mux(sound_packet)
    os.replace(temp, path)


def record(frames, part, steps, landmarker, clock, keep_on_stop, topics):
    plan = make_plan(steps)
    total = plan[-1][1]
    recorder = None
    first = None
    last = -1
    stopped = False
    samples = []
    count = 0
    size = (0, 0)
    latest = None
    microphone = None
    for ms, frame in frames:
        if first is None:
            first = ms
            first_clock = time.perf_counter()  # the same moment on the microphone's clock
            size = (frame.shape[1], frame.shape[0])
            recorder = ab.start_recording(str(part), frame.shape[1], frame.shape[0])
            microphone = start_microphone()
        second = (ms - first) / 1000
        if second >= total:
            break
        last = max(round(ms), last + 1)
        ab.save_frame(recorder, frame, last)
        count += 1
        if count % CHECK_EVERY == 0:
            samples.append((second, in_view(landmarker, frame, ms, clock)))

        index = next(i for i, phase in enumerate(plan) if second < phase[1])
        label = f"Step {index // 2 + 1} of {len(steps)}" if len(steps) > 1 else part.stem.split(".")[0].capitalize()
        latest = frame
        cv2.imshow(TITLE, draw(frame, plan, index, second, label, topics))
        key, closed = pressed()
        if key == ord("q") or closed:
            stopped = True
            break
    if recorder is not None:
        ab.stop_recording(recorder)
    sound = stop_microphone(microphone) if microphone else None
    if first is None or (stopped and not keep_on_stop):
        part.unlink(missing_ok=True)
        return None
    if sound is not None and sound["samples"].size:
        print("Adding the sound to the video ...")
        add_sound(part, sound["samples"], first + (sound["start"] - first_clock) * 1000 + SOUND_DELAY_MS)
    seconds = (last - round(first)) / 1000
    timeline = []
    for start, end, event, text in plan:
        if event is not None:
            timeline.append((event, (round(first) + start * 1000) / 1000, (round(first) + end * 1000) / 1000))
    return {"plan": plan, "timeline": timeline, "samples": samples, "frames": count,
            "seconds": seconds, "size": size, "image": preview(latest), "sound": sound}


def summary(path, result):
    width, height = result["size"]
    seconds = max(result["seconds"], 1e-9)
    info = {
        "file": path.relative_to(project.ROOT).as_posix() if path.is_relative_to(project.ROOT) else str(path),
        "recorded": datetime.now().strftime("%Y-%m-%d %H:%M"),
        "size": f"{width}x{height}",
        "fps": round(result["frames"] / seconds, 1),
        "seconds": round(seconds, 1),
    }
    sound = result["sound"]
    info["sound"] = bool(sound and sound["peak"] >= SILENT)
    warnings = []
    if SOUND and sound is None:
        warnings.append("No sound: the microphone could not be opened (see the Output)")
    elif sound and sound["peak"] < SILENT:
        warnings.append("The sound is silent: allow desktop apps to use the microphone "
                        "(Windows Settings > Privacy & security > Microphone)")
    if sound and sound["lost"]:
        warnings.append("Some sound was lost while recording (the computer was too busy)")
    if info["fps"] < 25:
        warnings.append(f"Only {info['fps']:.0f} fps: add light, the camera slows down in the dark")
    if width < 1920:
        warnings.append(f"The camera gave only {width}x{height}")
    samples = result["samples"]
    for i, (label, joints, limit) in enumerate(CHECKS):
        share = sum(seen[i] for second, seen in samples) / max(len(samples), 1)
        info[label.lower()] = round(share, 2)
        if share < limit:
            note = ", so lean cannot be measured then" if label == "Hips" else ""
            warnings.append(f"{label} in view only {share:.0%} of the time{note}")
    for start, end, event, text in result["plan"]:
        if event and event.startswith("lean"):
            during = [seen[2] for second, seen in samples if start <= second < end]
            share = sum(during) / max(len(during), 1)
            if share < 0.7:
                warnings.append(f"Hips out of view during '{text}' (in view {share:.0%})")
    info["warnings"] = warnings
    return info


def review(image, info, warnings):
    clicked.clear()
    while True:
        view = image.copy()
        shade(view, 0, view.shape[0], 0.25)
        write(view, "Check the recording", 0, 90, 1.6, WHITE, 3, center=True)
        minutes, seconds = divmod(int(info["seconds"]), 60)
        write(view, f"Length {minutes}:{seconds:02d}     {info['size']}     {info['fps']:.0f} fps     "
                    f"sound: {'yes' if info['sound'] else 'no'}",
              0, 150, 0.9, GREY, 1, center=True)
        write(view, f"In view:  shoulders {info['shoulders']:.0%}    wrists {info['wrists']:.0%}    "
                    f"hips {info['hips']:.0%}", 0, 190, 0.9, GREY, 1, center=True)
        y = 260
        if warnings:
            write(view, f"{len(warnings)} warning(s)", 0, y, 1.0, YELLOW, 2, center=True)
            for warning in warnings[:7]:
                y += 40
                write(view, warning, 0, y, 0.75, YELLOW, 1, center=True)
        else:
            write(view, "No problems found", 0, y, 1.0, GREEN, 2, center=True)
        for key, (x1, y1, x2, y2) in BUTTONS.items():
            color = GREEN if key == "proceed" else GREY
            cv2.rectangle(view, (x1, y1), (x2, y2), color, -1)
            words = "Proceed (Enter)" if key == "proceed" else "Start over (R)"
            size = cv2.getTextSize(words, FONT, 0.9, 2)[0]
            write(view, words, x1 + (x2 - x1 - size[0]) // 2, y1 + (y2 - y1 + size[1]) // 2, 0.9, DARK, 2)
        cv2.imshow(TITLE, view)
        key, closed = pressed()
        if key in (13, ord("p")):
            return "proceed"
        if key == ord("r"):
            return "again"
        if key == ord("q") or closed:
            return "cancel"
        for x, y in clicked:
            for name, (x1, y1, x2, y2) in BUTTONS.items():
                if x1 <= x <= x2 and y1 <= y <= y2:
                    return name
        clicked.clear()


def session(path, steps, title, key, persona, keep_on_stop=False, topics=False):
    path = Path(path)
    if path.exists():
        print(f"{path} already exists. Delete it first to record it again.")
        return None
    path.parent.mkdir(parents=True, exist_ok=True)
    part = path.with_name(path.stem + ".part" + path.suffix)
    part.unlink(missing_ok=True)
    ab.WIDTH = 10000
    ab.HEIGHT = 10000
    options = ab.PoseLandmarkerOptions(
        base_options=ab.BaseOptions(model_asset_path=str(Path(ab.CHECKPOINTS) / "pose_landmarker_lite.task")),
        running_mode=ab.VisionRunningMode.VIDEO,
        num_poses=1,
    )
    frames = ab.read_camera(CAMERA)
    open_window()
    try:
        with ab.PoseLandmarker.create_from_options(options) as landmarker:
            clock = {"last": -1}
            while True:
                if not wait_for_start(frames, title, landmarker, clock):
                    print("Cancelled, nothing recorded.")
                    return None
                result = record(frames, part, steps, landmarker, clock, keep_on_stop, topics)
                if result is None:
                    print("Stopped, the recording was thrown away. Press SPACE to start again or Q to cancel.")
                    continue
                info = summary(path, result)
                for warning in info["warnings"]:
                    print(f"Warning: {warning}")
                choice = review(result["image"], info, info["warnings"])
                if choice == "proceed":
                    os.replace(part, path)
                    project.save_video(persona, key, info)
                    print(f"Video saved: {path} ({info['seconds']:.0f} s, {info['fps']:.0f} fps)")
                    return result["timeline"]
                part.unlink(missing_ok=True)
                if choice == "cancel":
                    print("Cancelled, the recording was thrown away.")
                    return None
                print("Starting over.")
    finally:
        frames.close()
        cv2.destroyAllWindows()


def write_timeline(path, timeline):
    with open(path, "w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["start_s", "end_s", "event"])
        for event, start, end in timeline:
            writer.writerow([round(start, 3), round(end, 3), event])
    print(f"Timeline saved: {path}")


def record_normal(persona):
    path = project.persona_file(persona, "normal.mp4", ab.PERSONAS)
    print(f"Normal video for {persona}: talk normally for {NORMAL_S} s, the topic changes every {TOPIC_S} s")
    steps = [("none", NORMAL_S, "Talk normally, as in a presentation")]
    title = f"Normal video - {project.name_of(persona)}"
    return session(path, steps, title, "normal", persona, topics=True) is not None


def record_scripted(persona):
    path = project.persona_file(persona, "scripted.mp4", ab.PERSONAS)
    print(f"Scripted video for {persona}: follow the instructions on screen")
    timeline = session(path, STEPS, f"Scripted video - {project.name_of(persona)}", "scripted", persona)
    if timeline is None:
        return False
    write_timeline(project.persona_file(persona, "timeline.csv", ab.PERSONAS), timeline)
    return True


def record_talk(persona):
    path = project.next_talk(persona, base=ab.PERSONAS)
    print(f"Talk {path.stem} for {persona}: press Q when you are done "
          f"({'with sound from the microphone' if SOUND else 'video only, no sound'})")
    steps = [("none", 10 ** 9, "Give your talk - Q = stop and save")]
    title = f"Talk recording - {project.name_of(persona)}"
    return session(path, steps, title, path.stem, persona, keep_on_stop=True) is not None


def main():
    os.chdir(ab.ROOT)
    if PERSONA not in project.personas():
        print(f"{PERSONA} is not in {project.SETTINGS}. Create it in the app: python runs/app.py")
        return
    if "normal" in PARTS and not record_normal(PERSONA):
        return
    if "scripted" in PARTS:
        record_scripted(PERSONA)


if __name__ == "__main__":
    main()
