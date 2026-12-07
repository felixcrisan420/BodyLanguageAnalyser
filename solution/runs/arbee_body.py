import csv
import math
import multiprocessing
import os
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from datetime import datetime
from fractions import Fraction
from pathlib import Path

import cv2  # before av, otherwise the live preview window hangs in WSL
import av
import mediapipe as mp
import numpy as np

import project

ROOT = project.ROOT  # project folder, relative paths below start here

SOURCE = "file"  # file or live
VIDEO = "data/personas/F01/talks/talk1.mp4"
PERSONA = "F01"  # who is in the video, e.g. "F01"; "" = compare with the video itself
PERSONAS = project.PERSONAS  # data/personas
OUTPUT = project.RESULTS  # data/results/<persona>/<video name>/
CHECKPOINTS = project.CHECKPOINTS  # data/checkpoints
CAMERA = 0
WIDTH = 1280  # live: camera size, 10000 x 10000 = the largest it has (yours: 2560x1440)
HEIGHT = 720
FPS = 60  # live: the camera picks its fastest rate up to this (yours: 30)
PREVIEW = 1280  # live: preview window width in pixels
MODEL = project.MODEL  # lite, full or heavy; the app's choice in data/settings.yaml wins (use_saved_model)
DEVICE = "cpu"  # cpu or gpu
HANDS = True  # also track 21 points per hand
WORKERS = 0  # file mode: processes tracking in parallel, 0 = 2/3 of the CPU cores (the app's field overrides it)
PART_S = 10  # file mode: each process gets at least this many seconds of video
WARMUP_S = 2  # file mode: each process starts this much earlier and drops it, so the tracker has settled
RECORD = True  # live: also save the video next to the results
WINDOW_MS = project.WINDOW_MS  # the same for every channel, set in project.py
MIN_VISIBILITY = 0.5
SMOOTH_MS = 150  # smoothing window, about 5 frames at 30 fps
STEP_MS = 500  # ARBEE features: time step for speed, acceleration and jerk (ARBEE: 15 frames)

MIN_VALID = 0.5  # events: a window needs at least this fraction of tracked frames
TRIM_S = 3  # events: ignore the first and last seconds (starting and stopping the recording)
MERGE_MS = 2000  # events: join events of the same kind that are less than this far apart

FAST = 3.0  # not tuned: scripted waving is milder than real gestures, 3.0 marks the strongest bursts
STILL = 0.5
STILL_MS = 3000
LEAN_DEG = 10
PITCH_DEG = 15

BaseOptions = mp.tasks.BaseOptions
PoseLandmarker = mp.tasks.vision.PoseLandmarker
PoseLandmarkerOptions = mp.tasks.vision.PoseLandmarkerOptions
HandLandmarker = mp.tasks.vision.HandLandmarker
HandLandmarkerOptions = mp.tasks.vision.HandLandmarkerOptions
HandConnections = mp.tasks.vision.HandLandmarksConnections.HAND_CONNECTIONS
VisionRunningMode = mp.tasks.vision.RunningMode

JOINTS = {
    "left_shoulder": 11,
    "right_shoulder": 12,
    "left_elbow": 13,
    "right_elbow": 14,
    "left_wrist": 15,
    "right_wrist": 16,
    "left_hip": 23,
    "right_hip": 24,
}

BONES = [
    ("left_shoulder", "right_shoulder"),
    ("left_shoulder", "left_elbow"),
    ("left_elbow", "left_wrist"),
    ("right_shoulder", "right_elbow"),
    ("right_elbow", "right_wrist"),
    ("left_shoulder", "left_hip"),
    ("right_shoulder", "right_hip"),
    ("left_hip", "right_hip"),
]

HAND_POINTS = [
    "wrist",
    "thumb_cmc", "thumb_mcp", "thumb_ip", "thumb_tip",
    "index_mcp", "index_pip", "index_dip", "index_tip",
    "middle_mcp", "middle_pip", "middle_dip", "middle_tip",
    "ring_mcp", "ring_pip", "ring_dip", "ring_tip",
    "pinky_mcp", "pinky_pip", "pinky_dip", "pinky_tip",
]

FEATURES = [
    "left_wrist_speed",
    "right_wrist_speed",
    "left_wrist_accel",
    "right_wrist_accel",
    "torso_lean_deg",
    "torso_pitch_deg",
]

ARBEE = [  # computed like ARBEE (Luo et al., Table 2), left and right averaged
    "arbee_hands_speed",
    "arbee_hands_accel",
    "arbee_hands_jerk",
    "arbee_elbows_speed",
    "arbee_elbows_accel",
    "arbee_elbows_jerk",
    "arbee_shoulders_speed",
    "arbee_shoulders_accel",
    "arbee_shoulders_jerk",
    "arbee_hands_shoulder_dist",
    "arbee_hands_dist",
    "arbee_torso_height",
    "arbee_upper_body_area",
]


def joint(points, name):
    return points[:, list(JOINTS).index(name)]


def read_frames(path, start_ms=None, end_ms=None):
    with av.open(path) as container:
        stream = container.streams.video[0]
        if start_ms:
            container.seek(int(max(start_ms - 1000, 0) / 1000 / stream.time_base), stream=stream)
        for frame in container.decode(stream):
            if frame.time is None:
                continue
            ms = frame.time * 1000
            if start_ms is not None and ms < start_ms:
                continue
            if end_ms is not None and ms >= end_ms:
                break
            # contiguous: for some widths (e.g. 1552) PyAV pads every row, and MediaPipe would read a scrambled picture
            yield ms, np.ascontiguousarray(frame.to_ndarray(format="rgb24"))


def video_span(path):
    with av.open(path) as container:
        stream = container.streams.video[0]
        start = float(stream.start_time * stream.time_base) if stream.start_time is not None else 0.0
        if stream.duration is not None:
            length = float(stream.duration * stream.time_base)
        else:
            length = container.duration / 1_000_000 if container.duration else 0.0
    return start * 1000, (start + length) * 1000


def read_camera(camera):
    capture = cv2.VideoCapture(camera)
    if not capture.isOpened():
        raise RuntimeError(f"Cannot open camera {camera}")
    capture.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
    capture.set(cv2.CAP_PROP_FRAME_WIDTH, WIDTH)
    capture.set(cv2.CAP_PROP_FRAME_HEIGHT, HEIGHT)
    capture.set(cv2.CAP_PROP_FPS, FPS)
    width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
    print(f"Camera size: {width}x{height} at {capture.get(cv2.CAP_PROP_FPS):.0f} fps")
    begin = time.perf_counter()
    try:
        while True:
            ok, frame = capture.read()
            if not ok:
                break
            ms = (time.perf_counter() - begin) * 1000
            yield ms, cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    finally:
        capture.release()
        cv2.destroyAllWindows()


def draw_line(image, start, end, color, thickness):
    if not np.isnan(start).any() and not np.isnan(end).any():
        cv2.line(image, (int(start[0]), int(start[1])), (int(end[0]), int(end[1])), color, thickness)


def draw_dot(image, point, color, radius):
    if not np.isnan(point).any():
        cv2.circle(image, (int(point[0]), int(point[1])), radius, color, -1)


def show_live(frame, row, hand_row):
    title = "BLA live - press q to stop"
    scale = min(1, PREVIEW / frame.shape[1])
    image = cv2.resize(cv2.cvtColor(frame, cv2.COLOR_RGB2BGR), None, fx=scale, fy=scale)
    row = row * scale
    hand_row = hand_row * scale
    names = list(JOINTS)
    for first, second in BONES:
        draw_line(image, row[names.index(first)], row[names.index(second)], (0, 255, 0), 2)
    for point in row:
        draw_dot(image, point, (0, 255, 0), 6)
    for hand in hand_row:
        for bone in HandConnections:
            draw_line(image, hand[bone.start], hand[bone.end], (255, 128, 0), 1)
        for point in hand:
            draw_dot(image, point, (255, 128, 0), 3)
    cv2.imshow(title, image)
    pressed = cv2.waitKey(1) & 0xFF
    closed = cv2.getWindowProperty(title, cv2.WND_PROP_VISIBLE) < 1
    return pressed != ord("q") and not closed


def start_recording(path, width, height, keyframes=None):
    options = {"preset": "veryfast"}
    if keyframes:
        options["g"] = str(keyframes)  # a keyframe every N frames makes jumping in a player fast
    container = av.open(path, "w")
    stream = container.add_stream("libx264", rate=30, options=options)
    stream.width = width
    stream.height = height
    stream.pix_fmt = "yuv420p"
    stream.codec_context.time_base = Fraction(1, 1000)
    return container, stream


def save_frame(recorder, frame, stamp):
    container, stream = recorder
    video_frame = av.VideoFrame.from_ndarray(frame, format="rgb24")
    video_frame.pts = stamp
    video_frame.time_base = Fraction(1, 1000)
    for packet in stream.encode(video_frame):
        container.mux(packet)


def stop_recording(recorder):
    container, stream = recorder
    for packet in stream.encode():
        container.mux(packet)
    container.close()


def read_landmarks(result, width, height):
    row = np.full((len(JOINTS), 2), np.nan)
    world = np.full((len(JOINTS), 3), np.nan)
    if not result.pose_landmarks:
        return row, world
    pose = result.pose_landmarks[0]
    pose_world = result.pose_world_landmarks[0]
    for i, index in enumerate(JOINTS.values()):
        mark = pose[index]
        visible = (mark.visibility or 0) >= MIN_VISIBILITY
        inside = 0 <= mark.x <= 1 and 0 <= mark.y <= 1
        if visible and inside:
            row[i] = [mark.x * width, mark.y * height]
            spot = pose_world[index]
            world[i] = [spot.x, spot.y, spot.z]
    return row, world


def read_hands(result, width, height):
    row = np.full((2, len(HAND_POINTS), 2), np.nan)
    for marks, handedness in zip(result.hand_landmarks, result.handedness):
        label = handedness[0].category_name
        side = 0 if label == "Left" else 1  # checked on a real video: no swap needed
        for i, mark in enumerate(marks):
            if 0 <= mark.x <= 1 and 0 <= mark.y <= 1:
                row[side, i] = [mark.x * width, mark.y * height]
    return row


def worker_count():
    cores = os.cpu_count() or 1
    chosen = project.read_settings().get("workers") or WORKERS or max(1, cores * 2 // 3)
    return max(1, min(int(chosen), cores))


def quiet():
    os.dup2(os.open(os.devnull, os.O_WRONLY), 2)  # workers: MediaPipe's log lines would mix together


def track_part(task):
    video, start_ms, end_ms, keep_ms, settings = task
    globals().update(settings)
    delegate = BaseOptions.Delegate.GPU if DEVICE == "gpu" else BaseOptions.Delegate.CPU
    options = PoseLandmarkerOptions(
        base_options=BaseOptions(model_asset_path=str(Path(CHECKPOINTS) / f"pose_landmarker_{MODEL}.task"),
                                 delegate=delegate),
        running_mode=VisionRunningMode.VIDEO,
        num_poses=1,
    )
    hand_options = HandLandmarkerOptions(
        base_options=BaseOptions(model_asset_path=str(Path(CHECKPOINTS) / "hand_landmarker.task"), delegate=delegate),
        running_mode=VisionRunningMode.VIDEO,
        num_hands=2,
    )
    times, points, world, scores, hands = [], [], [], [], []
    last = -1
    hand_landmarker = HandLandmarker.create_from_options(hand_options) if HANDS else None
    with PoseLandmarker.create_from_options(options) as landmarker:
        for ms, frame in read_frames(video, start_ms, end_ms):
            height, width = frame.shape[:2]
            image = mp.Image(image_format=mp.ImageFormat.SRGB, data=frame)
            last = max(round(ms), last + 1)
            result = landmarker.detect_for_video(image, last)
            row = np.full((len(JOINTS), 2), np.nan)
            world_row = np.full((len(JOINTS), 3), np.nan)
            score = np.zeros(len(JOINTS))
            if result.pose_landmarks:
                for i, index in enumerate(JOINTS.values()):
                    mark = result.pose_landmarks[0][index]
                    if 0 <= mark.x <= 1 and 0 <= mark.y <= 1:
                        spot = result.pose_world_landmarks[0][index]
                        row[i] = [mark.x * width, mark.y * height]
                        world_row[i] = [spot.x, spot.y, spot.z]
                        score[i] = mark.visibility or 0
            hand_row = np.full((2, len(HAND_POINTS), 2), np.nan)
            if HANDS:
                hand_row = read_hands(hand_landmarker.detect_for_video(image, last), width, height)
            times.append(ms)
            points.append(row)
            world.append(world_row)
            scores.append(score)
            hands.append(hand_row)
    if HANDS:
        hand_landmarker.close()
    keep = np.array(times) >= (keep_ms if keep_ms is not None else -np.inf)  # drop the warm-up frames
    return (np.array(times)[keep], np.array(points).reshape(-1, len(JOINTS), 2)[keep],
            np.array(world).reshape(-1, len(JOINTS), 3)[keep], np.array(scores).reshape(-1, len(JOINTS))[keep],
            np.array(hands).reshape(-1, 2, len(HAND_POINTS), 2)[keep])


def track_file():
    first, last = video_span(VIDEO)
    workers = worker_count()
    count = max(1, min(workers, int((last - first) / 1000 // PART_S)))
    edges = [first + (last - first) * i / count for i in range(count + 1)]
    edges[0], edges[-1] = None, None
    settings = {"MODEL": MODEL, "HANDS": HANDS, "DEVICE": DEVICE, "CHECKPOINTS": CHECKPOINTS}
    tasks = []
    for i in range(count):
        start, end = edges[i], edges[i + 1]
        warm = None if start is None else max(first, start - WARMUP_S * 1000)
        tasks.append((VIDEO, warm, end, start, settings))
    if count == 1:
        parts = [track_part(tasks[0])]
    else:
        print(f"Tracking in {count} parts with {count} processes ({os.cpu_count()} CPU cores) ...")
        parts = [None] * count
        with ProcessPoolExecutor(count, mp_context=multiprocessing.get_context("spawn"), initializer=quiet) as pool:
            jobs = {pool.submit(track_part, task): i for i, task in enumerate(tasks)}
            for done, job in enumerate(as_completed(jobs), start=1):
                parts[jobs[job]] = job.result()
                print(f"  part {done}/{count} done")
    return tuple(np.concatenate([part[k] for part in parts]) for k in range(5))


def track_pose(save=None):
    if SOURCE == "file":
        times, points, world, scores, hands = track_file()
        hidden = scores < MIN_VISIBILITY  # the same filter as read_landmarks
        points[hidden] = np.nan
        world[hidden] = np.nan
        return times, points, world, hands

    if DEVICE == "gpu":
        os.environ.setdefault("GALLIUM_DRIVER", "d3d12")
        os.environ.setdefault("MESA_D3D12_DEFAULT_ADAPTER_NAME", "NVIDIA")
        delegate = BaseOptions.Delegate.GPU
    else:
        delegate = BaseOptions.Delegate.CPU

    options = PoseLandmarkerOptions(
        base_options=BaseOptions(
            model_asset_path=str(Path(CHECKPOINTS) / f"pose_landmarker_{MODEL}.task"),
            delegate=delegate,
        ),
        running_mode=VisionRunningMode.VIDEO,
        num_poses=1,
    )
    hand_options = HandLandmarkerOptions(
        base_options=BaseOptions(
            model_asset_path=str(Path(CHECKPOINTS) / "hand_landmarker.task"),
            delegate=delegate,
        ),
        running_mode=VisionRunningMode.VIDEO,
        num_hands=2,
    )

    if SOURCE == "live":
        frames = read_camera(CAMERA)
    else:
        frames = read_frames(VIDEO)

    times = []
    points = []
    world = []
    hands = []
    last = -1
    recorder = None
    hand_landmarker = HandLandmarker.create_from_options(hand_options) if HANDS else None
    with PoseLandmarker.create_from_options(options) as landmarker:
        if SOURCE == "live":
            print("Preview window is open. Press q in the window (or Ctrl+C here) to stop.")
        try:
            for ms, frame in frames:
                height, width = frame.shape[:2]
                mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=frame)
                stamp = max(round(ms), last + 1)
                last = stamp
                if SOURCE == "live" and save:
                    if recorder is None:
                        recorder = start_recording(str(save), width, height)
                    save_frame(recorder, frame, stamp)
                result = landmarker.detect_for_video(mp_image, stamp)
                row, world_row = read_landmarks(result, width, height)
                hand_row = np.full((2, len(HAND_POINTS), 2), np.nan)
                if HANDS:
                    hand_result = hand_landmarker.detect_for_video(mp_image, stamp)
                    hand_row = read_hands(hand_result, width, height)
                times.append(ms)
                points.append(row)
                world.append(world_row)
                hands.append(hand_row)
                if SOURCE == "live" and not show_live(frame, row, hand_row):
                    break
        except KeyboardInterrupt:
            print("Stopped with Ctrl+C, saving what was recorded.")
        frames.close()
    if HANDS:
        hand_landmarker.close()
    if recorder is not None:
        stop_recording(recorder)
        print(f"Video saved: {save}")

    points = np.array(points).reshape(-1, len(JOINTS), 2)
    world = np.array(world).reshape(-1, len(JOINTS), 3)
    hands = np.array(hands).reshape(-1, 2, len(HAND_POINTS), 2)
    return np.array(times), points, world, hands


def normalise_wrists(points):
    left = joint(points, "left_shoulder")
    right = joint(points, "right_shoulder")
    middle = (left + right) / 2
    widths = np.linalg.norm(left - right, axis=1)

    if np.isnan(widths).all():
        scale = np.nan
    else:
        scale = np.nanmedian(widths)

    wrists = {}
    for side in ["left", "right"]:
        wrists[side] = (joint(points, side + "_wrist") - middle) / scale
    return wrists, scale


def find_runs(valid):
    runs = []
    start = None
    for i, ok in enumerate(valid):
        if ok and start is None:
            start = i
        if not ok and start is not None:
            runs.append((start, i))
            start = None
    if start is not None:
        runs.append((start, len(valid)))
    return runs


def smooth(track, frames):
    result = np.full_like(track, np.nan)
    valid = ~np.isnan(track).any(axis=1)
    for start, end in find_runs(valid):
        part = track[start:end]
        for i in range(len(part)):
            reach = min(frames, i, len(part) - 1 - i)
            result[start + i] = part[i - reach:i + reach + 1].mean(axis=0)
    return result


def speed_and_accel(track, times):
    seconds = np.diff(times) / 1000
    velocity = np.diff(track, axis=0) / seconds[:, None]  # each velocity belongs to the middle of its frame gap
    middles = (seconds[1:] + seconds[:-1]) / 2  # time between the middles of two neighbouring gaps
    accel = np.diff(velocity, axis=0) / middles[:, None]

    speed = np.full(len(track), np.nan)
    speed[1:] = np.linalg.norm(velocity, axis=1)
    size = np.full(len(track), np.nan)
    size[2:] = np.linalg.norm(accel, axis=1)
    return speed, size


def torso_lean(points):
    shoulders = (joint(points, "left_shoulder") + joint(points, "right_shoulder")) / 2
    hips = (joint(points, "left_hip") + joint(points, "right_hip")) / 2
    dx = shoulders[:, 0] - hips[:, 0]
    dy = hips[:, 1] - shoulders[:, 1]
    return np.degrees(np.arctan2(dx, dy))


def torso_pitch(world):
    shoulders = (joint(world, "left_shoulder") + joint(world, "right_shoulder")) / 2
    hips = (joint(world, "left_hip") + joint(world, "right_hip")) / 2
    dz = hips[:, 2] - shoulders[:, 2]  # MediaPipe: smaller z = closer to the camera
    dy = hips[:, 1] - shoulders[:, 1]
    return np.degrees(np.arctan2(dz, dy))


def step_change(values, times, frames):
    result = np.full_like(values, np.nan)
    valid = ~np.isnan(values).any(axis=1)
    run = np.full(len(values), -1)
    for number, (start, end) in enumerate(find_runs(valid)):
        run[start:end] = number
    middle = np.arange(frames, len(values) - frames)
    before = middle - frames
    after = middle + frames
    same = (run[before] == run[after]) & (run[before] >= 0)
    middle, before, after = middle[same], before[same], after[same]
    seconds = (times[after] - times[before]) / 1000
    result[middle] = (values[after] - values[before]) / seconds[:, None]
    return result


def both_sides(left, right):
    return np.where(np.isnan(left), right, np.where(np.isnan(right), left, (left + right) / 2))


def arbee_features(times, points, scale):
    columns = {}
    gap = np.median(np.diff(times)) if len(times) > 1 else 1000 / 30
    frames = max(1, int(round(STEP_MS / 2 / gap)))  # frames on each side, centred on the frame
    for group, name in [("hands", "wrist"), ("elbows", "elbow"), ("shoulders", "shoulder")]:
        sizes = {"speed": [], "accel": [], "jerk": []}
        for side in ["left", "right"]:
            velocity = step_change(joint(points, f"{side}_{name}") / scale, times, frames)
            accel = step_change(velocity, times, frames)
            jerk = step_change(accel, times, frames)
            for kind, value in [("speed", velocity), ("accel", accel), ("jerk", jerk)]:
                sizes[kind].append(np.linalg.norm(value, axis=1))
        for kind, (left, right) in sizes.items():
            columns[f"arbee_{group}_{kind}"] = both_sides(left, right)

    def distance(first, second):
        return np.linalg.norm(joint(points, first) - joint(points, second), axis=1) / scale

    columns["arbee_hands_shoulder_dist"] = both_sides(distance("left_wrist", "left_shoulder"),
                                                      distance("right_wrist", "right_shoulder"))
    columns["arbee_hands_dist"] = distance("left_wrist", "right_wrist")
    shoulders = (joint(points, "left_shoulder") + joint(points, "right_shoulder")) / 2
    hips = (joint(points, "left_hip") + joint(points, "right_hip")) / 2
    columns["arbee_torso_height"] = np.linalg.norm(shoulders - hips, axis=1) / scale
    names = [name for name in JOINTS if "hip" not in name]
    upper = np.stack([joint(points, name) for name in names], axis=1)
    seen = ~np.isnan(upper).any(axis=(1, 2))  # bounding box only when all six joints are tracked
    size = upper[seen].max(axis=1) - upper[seen].min(axis=1)
    area = np.full(len(points), np.nan)
    area[seen] = size[:, 0] * size[:, 1] / scale ** 2
    columns["arbee_upper_body_area"] = area
    return columns


def build_frames(times, points, world):
    columns = {"timestamp_ms": times}
    for name in JOINTS:
        columns[name + "_x"] = joint(points, name)[:, 0]
        columns[name + "_y"] = joint(points, name)[:, 1]

    wrists, scale = normalise_wrists(points)
    gap = np.median(np.diff(times)) if len(times) > 1 else 1000 / 30
    frames = int(round(SMOOTH_MS / 2 / gap))  # frames on each side
    for side in ["left", "right"]:
        track = smooth(wrists[side], frames)
        speed, accel = speed_and_accel(track, times)
        columns[side + "_wrist_norm_x"] = track[:, 0]
        columns[side + "_wrist_norm_y"] = track[:, 1]
        columns[side + "_wrist_speed"] = speed
        columns[side + "_wrist_accel"] = accel

    columns["torso_lean_deg"] = torso_lean(points)
    columns["torso_pitch_deg"] = torso_pitch(world)
    columns.update(arbee_features(times, points, scale))
    return columns, scale


def build_windows(columns):
    times = columns["timestamp_ms"]
    windows = []
    if len(times) == 0:
        return windows

    start = math.floor(times[0] / WINDOW_MS) * WINDOW_MS
    while start <= times[-1]:
        end = start + WINDOW_MS
        inside = (times >= start) & (times < end)
        row = {"start_ms": start, "end_ms": end}
        for name in FEATURES + ARBEE:
            values = columns[name][inside]
            good = values[~np.isnan(values)]
            row[name + "_mean"] = good.mean() if len(good) else np.nan
            if name in ARBEE:
                row[name + "_max"] = good.max() if len(good) else np.nan
            row[name + "_valid"] = len(good) / len(values) if len(values) else 0.0
        windows.append(row)
        start = end
    return windows


def usual(windows, name):
    values = [row[name + "_mean"] for row in windows if row[name + "_valid"] >= MIN_VALID]
    return float(np.median(values)) if values else np.nan


def find_events(row, base):
    found = []
    still = True
    for side in ["left", "right"]:
        speed = side + "_wrist_speed"
        accel = side + "_wrist_accel"
        if row[speed + "_valid"] < MIN_VALID:
            found.append(("not_tracked", side, np.nan, np.nan))
            still = False
            continue
        if row[accel + "_valid"] >= MIN_VALID and base[accel] > 0:
            if row[accel + "_mean"] > FAST * base[accel]:
                found.append(("fast_hand", side, row[accel + "_mean"], base[accel]))
        if not row[speed + "_mean"] < STILL * base[speed]:
            still = False
    if still:
        value = (row["left_wrist_speed_mean"] + row["right_wrist_speed_mean"]) / 2
        normal = (base["left_wrist_speed"] + base["right_wrist_speed"]) / 2
        found.append(("still_hands", "both", value, normal))

    for name, low, high, limit in [
        ("torso_lean_deg", "lean_right", "lean_left", LEAN_DEG),
        ("torso_pitch_deg", "lean_back", "lean_forward", PITCH_DEG),
    ]:
        if row[name + "_valid"] < MIN_VALID:
            continue
        change = row[name + "_mean"] - base[name]
        if change > limit:
            found.append((high, "", row[name + "_mean"], base[name]))
        if change < -limit:
            found.append((low, "", row[name + "_mean"], base[name]))
    return found


def clock(ms):
    seconds = int(ms // 1000)
    return f"{seconds // 60:02d}:{seconds % 60:02d}"


def describe(event, word):
    when = f"{clock(event['start_ms'])}-{clock(event['end_ms'])}"
    kind = event["event"]
    value = event["value"]
    normal = event["usual"]
    if kind == "not_tracked":
        return f"{when} {event['side']} hand not tracked, its movement is unknown"
    if kind == "fast_hand":
        return (f"{when} {event['side']} hand accelerated {value / normal:.1f}x more than {word}. "
                "In ARBEE, more hand acceleration went with higher perceived energy (arousal)")
    if kind == "still_hands":
        return (f"{when} both hands much stiller than {word} ({value / normal:.1f}x your {word} speed). "
                "In ARBEE, less hand acceleration went with lower perceived energy (arousal)")
    direction = kind.replace("lean_", "")
    change = abs(value - normal)
    if kind in ["lean_left", "lean_right"]:
        return f"{when} leaned {change:.0f} deg to your {direction} compared with your {word} posture"
    return (f"{when} leaned {change:.0f} deg {direction} compared with your {word} posture "
            "(depth is estimated, check the video)")


def use_saved_limits():
    saved = project.read_limits()
    for name, value in saved.items():
        globals()[name] = value
    if saved:
        print("Event limits from tuning (data/settings.yaml): "
              + ", ".join(f"{name} {value}" for name, value in saved.items()))


def use_saved_model():
    global MODEL
    MODEL = project.read_settings().get("model") or MODEL


def read_persona(persona):
    path = project.persona_file(persona, "normal.csv", PERSONAS)
    with open(path, newline="") as file:
        rows = list(csv.DictReader(file))
    base = {row["feature"]: float(row["usual"]) if row["usual"] else np.nan for row in rows}
    return base, rows[0]["name"], float(rows[0]["fps"]), rows[0].get("model", "")


def merge_events(events):
    merged = []
    last = {}
    for event in sorted(events, key=lambda e: e["start_ms"]):
        key = (event["event"], event["side"])
        before = last.get(key)
        if before and event["start_ms"] - before["end_ms"] < MERGE_MS:
            before["end_ms"] = max(before["end_ms"], event["end_ms"])
            before["values"] += event["values"]
        else:
            merged.append(event)
            last[key] = event
    return merged


def build_events(windows, persona=None):
    base = {name: usual(windows, name) for name in FEATURES}
    word = "usual"
    if persona:
        word = "normal"
        for name, value in persona.items():
            if name in base and not np.isnan(value):
                base[name] = value
    events = []
    running = {}
    first = windows[0]["start_ms"] + TRIM_S * 1000 if windows else 0
    last = windows[-1]["end_ms"] - TRIM_S * 1000 if windows else 0
    for row in windows:
        found = {}
        if first <= row["start_ms"] and row["end_ms"] <= last:
            found = {(kind, side): (value, normal) for kind, side, value, normal in find_events(row, base)}
        for key in list(running):
            if key not in found:
                events.append(running.pop(key))
        for key, (value, normal) in found.items():
            if key in running:
                running[key]["end_ms"] = row["end_ms"]
                running[key]["values"].append(value)
            else:
                running[key] = {"start_ms": row["start_ms"], "end_ms": row["end_ms"], "event": key[0],
                                "side": key[1], "values": [value], "usual": normal}
    events += running.values()
    events = merge_events(events)

    events = [e for e in events if e["event"] != "still_hands" or e["end_ms"] - e["start_ms"] >= STILL_MS]
    events.sort(key=lambda e: (e["start_ms"], e["event"], e["side"]))
    for event in events:
        event["value"] = np.mean(event.pop("values"))
        event["message"] = describe(event, word)
    return events


def cell(value):
    if isinstance(value, (str, int)):
        return value
    if np.isnan(value):
        return ""
    return round(float(value), 4)


def write_frames(path, recording, columns):
    names = list(columns)
    with open(path, "w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["recording_id"] + names)
        for i in range(len(columns["timestamp_ms"])):
            writer.writerow([recording] + [cell(columns[name][i]) for name in names])


def write_windows(path, recording, windows):
    names = ["start_ms", "end_ms"]
    for name in FEATURES:
        names += [name + "_mean", name + "_valid"]
    for name in ARBEE:
        names += [name + "_mean", name + "_max", name + "_valid"]
    with open(path, "w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["recording_id"] + names)
        for row in windows:
            writer.writerow([recording] + [cell(row[name]) for name in names])


def write_events(path, recording, events):
    names = ["start_ms", "end_ms", "event", "side", "value", "usual", "message"]
    with open(path, "w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["recording_id"] + names)
        for event in events:
            writer.writerow([recording] + [cell(event[name]) for name in names])


def write_hands(path, recording, times, hands):
    names = []
    for side in ["left", "right"]:
        for point in HAND_POINTS:
            names += [f"{side}_hand_{point}_x", f"{side}_hand_{point}_y"]
    with open(path, "w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["recording_id", "timestamp_ms"] + names)
        for i in range(len(times)):
            values = [cell(value) for value in hands[i].reshape(-1)]
            writer.writerow([recording, cell(times[i])] + values)


def main():
    os.chdir(ROOT)
    use_saved_limits()
    use_saved_model()
    if SOURCE == "live":
        name = "live_" + datetime.now().strftime("%Y%m%d_%H%M%S")
        print(f"Camera: {CAMERA}, model: {MODEL}, device: {DEVICE}")
    else:
        name = Path(VIDEO).stem
        print(f"Video: {VIDEO}, model: {MODEL}, device: {DEVICE}")

    recording = project.recording_id(PERSONA, name)
    folder = project.results_folder(PERSONA, name, OUTPUT)
    folder.mkdir(parents=True, exist_ok=True)

    begin = time.perf_counter()
    save = folder / f"{recording}.mp4" if SOURCE == "live" and RECORD else None
    times, points, world, hands = track_pose(save)
    took = time.perf_counter() - begin

    columns, scale = build_frames(times, points, world)
    windows = build_windows(columns)
    persona = None
    if PERSONA and project.persona_file(PERSONA, "normal.csv", PERSONAS).exists():
        persona, persona_name, persona_fps, persona_model = read_persona(PERSONA)
        fps = len(times) / max((times[-1] - times[0]) / 1000, 1e-9) if len(times) > 1 else 0
        print(f"Compared with persona {PERSONA} ({persona_name})")
        if abs(fps - persona_fps) > 0.2 * persona_fps:
            print(f"Warning: this video is {fps:.0f} fps, {PERSONA}'s normal video was {persona_fps:.0f} fps. "
                  "Acceleration depends on frame rate, record both with the same camera settings.")
        if persona_model and persona_model != MODEL:
            print(f"Warning: this analysis uses the {MODEL} pose model, {PERSONA}'s normal values were made with "
                  f"{persona_model}. Make the body normal values again with the same model.")
    elif PERSONA:
        print(f"No normal values for {PERSONA} yet (make the persona first), comparing with the video itself")
    events = build_events(windows, persona)
    write_frames(folder / "body_frames.csv", recording, columns)
    write_windows(folder / "body_windows.csv", recording, windows)
    write_events(folder / "body_events.csv", recording, events)
    if HANDS:
        write_hands(folder / "hands_frames.csv", recording, times, hands)

    print(f"Frames: {len(times)} in {took:.1f} s ({len(times) / max(took, 1e-9):.1f} frames/s)")
    print(f"Shoulder width: {scale:.1f} px")
    print(f"Events: {len(events)}")
    for event in events[:10]:
        print("  " + event["message"])
    print(f"Saved in: {folder}")


if __name__ == "__main__":
    main()
