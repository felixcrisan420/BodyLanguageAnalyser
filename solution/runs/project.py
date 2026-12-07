import os
import shutil
from datetime import date
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
CHECKPOINTS = DATA / "checkpoints"
PERSONAS = DATA / "personas"
RESULTS = DATA / "results"
SETTINGS = DATA / "settings.yaml"
VIDEO_TYPES = [".mp4", ".mov", ".mkv", ".avi"]
LIMITS = ["FAST", "STILL", "STILL_MS", "LEAN_DEG", "PITCH_DEG"]
WINDOW_MS = 1000  # window length of every channel (body, gestures, face, voice), agree it with the group
MODEL = "full"  # pose model when the app has not chosen one: lite, full or heavy
MODELS = ["lite", "full", "heavy"]
CHANNELS = {"gestures": "gesture", "face": "face", "voice": "voice"}  # subfolders of a results folder, body files stay on top
OPENFACE = Path(r"D:\Work\Development\Tools\OpenFace\2.2.0\FeatureExtraction.exe")  # Darius's install, tried last


def read_settings():
    settings = {}
    if SETTINGS.exists():
        with open(SETTINGS, encoding="utf-8") as file:
            settings = yaml.safe_load(file) or {}
    settings["personas"] = settings.get("personas") or {}
    settings["limits"] = settings.get("limits") or {}
    return settings


def write_settings(settings):
    DATA.mkdir(parents=True, exist_ok=True)
    with open(SETTINGS, "w", encoding="utf-8") as file:
        yaml.safe_dump(settings, file, sort_keys=False, allow_unicode=True)


def personas():
    return read_settings()["personas"]


def name_of(persona):
    return personas().get(persona, {}).get("name", persona)


def new_persona(first_name):
    first_name = first_name.strip()
    if not first_name or not first_name[0].isalpha():
        raise ValueError("The first name has to start with a letter.")
    first_name = first_name[0].upper() + first_name[1:]
    letter = first_name[0]
    settings = read_settings()
    used = list(settings["personas"])
    if PERSONAS.exists():
        used += [folder.name for folder in PERSONAS.iterdir() if folder.is_dir()]
    numbers = [int(old[1:]) for old in used if old[0] == letter and old[1:].isdigit()]
    number = max(numbers, default=0) + 1
    persona = f"{letter}{number:02d}"
    settings["personas"][persona] = {
        "name": f"{first_name}{number:02d}",
        "first_name": first_name,
        "created": date.today().isoformat(),
    }
    write_settings(settings)
    talks_folder(persona).mkdir(parents=True, exist_ok=True)
    return persona


def save_video(persona, key, info):
    settings = read_settings()
    entry = settings["personas"].setdefault(persona, {"name": persona})
    entry.setdefault("videos", {})[key] = info
    write_settings(settings)


def video_info(persona, key):
    return personas().get(persona, {}).get("videos", {}).get(key)


def persona_file(persona, name, base=PERSONAS):
    return Path(base) / persona / name


def talks_folder(persona, base=PERSONAS):
    return Path(base) / persona / "talks"


def talks(persona, base=PERSONAS):
    folder = talks_folder(persona, base)
    if not folder.exists():
        return []
    videos = [path for path in folder.iterdir() if path.suffix.lower() in VIDEO_TYPES and ".part" not in path.name]
    return sorted(videos, key=lambda path: (len(path.stem), path.stem))


def next_talk(persona, suffix=".mp4", base=PERSONAS):
    numbers = [int(path.stem[4:]) for path in talks(persona, base) if path.stem[4:].isdigit()]
    return talks_folder(persona, base) / f"talk{max(numbers, default=0) + 1}{suffix.lower()}"


def results_folder(persona, name, base=RESULTS):
    return Path(base) / (persona or "no_persona") / name


def recording_id(persona, name):
    return f"{persona}_{name}" if persona else name


def read_limits():
    return read_settings()["limits"]


def save_limits(values):
    settings = read_settings()
    settings["limits"] = {name: values[name] for name in LIMITS if name in values}
    write_settings(settings)


def save_workers(count):
    settings = read_settings()
    settings["workers"] = int(count)
    write_settings(settings)


def clear_limits():
    settings = read_settings()
    settings["limits"] = {}
    write_settings(settings)


def save_setting(name, value):
    settings = read_settings()
    settings[name] = value
    write_settings(settings)


def model():
    chosen = read_settings().get("model")
    return chosen if chosen in MODELS else MODEL


def channel_folder(persona, name, channel, base=RESULTS):
    return results_folder(persona, name, base) / CHANNELS[channel]


def openface():
    for candidate in [read_settings().get("openface"), os.environ.get("OPENFACE_BIN"), OPENFACE]:
        if candidate and Path(candidate).is_file():
            return Path(candidate)
    found = shutil.which("FeatureExtraction.exe" if os.name == "nt" else "FeatureExtraction")
    return Path(found) if found else None


def has_values(path):
    """True when the body normal values (normal.csv) have at least one number."""
    import csv
    with open(path, newline="") as file:
        return any(row["usual"] for row in csv.DictReader(file))


def has_audio(path):
    import av  # loaded only here, so the app window starts without it
    try:
        with av.open(str(path)) as container:
            return bool(container.streams.audio)
    except (OSError, av.error.FFmpegError):
        return False
