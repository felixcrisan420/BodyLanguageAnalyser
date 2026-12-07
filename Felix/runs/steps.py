import shutil
import sys
from pathlib import Path

import cv2  # before av (imported by arbee_body), otherwise windows hang in WSL

import arbee_body as ab
import make_persona
import pose_check
import project
import record_persona
import show_events
import tune


def talk_path(persona, talk):
    return project.talks_folder(persona, ab.PERSONAS) / talk


def analyse(persona, talk):
    ab.SOURCE = "file"
    ab.VIDEO = str(talk_path(persona, talk))
    ab.PERSONA = persona
    ab.main()


def show(persona, talk):
    show_events.VIDEO = str(talk_path(persona, talk))
    show_events.PERSONA = persona
    show_events.main()


def check(persona, talk):
    pose_check.VIDEO = str(talk_path(persona, talk))
    pose_check.PERSONA = persona
    pose_check.main()


def live(persona):
    ab.SOURCE = "live"
    ab.PERSONA = persona
    ab.main()


def add_talk(persona, source):
    source = Path(source)
    target = project.next_talk(persona, source.suffix, ab.PERSONAS)
    target.parent.mkdir(parents=True, exist_ok=True)
    print(f"Copying {source.name} to {target} ...")
    shutil.copy2(source, target)
    print(f"Added talk {target.stem}")


STEPS = {
    "normal": record_persona.record_normal,
    "scripted": record_persona.record_scripted,
    "persona": make_persona.make,
    "tune": tune.main,
    "talk": record_persona.record_talk,
    "add": add_talk,
    "analyse": analyse,
    "show": show,
    "check": check,
    "live": live,
}


if __name__ == "__main__":
    step, *values = sys.argv[1:]
    result = STEPS[step](*values)
    sys.exit(1 if result is False else 0)
