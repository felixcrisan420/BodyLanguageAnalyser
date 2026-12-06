"""Desktop workflow for OpenFace speaker calibration and talk analysis."""

import csv
from pathlib import Path
import os
from queue import Empty, Queue
import re
import subprocess
import sys
import threading
import tkinter as tk
from tkinter import filedialog, messagebox, ttk
import webbrowser


ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"
LOCAL_OPENFACE = Path(r"D:\Work\Development\Tools\OpenFace\2.2.0\FeatureExtraction.exe")


class FaceApp:
    def __init__(self, window):
        self.window = window
        self.window.title("Body Language Analyser · Face")
        self.window.minsize(630, 400)
        self.persona = tk.StringVar(value="D01")
        self.talk = tk.StringVar(value="talk1")
        self.executable = tk.StringVar(value=os.environ.get("OPENFACE_BIN", ""))
        if not self.executable.get() and LOCAL_OPENFACE.is_file():
            self.executable.set(str(LOCAL_OPENFACE))

        self.messages = Queue()
        self.buttons = []
        self.running = False

        panel = ttk.Frame(window, padding=16)
        panel.grid(sticky="nsew")
        window.columnconfigure(0, weight=1)
        window.rowconfigure(0, weight=1)
        panel.columnconfigure(1, weight=1)
        panel.rowconfigure(6, weight=1)

        ttk.Label(panel, text="OpenFace executable").grid(row=0, column=0, sticky="w")
        ttk.Entry(panel, textvariable=self.executable).grid(row=0, column=1, sticky="ew", padx=8)
        self.button(panel, "Browse…", self.choose_executable).grid(row=0, column=2, sticky="ew")

        for row, label, variable in [(1, "Persona ID", self.persona), (3, "Talk ID", self.talk)]:
            ttk.Label(panel, text=label).grid(row=row, column=0, sticky="w", pady=(12, 4))
            ttk.Entry(panel, textvariable=variable).grid(row=row, column=1, sticky="ew", padx=8, pady=(12, 4))

        persona_actions = ttk.Frame(panel)
        persona_actions.grid(row=2, column=0, columnspan=3, sticky="w")
        self.button(persona_actions, "Make persona from normal video…", self.make_persona).pack(side="left")
        self.button(persona_actions, "Analyse scripted video…", self.analyse_scripted).pack(side="left", padx=8)

        talk_actions = ttk.Frame(panel)
        talk_actions.grid(row=4, column=0, columnspan=3, sticky="w")
        self.button(talk_actions, "Analyse talk…", self.analyse_talk).pack(side="left")
        self.button(talk_actions, "Review events", self.review_events).pack(side="left", padx=(8, 0))
        self.button(talk_actions, "Open overlay", self.open_overlay).pack(side="left", padx=8)
        self.button(talk_actions, "Open results", self.open_results).pack(side="left")

        self.status = tk.StringVar(value="Use the same persona and talk IDs as the body component.")
        ttk.Label(panel, textvariable=self.status).grid(row=5, column=0, columnspan=3, sticky="w", pady=(12, 4))
        self.log = tk.Text(panel, height=10, wrap="word", state="disabled")
        self.log.grid(row=6, column=0, columnspan=3, sticky="nsew")
        window.protocol("WM_DELETE_WINDOW", self.close)

    def button(self, parent, label, command):
        button = ttk.Button(parent, text=label, command=lambda: self.perform(command))
        self.buttons.append(button)
        return button

    def perform(self, command):
        try:
            command()
        except (OSError, ValueError) as error:
            messagebox.showerror("Face analysis", str(error), parent=self.window)

    def choose_executable(self):
        path = filedialog.askopenfilename(parent=self.window, title="Choose FeatureExtraction")
        if path:
            self.executable.set(path)

    def ids(self, needs_talk=True):
        persona = self.persona.get().strip().upper()
        talk = self.talk.get().strip()
        if not re.fullmatch(r"[A-Z][0-9]{2,}", persona):
            raise ValueError("Use a persona ID such as D01.")
        if needs_talk and (not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]*", talk)
                           or talk.lower() in {"normal", "scripted"}):
            raise ValueError("Use a talk ID such as talk1. Normal and scripted are reserved.")
        return persona, talk

    def analyse_command(self, video, result, recording_id):
        command = [sys.executable, str(ROOT / "face_tracking.py"), "--video", video,
                   "--output", str(result), "--recording-id", recording_id, "--tracked-video"]
        if self.executable.get().strip():
            command.extend(("--openface", self.executable.get().strip()))
        return command

    def choose_video(self, title):
        return filedialog.askopenfilename(parent=self.window, title=title, filetypes=[
            ("Video recordings", "*.mp4 *.mov *.mkv *.avi *.wmv *.m4v"), ("All files", "*"),
        ])

    def make_persona(self):
        persona, _ = self.ids(False)
        directory = DATA / "personas" / persona
        baseline = directory / "normal.json"
        if baseline.exists():
            raise ValueError(f"{persona} already has normal values. Use a new persona ID for another calibration.")
        result = directory / "normal"
        video = None if (result / "face_windows.csv").is_file() else self.choose_video("Choose normal speaking video")
        if not video and not (result / "face_windows.csv").is_file():
            return
        commands = [self.analyse_command(video, result, f"{persona}_normal")] if video else []
        commands.append([sys.executable, str(ROOT / "review.py"), "baseline",
                         str(result / "face_windows.csv"), str(baseline)])
        self.start("Making persona", commands)

    def analyse_scripted(self):
        persona, _ = self.ids(False)
        self.analyse(persona, "scripted")

    def analyse_talk(self):
        self.analyse(*self.ids())

    def analyse(self, persona, talk):
        baseline = DATA / "personas" / persona / "normal.json"
        if not baseline.is_file():
            raise ValueError(f"Make persona {persona} from a normal video first.")
        result = DATA / "results" / persona / talk
        events = result / "face_events.csv"
        if events.exists():
            raise ValueError(f"{persona}_{talk} already has results. Choose a new talk ID for another run.")
        existing_windows = (result / "face_windows.csv").is_file()
        video = None if existing_windows else self.choose_video(f"Choose the recording for {persona}_{talk}")
        if not video and not existing_windows:
            return
        commands = [self.analyse_command(video, result, f"{persona}_{talk}")] if video else []
        commands.append([sys.executable, str(ROOT / "review.py"), "events",
                         str(result / "face_windows.csv"), str(baseline), str(events)])
        self.start(f"Analysing {persona}_{talk}", commands)

    def selected_result(self):
        persona, talk = self.ids(False)
        if talk == "scripted":
            return DATA / "results" / persona / talk
        self.ids()
        return DATA / "results" / persona / talk

    def open(self, path):
        if not path.exists():
            raise ValueError(f"Results are not available yet: {path.name}")
        if sys.platform == "win32":
            os.startfile(path)
        else:
            webbrowser.open(path.resolve().as_uri())

    def review_events(self):
        path = self.selected_result() / "face_events.csv"
        if not path.is_file():
            raise ValueError("Analyse the selected recording before reviewing events.")
        with path.open(encoding="utf-8", newline="") as stream:
            events = list(csv.DictReader(stream))

        review = tk.Toplevel(self.window)
        review.title(f"Face events · {path.parent.name}")
        review.minsize(630, 260)
        review.columnconfigure(0, weight=1)
        review.rowconfigure(0, weight=1)
        columns = ("start", "end", "description", "direction")
        table = ttk.Treeview(review, columns=columns, show="headings")
        for column, title, width in zip(columns, ("Start (s)", "End (s)", "Observation", "Direction"),
                                        (85, 85, 320, 100)):
            table.heading(column, text=title)
            table.column(column, width=width, stretch=column == "description")
        for event in events:
            table.insert("", "end", values=(f'{int(event["start_ms"]) / 1000:g}',
                                           f'{int(event["end_ms"]) / 1000:g}',
                                           event["message"], event["side"]))
        table.grid(row=0, column=0, sticky="nsew")
        scrollbar = ttk.Scrollbar(review, orient="vertical", command=table.yview)
        scrollbar.grid(row=0, column=1, sticky="ns")
        table.configure(yscrollcommand=scrollbar.set)
        ttk.Label(review, text=f"Review events: {len(events)}").grid(row=1, column=0, sticky="w", padx=8, pady=4)

    def open_overlay(self):
        self.open(self.selected_result() / "openface.avi")

    def open_results(self):
        self.open(self.selected_result())

    def start(self, label, commands):
        self.running = True
        self.status.set(label)
        for button in self.buttons:
            button.configure(state="disabled")
        self.append_log(f"{label}\n")
        threading.Thread(target=self.run, args=(commands,), daemon=True).start()
        self.window.after(100, self.poll)

    def run(self, commands):
        try:
            for command in commands:
                options = {"creationflags": subprocess.CREATE_NO_WINDOW} if sys.platform == "win32" else {}
                with subprocess.Popen(command, cwd=ROOT, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                      text=True, errors="replace", **options) as process:
                    for line in process.stdout:
                        self.messages.put(("log", line))
                    if process.wait():
                        raise RuntimeError("The step stopped. See the output above.")
        except (OSError, RuntimeError) as error:
            self.messages.put(("done", str(error)))
        else:
            self.messages.put(("done", "Done"))

    def append_log(self, line):
        self.log.configure(state="normal")
        self.log.insert("end", line)
        self.log.see("end")
        self.log.configure(state="disabled")

    def poll(self):
        while True:
            try:
                kind, value = self.messages.get_nowait()
            except Empty:
                break
            if kind == "log":
                self.append_log(value)
            else:
                self.running = False
                self.status.set(value)
                for button in self.buttons:
                    button.configure(state="normal")
        if self.running:
            self.window.after(100, self.poll)

    def close(self):
        if self.running:
            messagebox.showinfo("Face analysis", "Wait for the current step to finish before closing.",
                                parent=self.window)
        else:
            self.window.destroy()


if __name__ == "__main__":
    root = tk.Tk()
    FaceApp(root)
    root.mainloop()
