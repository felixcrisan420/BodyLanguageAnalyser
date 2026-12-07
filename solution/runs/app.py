import csv
import os
import queue
import subprocess
import sys
import threading
import time
import tkinter as tk
from pathlib import Path
from tkinter import filedialog, messagebox, simpledialog, ttk

import project

TITLE = "Body Language Analyser"
STEPS_FILE = Path(__file__).resolve().parent / "steps.py"
SKIP = ("W0000", "I0000", "E0000", "INFO:", "WARNING: All log", "WARNING: [", "WARNING: Logging", "[ WARN", "[ INFO")

BG = "#f3f4f7"
CARD = "#ffffff"
TEXT = "#1f2430"
MUTED = "#6b7280"
ACCENT = "#2563eb"
OK = "#16a34a"
TODO = "#9ca3af"
WARN = "#d97706"
LOG_BG = "#111827"
LOG_TEXT = "#e5e7eb"

SETUP = [
    ("normal", "1   Normal video", "90 s talking normally (camera and microphone, so it also gives the normal voice)"),
    ("scripted", "2   Scripted video", "About 6.5 min of body, face and voice steps on screen (Record writes the timeline)"),
]
NORMALS = [  # (channel, file in the persona folder)
    ("Body", "normal.csv"),
    ("Gestures", "gesture_normal.json"),
    ("Face", "face_normal.json"),
    ("Voice", "voice_normal.json"),
]
NORMAL_STEPS = [("normal_all", "Make all"), ("normal_body", "Body"), ("normal_gestures", "Gestures"),
                ("normal_face", "Face"), ("normal_voice", "Voice")]
TALK_COLUMNS = [  # (column, heading, file in the talk's results folder that shows it is done)
    ("body", "Body", "body_events.csv"),
    ("gestures", "Gestures", "gesture/gesture_windows.csv"),
    ("face", "Face", "face/face_windows.csv"),
    ("voice", "Voice", "voice/voice_windows.csv"),
    ("combined", "Combined", "all_events.csv"),
    ("video", "Events video", ""),
    ("pose", "Pose check", "pose_check.csv"),
]
STEP_NAMES = {"all": "Analyse all", "body": "Body", "gestures": "Gestures", "face": "Face", "voice": "Voice",
              "combine": "Combine", "show": "Show events", "check": "Check pose model", "pitch": "Check pitch",
              "check_gestures": "Check gestures", "labels": "Label sheet"}
LOOKS = {"done": ("✓", OK), "todo": ("○", TODO), "old": ("!", WARN), "off": ("–", TODO)}


class App:
    def __init__(self, root):
        self.root = root
        self.process = None
        self.lines = queue.Queue()
        self.started = 0
        self.label = ""
        self.persona = None
        self.ids = []
        self.actions = []
        self.marks = {}
        self.notes = {}
        self.sounds = {}
        root.title(TITLE)
        root.geometry("1360x1000")
        root.minsize(1200, 860)
        root.configure(background=BG)
        root.protocol("WM_DELETE_WINDOW", self.close)
        self.full = False
        root.bind("<F11>", lambda event: self.toggle_full())
        root.bind("<Escape>", lambda event: self.toggle_full(False))
        self.style()
        self.build()
        self.refresh()
        self.polling = root.after(100, self.poll)

    def style(self):
        style = ttk.Style()
        style.theme_use("clam")
        style.configure(".", background=BG, foreground=TEXT, font=("Segoe UI", 10))
        style.configure("Card.TFrame", background=CARD)
        style.configure("Card.TLabel", background=CARD)
        style.configure("Title.TLabel", font=("Segoe UI Semibold", 18))
        style.configure("Sub.TLabel", foreground=MUTED)
        style.configure("Head.TLabel", background=CARD, font=("Segoe UI Semibold", 12))
        style.configure("Step.TLabel", background=CARD, font=("Segoe UI Semibold", 10))
        style.configure("Muted.TLabel", background=CARD, foreground=MUTED)
        style.configure("Mark.TLabel", background=CARD, font=("Segoe UI Symbol", 14))
        style.configure("TButton", padding=(12, 6), background="#e5e7eb", borderwidth=0)
        style.map("TButton", background=[("disabled", "#f3f4f6"), ("active", "#d1d5db")])
        style.configure("Accent.TButton", background=ACCENT, foreground="white")
        style.map("Accent.TButton", background=[("disabled", "#93c5fd"), ("active", "#1d4ed8")])
        style.configure("Treeview", rowheight=28, background=CARD, fieldbackground=CARD, borderwidth=0)
        style.configure("Treeview.Heading", font=("Segoe UI Semibold", 10), background="#eef0f4", borderwidth=0)
        style.map("Treeview", background=[("selected", ACCENT)], foreground=[("selected", "white")])

    def card(self, parent, title, row, column, sticky="nsew", pady=(0, 12)):
        frame = ttk.Frame(parent, style="Card.TFrame", padding=16)
        frame.grid(row=row, column=column, sticky=sticky, pady=pady)
        head = ttk.Frame(frame, style="Card.TFrame")
        head.pack(fill="x", pady=(0, 10))
        label = ttk.Label(head, text=title, style="Head.TLabel")
        label.pack(side="left")
        return frame, head, label

    def button(self, parent, text, command, accent=False, side="left"):
        widget = ttk.Button(parent, text=text, command=command, style="Accent.TButton" if accent else "TButton")
        widget.pack(side=side, padx=(0, 6) if side == "left" else (6, 0))
        self.actions.append(widget)
        return widget

    def button_row(self, parent, title, buttons):
        row = ttk.Frame(parent, style="Card.TFrame")
        row.pack(fill="x", pady=(8, 0))
        ttk.Label(row, text=title, style="Muted.TLabel", width=8).pack(side="left")
        for text, command, accent in buttons:
            self.button(row, text, command, accent=accent)

    def build(self):
        main = ttk.Frame(self.root, padding=20)
        main.pack(fill="both", expand=True)
        main.columnconfigure(1, weight=1)
        main.rowconfigure(3, weight=1)

        top = ttk.Frame(main)
        top.grid(row=0, column=0, columnspan=2, sticky="ew", pady=(0, 12))
        ttk.Label(top, text=TITLE, style="Title.TLabel").pack(side="left")
        ttk.Label(top, text="   Body · Gestures · Face · Voice", style="Sub.TLabel").pack(side="left", pady=(8, 0))
        ttk.Button(top, text="Open data folder", command=lambda: self.open(project.DATA)).pack(side="right")
        ttk.Button(top, text="Refresh", command=self.refresh).pack(side="right", padx=6)
        self.full_button = ttk.Button(top, text="Full screen (F11)", command=self.toggle_full)
        self.full_button.pack(side="right")

        bar = ttk.Frame(main, style="Card.TFrame", padding=(16, 10))
        bar.grid(row=1, column=0, columnspan=2, sticky="ew", pady=(0, 12))
        ttk.Label(bar, text="Pose model", style="Card.TLabel").pack(side="left")
        self.model = tk.StringVar(value=project.model())
        box = ttk.Combobox(bar, textvariable=self.model, values=project.MODELS, state="readonly", width=7)
        box.pack(side="left", padx=(6, 24))
        box.bind("<<ComboboxSelected>>", self.save_model)
        cores = os.cpu_count() or 1
        saved = project.read_settings().get("workers") or max(1, cores * 2 // 3)
        self.workers = tk.StringVar(value=str(min(int(saved), cores)))
        ttk.Label(bar, text="CPU processes", style="Card.TLabel").pack(side="left")
        spin = ttk.Spinbox(bar, from_=1, to=cores, width=4, textvariable=self.workers, command=self.save_workers)
        spin.pack(side="left", padx=6)
        spin.bind("<Return>", self.save_workers)
        spin.bind("<FocusOut>", self.save_workers)
        ttk.Label(bar, text=f"of {cores} cores", style="Muted.TLabel").pack(side="left")
        ttk.Label(bar, text="OpenFace", style="Card.TLabel").pack(side="left", padx=(24, 6))
        self.openface = ttk.Label(bar, style="Muted.TLabel")
        self.openface.pack(side="left")
        ttk.Button(bar, text="Choose...", command=self.choose_openface).pack(side="left", padx=8)

        left = ttk.Frame(main)
        left.grid(row=2, column=0, sticky="nsew", padx=(0, 12))
        frame, head, _ = self.card(left, "Personas", 0, 0)
        self.button(head, "+ New", self.new_persona, accent=True, side="right")
        self.people = tk.Listbox(frame, height=6, width=28, font=("Segoe UI", 11), borderwidth=0,
                                 highlightthickness=0, activestyle="none", selectbackground=ACCENT,
                                 selectforeground="white", background=CARD, foreground=TEXT, exportselection=False)
        self.people.pack(fill="both", expand=True)
        self.people.bind("<<ListboxSelect>>", self.pick)
        ttk.Label(frame, text="ID = first letter + number, e.g. F01", style="Muted.TLabel").pack(anchor="w", pady=(8, 0))

        frame, head, _ = self.card(left, "Body event limits", 1, 0)
        self.limits = ttk.Label(frame, style="Muted.TLabel", wraplength=240, justify="left")
        self.limits.pack(anchor="w", pady=(0, 10))
        row = ttk.Frame(frame, style="Card.TFrame")
        row.pack(fill="x")
        self.button(row, "Tune on all personas", lambda: self.run("tune", label="Tune limits"), accent=True)
        row = ttk.Frame(frame, style="Card.TFrame")
        row.pack(fill="x", pady=(6, 0))
        self.button(row, "Apply tuned", self.apply_limits)
        self.button(row, "Defaults", self.reset_limits)

        frame, head, _ = self.card(left, "Emphasis test", 2, 0, pady=(0, 0))
        self.labels_text = ttk.Label(frame, style="Muted.TLabel", wraplength=240, justify="left")
        self.labels_text.pack(anchor="w", pady=(0, 10))
        row = ttk.Frame(frame, style="Card.TFrame")
        row.pack(fill="x")
        self.button(row, "Run emphasis test", lambda: self.run("emphasis", label="Emphasis test"), accent=True)

        right = ttk.Frame(main)
        right.grid(row=2, column=1, sticky="nsew")
        right.columnconfigure(0, weight=1)
        frame, head, self.setup_title = self.card(right, "Persona setup", 0, 0, sticky="ew")
        self.button(head, "Check videos again", lambda: self.persona_step("check_videos", "Check videos"),
                    side="right")
        for key, title, text in SETUP:
            row = ttk.Frame(frame, style="Card.TFrame")
            row.pack(fill="x", pady=4)
            self.marks[key] = ttk.Label(row, text="○", style="Mark.TLabel", width=2)
            self.marks[key].pack(side="left")
            self.button(row, "Import...", lambda key=key: self.import_video(key), side="right")
            self.button(row, "Record", lambda key=key: self.record(key), side="right")
            words = ttk.Frame(row, style="Card.TFrame")  # after the buttons, so they always keep their size
            words.pack(side="left", fill="x", expand=True)
            ttk.Label(words, text=title, style="Step.TLabel").pack(anchor="w")
            self.notes[key] = ttk.Label(words, text=text, style="Muted.TLabel", wraplength=420, justify="left")
            self.notes[key].pack(anchor="w")
        row = ttk.Frame(frame, style="Card.TFrame")
        row.pack(fill="x", pady=4)
        self.marks["values"] = ttk.Label(row, text="○", style="Mark.TLabel", width=2)
        self.marks["values"].pack(side="left")
        for step, text in reversed(NORMAL_STEPS):
            self.button(row, text, lambda step=step: self.normal_step(step), accent=step == "normal_all", side="right")
        words = ttk.Frame(row, style="Card.TFrame")
        words.pack(side="left", fill="x", expand=True)
        ttk.Label(words, text="3   Normal values", style="Step.TLabel").pack(anchor="w")
        self.notes["values"] = ttk.Label(words, text="", style="Muted.TLabel", wraplength=330, justify="left")
        self.notes["values"].pack(anchor="w")

        frame, head, _ = self.card(right, "Talks", 1, 0, sticky="nsew", pady=(0, 0))
        right.rowconfigure(1, weight=1)
        self.button(head, "Live view", lambda: self.persona_step("live", "Live view"), side="right")
        self.button(head, "Record here", lambda: self.persona_step("talk", "Record talk"), side="right")
        self.button(head, "Add video...", self.add_talk, accent=True, side="right")
        columns = [column for column, heading, done in TALK_COLUMNS]
        self.talks = ttk.Treeview(frame, columns=columns, height=5, selectmode="browse")
        self.talks.heading("#0", text="Talk", anchor="w")
        self.talks.column("#0", width=130)
        for column, heading, done in TALK_COLUMNS:
            self.talks.heading(column, text=heading)
            self.talks.column(column, width=96, anchor="center")
        self.talks.pack(fill="both", expand=True)
        self.talks.bind("<Double-1>", lambda event: self.talk_step("show"))
        self.button_row(frame, "Analyse", [
            ("All", lambda: self.talk_step("all"), True),
            ("Body", lambda: self.talk_step("body"), False),
            ("Gestures", lambda: self.talk_step("gestures"), False),
            ("Face", lambda: self.talk_step("face"), False),
            ("Voice", lambda: self.talk_step("voice"), False),
            ("Combine", lambda: self.talk_step("combine"), False),
        ])
        self.button_row(frame, "Review", [
            ("Show events", lambda: self.talk_step("show"), True),
            ("Gesture timeline", self.gesture_timeline, False),
            ("Label sheet...", self.label_sheet, False),
            ("Open results", self.open_results, False),
        ])
        self.button_row(frame, "Checks", [
            ("Check pose model", lambda: self.talk_step("check"), False),
            ("Check gestures...", self.check_gestures, False),
            ("Check pitch", lambda: self.talk_step("pitch"), False),
            ("Check script", self.check_script, False),
        ])
        ttk.Label(frame, text="Record here records the camera and the microphone. Or record in the Windows Camera app "
                              "and Add video. 'scripted' is the persona's scripted video.", style="Muted.TLabel").pack(anchor="w",
                                                                                                    pady=(8, 0))

        frame = ttk.Frame(main, style="Card.TFrame", padding=16)
        frame.grid(row=3, column=0, columnspan=2, sticky="nsew", pady=(12, 0))
        head = ttk.Frame(frame, style="Card.TFrame")
        head.pack(fill="x", pady=(0, 8))
        ttk.Label(head, text="Output", style="Head.TLabel").pack(side="left")
        self.stopper = ttk.Button(head, text="Stop", command=self.stop, state="disabled")
        self.stopper.pack(side="right")
        self.status = ttk.Label(head, text="Ready", style="Muted.TLabel")
        self.status.pack(side="right", padx=12)
        box = ttk.Frame(frame, style="Card.TFrame")
        box.pack(fill="both", expand=True)
        self.log = tk.Text(box, height=8, background=LOG_BG, foreground=LOG_TEXT, insertbackground=LOG_TEXT,
                           font=("Consolas", 10), borderwidth=0, padx=10, pady=8, wrap="word")
        scroll = ttk.Scrollbar(box, command=self.log.yview)
        self.log.configure(yscrollcommand=scroll.set)
        scroll.pack(side="right", fill="y")
        self.log.pack(side="left", fill="both", expand=True)
        self.log.tag_configure("good", foreground="#4ade80")
        self.log.tag_configure("bad", foreground="#f87171")
        self.log.tag_configure("warn", foreground="#fbbf24")
        self.log.tag_configure("step", foreground="#93c5fd")
        self.say("Pick a persona on the left, or press + New to add one.", "step")

    def toggle_full(self, full=None):
        self.full = not self.full if full is None else full
        self.root.attributes("-fullscreen", self.full)
        self.full_button.configure(text="Exit full screen (Esc)" if self.full else "Full screen (F11)")

    def say(self, text, tag=None):
        if tag is None:
            low = text.lower()
            tag = "warn" if "warning" in low else "bad" if "error" in low or "traceback" in low else None
            if text.startswith("=====") or text.startswith("Summary:"):
                tag = "step"
        self.log.insert("end", text + "\n", tag)
        self.log.see("end")

    def refresh(self):
        people = project.personas()
        self.ids = sorted(set(people) | self.folders())
        self.people.delete(0, "end")
        for persona in self.ids:
            done = sum(self.state(persona, key) == "done" for key in ["normal", "scripted", "values"])
            self.people.insert("end", f"  {persona}   {project.name_of(persona)}   {done}/3")
        if self.persona in self.ids:
            index = self.ids.index(self.persona)
            self.people.selection_set(index)
            self.people.see(index)
        elif self.ids:
            self.persona = self.ids[0]
            self.people.selection_set(0)
        self.show_persona()
        self.show_limits()
        self.show_openface()
        self.show_labels()
        self.lock(self.process is not None)

    def folders(self):
        if not project.PERSONAS.exists():
            return set()
        return {path.name for path in project.PERSONAS.iterdir() if path.is_dir()}

    def file(self, name):
        return project.persona_file(self.persona, name)

    def sound(self, path):
        if not path.exists():
            return False
        key = (str(path), path.stat().st_mtime)
        if key not in self.sounds:
            self.sounds[key] = project.has_audio(path)
        return self.sounds[key]

    def normal_states(self, persona):
        video = project.persona_file(persona, "normal.mp4")
        states = {}
        for channel, name in NORMALS:
            path = project.persona_file(persona, name)
            if path.exists() and channel == "Body" and not project.has_values(path):
                states[channel] = ("old", "empty")  # made, but no body was found in the normal video
            elif path.exists():
                old = video.exists() and video.stat().st_mtime > path.stat().st_mtime
                states[channel] = ("old", "") if old else ("done", "")
            elif channel == "Face" and project.openface() is None:
                states[channel] = ("off", "no OpenFace")
            elif channel == "Voice" and video.exists() and not self.sound(video):
                states[channel] = ("off", "no sound")
            else:
                states[channel] = ("todo", "")
        return states

    def state(self, persona, key):
        if key in ["normal", "scripted"]:
            return "done" if project.persona_file(persona, f"{key}.mp4").exists() else "todo"
        states = [state for state, why in self.normal_states(persona).values()]
        if "old" in states:
            return "old"
        if "todo" in states:
            return "todo"
        return "done"

    def show_persona(self):
        if not self.persona:
            self.setup_title.configure(text="Persona setup")
            for label in self.marks.values():
                label.configure(text="○", foreground=TODO)
            self.talks.delete(*self.talks.get_children())
            return
        self.setup_title.configure(text=f"Persona setup  -  {self.persona}  {project.name_of(self.persona)}")
        for key, label in self.marks.items():
            text, color = LOOKS[self.state(self.persona, key)]
            label.configure(text=text, foreground=color)
        for key, title, text in SETUP:
            info = project.video_info(self.persona, key)
            video = self.file(f"{key}.mp4")
            color = MUTED
            if info and video.exists():
                minutes, seconds = divmod(int(info["seconds"]), 60)
                how = "Imported" if info.get("imported") else "Recorded"
                text = (f"{how} {info['recorded']}   {minutes}:{seconds:02d}   {info['fps']:.0f} fps   "
                        f"{'with sound' if self.sound(video) else 'no sound'}")
                if key == "scripted" and not self.file("timeline.csv").exists():
                    text += "   no timeline"
                if info["warnings"]:
                    text += f"   {len(info['warnings'])} warning(s), see Output"
                    color = WARN
            elif video.exists():
                text = f"{video.name}   {'with sound' if self.sound(video) else 'no sound'}"
            self.notes[key].configure(text=text, foreground=color)
        parts = []
        for channel, (state, why) in self.normal_states(self.persona).items():
            parts.append(f"{channel} {LOOKS[state][0]}" + (f" {why}" if why else ""))
        self.notes["values"].configure(text="   ".join(parts))

        chosen = self.talks.selection()
        self.talks.delete(*self.talks.get_children())
        videos = []
        if self.file("scripted.mp4").exists():
            videos.append(("scripted.mp4", "scripted", self.file("scripted.mp4")))
        videos += [(path.name, path.stem, path) for path in project.talks(self.persona)]
        for iid, name, path in videos:
            folder = project.results_folder(self.persona, name)
            values = []
            for column, heading, done in TALK_COLUMNS:
                if column == "video":
                    made = (folder / f"{project.recording_id(self.persona, name)}_events.mp4").exists()
                else:
                    made = (folder / done).exists()
                mark = "✓" if made else "-"
                if column == "voice" and not made and not self.sound(path):
                    mark = "no sound"
                values.append(mark)
            self.talks.insert("", "end", iid=iid, text=f"  {name}", values=values)
        if chosen and self.talks.exists(chosen[0]):
            self.talks.selection_set(chosen[0])
        elif self.talks.get_children():
            self.talks.selection_set(self.talks.get_children()[-1])

    def show_limits(self):
        saved = project.read_limits()
        if saved:
            text = "Tuned limits in use:\n" + ", ".join(f"{name} {value}" for name, value in saved.items())
        else:
            text = "Using the defaults in arbee_body.py."
        if (project.RESULTS / "tuning.csv").exists():
            text += "\nLast tuning: " + ", ".join(f"{n} {v}" for n, v in self.tuned().items())
        self.limits.configure(text=text)

    def show_openface(self):
        path = project.openface()
        if path:
            shown = str(path) if len(str(path)) <= 60 else "..." + str(path)[-57:]
            self.openface.configure(text=shown, foreground=OK)
        else:
            self.openface.configure(text="not set, the face channel is skipped", foreground=WARN)

    def show_labels(self):
        sheets = list(project.RESULTS.glob("*/*/labels_*.csv"))
        talks = {sheet.parent for sheet in sheets}
        speakers = {sheet.parent.parent.name for sheet in sheets}
        text = (f"Label sheets: {len(sheets)} in {len(talks)} talk(s) of {len(speakers)} speaker(s). "
                "Needs 2+ raters per talk and 3+ speakers.")
        if (project.RESULTS / "emphasis.csv").exists():
            text += "\nLast result: data/results/emphasis.csv"
        self.labels_text.configure(text=text)

    def tuned(self):
        values = {}
        with open(project.RESULTS / "tuning.csv", newline="") as file:
            for row in csv.DictReader(file):
                value = float(row["suggested"])
                values[row["limit"]] = int(value) if value.is_integer() else value
        return values

    def pick(self, event=None):
        selection = self.people.curselection()
        if selection:
            self.persona = self.ids[selection[0]]
            self.show_persona()
            for key in ["normal", "scripted"]:
                info = project.video_info(self.persona, key)
                for warning in (info or {}).get("warnings", []):
                    self.say(f"{self.persona} {key} video: {warning}", "warn")

    def lock(self, busy):
        for widget in self.actions:
            widget.state(["disabled"] if busy else ["!disabled"])
        self.stopper.state(["!disabled"] if busy else ["disabled"])

    def run(self, step, *values, label=""):
        if self.process is not None:
            return
        self.label = label or step
        self.say("")
        self.say(f"> {self.label}", "step")
        environment = dict(os.environ, PYTHONUNBUFFERED="1", PYTHONIOENCODING="utf-8",
                           GLOG_minloglevel="2", TF_CPP_MIN_LOG_LEVEL="2")
        flags = subprocess.CREATE_NO_WINDOW if sys.platform == "win32" else 0
        self.process = subprocess.Popen(
            [sys.executable, "-u", str(STEPS_FILE), step, *values], cwd=project.ROOT,
            stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, encoding="utf-8",
            errors="replace", env=environment, creationflags=flags)
        threading.Thread(target=self.read, args=(self.process,), daemon=True).start()
        self.started = time.time()
        self.lock(True)

    def read(self, process):
        for line in process.stdout:
            line = line.rstrip()
            if line and not line.startswith(SKIP) and ".cc:" not in line[:50]:
                self.lines.put(line)

    def poll(self):
        while not self.lines.empty():
            self.say(self.lines.get())
        if self.process is not None:
            seconds = int(time.time() - self.started)
            self.status.configure(text=f"Running: {self.label}   {seconds // 60}:{seconds % 60:02d}")
            code = self.process.poll()
            if code is not None and self.lines.empty():
                self.process = None
                if code == 0:
                    self.say(f"Done: {self.label}", "good")
                    self.status.configure(text=f"Done: {self.label}")
                else:
                    self.say(f"Not finished: {self.label} (code {code})", "bad")
                    self.status.configure(text=f"Not finished: {self.label}")
                self.refresh()
        self.polling = self.root.after(100, self.poll)

    def kill(self):
        if sys.platform == "win32":  # the whole tree: tracking processes and OpenFace stop too
            subprocess.run(["taskkill", "/F", "/T", "/PID", str(self.process.pid)], capture_output=True,
                           creationflags=subprocess.CREATE_NO_WINDOW)
        else:
            self.process.terminate()

    def stop(self):
        if self.process and messagebox.askyesno(TITLE, f"Stop '{self.label}'? Unsaved work is lost."):
            self.kill()

    def close(self):
        if self.process is not None:
            if not messagebox.askyesno(TITLE, f"'{self.label}' is still running. Stop it and close?"):
                return
            self.kill()
        self.root.after_cancel(self.polling)
        self.root.destroy()

    def need_persona(self):
        if not self.persona:
            messagebox.showinfo(TITLE, "Pick a persona first, or press + New.")
            return False
        return True

    def new_persona(self):
        name = simpledialog.askstring(TITLE, "First name of the person:", parent=self.root)
        if not name:
            return
        try:
            persona = project.new_persona(name)
        except ValueError as error:
            messagebox.showerror(TITLE, str(error))
            return
        self.persona = persona
        self.refresh()
        self.say(f"Created {persona} ({project.name_of(persona)}). Next: 1  Normal video.", "good")

    def replace(self, names, what):
        paths = [self.file(name) for name in names]
        if not any(path.exists() for path in paths):
            return True
        if not messagebox.askyesno(TITLE, f"{self.persona} already has a {what}. Record it again and replace it?"):
            return False
        for path in paths:
            path.unlink(missing_ok=True)
        return True

    def record(self, key):
        if not self.need_persona():
            return
        if key == "normal" and self.replace(["normal.mp4"], "normal video"):
            self.run("normal", self.persona, label=f"Record normal video ({self.persona})")
        if key == "scripted" and self.replace(["scripted.mp4", "timeline.csv"], "scripted video"):
            self.run("scripted", self.persona, label=f"Record scripted video ({self.persona})")

    def import_video(self, key):
        if not self.need_persona():
            return
        path = filedialog.askopenfilename(title=f"Choose the {key} video (.mp4, with sound)",
                                          filetypes=[("MP4 videos", "*.mp4"), ("All files", "*.*")])
        if not path:
            return
        if Path(path).suffix.lower() != ".mp4":
            messagebox.showinfo(TITLE, "Choose an .mp4 video (the Windows Camera app saves .mp4).")
            return
        if self.file(f"{key}.mp4").exists() and not messagebox.askyesno(
                TITLE, f"{self.persona} already has a {key} video. Replace it with {Path(path).name}?"):
            return
        self.run("import", self.persona, key, path, label=f"Import {key} video ({self.persona})")

    def normal_step(self, step):
        if not self.need_persona():
            return
        if not self.file("normal.mp4").exists():
            messagebox.showinfo(TITLE, "Record or import the normal video first (step 1).")
            return
        if step == "normal_gestures" and not (project.results_folder(self.persona, "normal") / "body_frames.csv").exists():
            messagebox.showinfo(TITLE, "Make the Body normal values first: the gestures use its wrist tracks.")
            return
        if step == "normal_face" and project.openface() is None:
            messagebox.showinfo(TITLE, "Choose OpenFace's FeatureExtraction.exe first (top of the window).")
            return
        if step == "normal_voice" and not self.sound(self.file("normal.mp4")):
            messagebox.showinfo(TITLE, "The normal video has no sound. Record it again (Record now also records the "
                                       "microphone) or Import... a Windows Camera app video.")
            return
        name = dict(NORMAL_STEPS)[step]
        self.run(step, self.persona, label=f"Normal values: {name} ({self.persona})")

    def persona_step(self, step, label):
        if self.need_persona():
            self.run(step, self.persona, label=f"{label} ({self.persona})")

    def add_talk(self):
        if not self.need_persona():
            return
        path = filedialog.askopenfilename(title="Choose a talk video",
                                          filetypes=[("Videos", "*.mp4 *.mov *.mkv *.avi"), ("All files", "*.*")])
        if path:
            self.run("add", self.persona, path, label=f"Add talk ({self.persona})")

    def talk(self):
        chosen = self.talks.selection()
        if not chosen:
            messagebox.showinfo(TITLE, "Pick a talk first, or add one.")
            return None
        return chosen[0]

    def talk_video(self, talk):
        if talk == "scripted.mp4":
            return self.file(talk)
        return project.talks_folder(self.persona) / talk

    def talk_step(self, step, *values):
        if not self.need_persona():
            return
        talk = self.talk()
        if not talk:
            return
        name = Path(talk).stem
        folder = project.results_folder(self.persona, name)
        if step in ["show", "gestures", "combine", "labels"] and not (folder / "body_windows.csv").exists():
            messagebox.showinfo(TITLE, "Analyse the body of this video first (Body or All).")
            return
        if step == "face" and project.openface() is None:
            messagebox.showinfo(TITLE, "Choose OpenFace's FeatureExtraction.exe first (top of the window).")
            return
        if step in ["voice", "pitch"] and not self.sound(self.talk_video(talk)):
            messagebox.showinfo(TITLE, f"{name} has no sound. Record talks with Record here (camera and microphone) "
                                       "or add a Windows Camera app video.")
            return
        self.run(step, self.persona, talk, *values, label=f"{STEP_NAMES[step]} {name} ({self.persona})")

    def label_sheet(self):
        if not self.need_persona() or not self.talk():
            return
        rater = simpledialog.askstring(TITLE, "Name of the rater (one sheet per rater):", parent=self.root)
        if rater:
            self.talk_step("labels", rater)

    def check_gestures(self):
        if not self.need_persona() or not self.talk():
            return
        marks = filedialog.askopenfilename(title="Hand-marked gestures: marks CSV with start_ms, end_ms, arm",
                                           filetypes=[("CSV", "*.csv"), ("All files", "*.*")])
        if marks:
            self.talk_step("check_gestures", marks)

    def check_script(self):
        if not self.need_persona():
            return
        if not self.file("timeline.csv").exists():
            messagebox.showinfo(TITLE, "Record the scripted video in the app first (it writes the timeline).")
            return
        if not (project.results_folder(self.persona, "scripted") / "body_windows.csv").exists():
            messagebox.showinfo(TITLE, "Analyse the scripted video first: All on the 'scripted' row.")
            return
        self.run("script", self.persona, label=f"Check script ({self.persona})")

    def gesture_timeline(self):
        if not self.need_persona():
            return
        talk = self.talk()
        if talk:
            picture = project.channel_folder(self.persona, Path(talk).stem, "gestures") / "gestures_timeline.png"
            if picture.exists():
                self.open(picture)
            else:
                messagebox.showinfo(TITLE, "Analyse the gestures of this video first.")

    def open_results(self):
        if not self.need_persona():
            return
        talk = self.talk()
        folder = project.results_folder(self.persona, Path(talk).stem) if talk else project.RESULTS / self.persona
        self.open(folder if folder.exists() else project.PERSONAS / self.persona)

    def apply_limits(self):
        if not (project.RESULTS / "tuning.csv").exists():
            messagebox.showinfo(TITLE, "Run 'Tune on all personas' first.")
            return
        values = self.tuned()
        project.save_limits(values)
        self.say("Tuned limits saved in data/settings.yaml: " + ", ".join(f"{n} {v}" for n, v in values.items()),
                 "good")
        self.show_limits()

    def reset_limits(self):
        project.clear_limits()
        self.say("Back to the default limits in arbee_body.py.", "good")
        self.show_limits()

    def save_workers(self, event=None):
        cores = os.cpu_count() or 1
        try:
            count = min(max(int(self.workers.get()), 1), cores)
        except ValueError:
            count = project.read_settings().get("workers") or max(1, cores * 2 // 3)
        self.workers.set(str(count))
        if project.read_settings().get("workers") != count:
            project.save_workers(count)
            self.say(f"Tracking uses {count} CPU processes from now on.", "good")

    def save_model(self, event=None):
        model = self.model.get()
        if project.read_settings().get("model") != model:
            project.save_setting("model", model)
            self.say(f"Pose model {model} from now on. Make the Body normal values again with it, so talks and "
                     "normal values use the same model.", "good")

    def choose_openface(self):
        path = filedialog.askopenfilename(title="Choose OpenFace's FeatureExtraction.exe",
                                          filetypes=[("FeatureExtraction", "FeatureExtraction*"), ("All files", "*.*")])
        if path:
            project.save_setting("openface", str(Path(path)))
            self.say(f"OpenFace: {path}", "good")
            self.refresh()

    def open(self, path):
        path = Path(path)
        if path.suffix == "":
            path.mkdir(parents=True, exist_ok=True)
        if sys.platform == "win32":
            os.startfile(path)
        else:
            subprocess.Popen(["xdg-open", str(path)])


def main():
    if sys.platform == "win32":
        try:
            import ctypes
            ctypes.windll.shcore.SetProcessDpiAwareness(1)
        except (AttributeError, OSError):
            pass
    root = tk.Tk()
    App(root)
    root.mainloop()


if __name__ == "__main__":
    main()
