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
    ("normal", "1   Record normal video", "90 s talking normally (full screen)", "Record"),
    ("scripted", "2   Record scripted video", "About 3.5 min following steps on screen", "Record"),
    ("persona", "3   Make persona", "Normal values from the normal video", "Run"),
]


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
        root.title(TITLE)
        root.geometry("1160x900")
        root.minsize(1000, 760)
        root.configure(background=BG)
        self.style()
        self.build()
        self.refresh()
        root.after(100, self.poll)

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

    def build(self):
        main = ttk.Frame(self.root, padding=20)
        main.pack(fill="both", expand=True)
        main.columnconfigure(1, weight=1)
        main.rowconfigure(2, weight=1)

        top = ttk.Frame(main)
        top.grid(row=0, column=0, columnspan=2, sticky="ew", pady=(0, 16))
        ttk.Label(top, text=TITLE, style="Title.TLabel").pack(side="left")
        ttk.Label(top, text="   Body movement (ARBEE)", style="Sub.TLabel").pack(side="left", pady=(8, 0))
        ttk.Button(top, text="Open data folder", command=lambda: self.open(project.DATA)).pack(side="right")
        ttk.Button(top, text="Refresh", command=self.refresh).pack(side="right", padx=6)
        cores = os.cpu_count() or 1
        saved = project.read_settings().get("workers") or max(1, cores * 2 // 3)
        self.workers = tk.StringVar(value=str(min(int(saved), cores)))
        ttk.Label(top, text=f"of {cores} cores", style="Sub.TLabel").pack(side="right", padx=(4, 18))
        box = ttk.Spinbox(top, from_=1, to=cores, width=4, textvariable=self.workers, command=self.save_workers)
        box.pack(side="right")
        box.bind("<Return>", self.save_workers)
        box.bind("<FocusOut>", self.save_workers)
        ttk.Label(top, text="CPU processes", style="Sub.TLabel").pack(side="right", padx=(0, 6))

        left = ttk.Frame(main)
        left.grid(row=1, column=0, sticky="nsew", padx=(0, 12))
        frame, head, _ = self.card(left, "Personas", 0, 0)
        self.button(head, "+ New", self.new_persona, accent=True, side="right")
        self.people = tk.Listbox(frame, height=9, width=26, font=("Segoe UI", 11), borderwidth=0,
                                 highlightthickness=0, activestyle="none", selectbackground=ACCENT,
                                 selectforeground="white", background=CARD, foreground=TEXT, exportselection=False)
        self.people.pack(fill="both", expand=True)
        self.people.bind("<<ListboxSelect>>", self.pick)
        ttk.Label(frame, text="ID = first letter + number, e.g. F01", style="Muted.TLabel").pack(anchor="w", pady=(8, 0))

        frame, head, _ = self.card(left, "Event limits", 1, 0)
        self.limits = ttk.Label(frame, style="Muted.TLabel", wraplength=230, justify="left")
        self.limits.pack(anchor="w", pady=(0, 10))
        row = ttk.Frame(frame, style="Card.TFrame")
        row.pack(fill="x")
        self.button(row, "Tune on all personas", lambda: self.run("tune", label="Tune limits"), accent=True)
        row = ttk.Frame(frame, style="Card.TFrame")
        row.pack(fill="x", pady=(6, 0))
        self.button(row, "Apply tuned", self.apply_limits)
        self.button(row, "Defaults", self.reset_limits)

        right = ttk.Frame(main)
        right.grid(row=1, column=1, sticky="nsew")
        right.columnconfigure(0, weight=1)
        frame, head, self.setup_title = self.card(right, "Persona setup", 0, 0, sticky="ew")
        for key, title, text, action in SETUP:
            row = ttk.Frame(frame, style="Card.TFrame")
            row.pack(fill="x", pady=4)
            self.marks[key] = ttk.Label(row, text="○", style="Mark.TLabel", width=2)
            self.marks[key].pack(side="left")
            words = ttk.Frame(row, style="Card.TFrame")
            words.pack(side="left", fill="x", expand=True)
            ttk.Label(words, text=title, style="Step.TLabel").pack(anchor="w")
            self.notes[key] = ttk.Label(words, text=text, style="Muted.TLabel")
            self.notes[key].pack(anchor="w")
            self.button(row, action, lambda key=key: self.setup_step(key), side="right")

        frame, head, _ = self.card(right, "Talks", 1, 0, sticky="nsew", pady=(0, 0))
        right.rowconfigure(1, weight=1)
        self.button(head, "Live view", lambda: self.persona_step("live", "Live view"), side="right")
        self.button(head, "Record here (no sound)", lambda: self.persona_step("talk", "Record talk"), side="right")
        self.button(head, "Add video...", self.add_talk, accent=True, side="right")
        columns = ("analysed", "events", "pose")
        self.talks = ttk.Treeview(frame, columns=columns, height=4, selectmode="browse")
        self.talks.heading("#0", text="Talk", anchor="w")
        self.talks.column("#0", width=160)
        for column, text in zip(columns, ["Analysed", "Events video", "Pose check"]):
            self.talks.heading(column, text=text)
            self.talks.column(column, width=110, anchor="center")
        self.talks.pack(fill="both", expand=True)
        self.talks.bind("<Double-1>", lambda event: self.talk_step("show"))
        row = ttk.Frame(frame, style="Card.TFrame")
        row.pack(fill="x", pady=(10, 0))
        self.button(row, "Analyse", lambda: self.talk_step("analyse"), accent=True)
        self.button(row, "Show events", lambda: self.talk_step("show"))
        self.button(row, "Check pose model", lambda: self.talk_step("check"))
        ttk.Button(row, text="Open results", command=self.open_results).pack(side="left")
        ttk.Label(frame, text="Talks with sound: record in the Windows Camera app (largest quality), then Add video.",
                  style="Muted.TLabel").pack(anchor="w", pady=(8, 0))

        frame = ttk.Frame(main, style="Card.TFrame", padding=16)
        frame.grid(row=2, column=0, columnspan=2, sticky="nsew", pady=(12, 0))
        head = ttk.Frame(frame, style="Card.TFrame")
        head.pack(fill="x", pady=(0, 8))
        ttk.Label(head, text="Output", style="Head.TLabel").pack(side="left")
        self.stopper = ttk.Button(head, text="Stop", command=self.stop, state="disabled")
        self.stopper.pack(side="right")
        self.status = ttk.Label(head, text="Ready", style="Muted.TLabel")
        self.status.pack(side="right", padx=12)
        box = ttk.Frame(frame, style="Card.TFrame")
        box.pack(fill="both", expand=True)
        self.log = tk.Text(box, height=10, background=LOG_BG, foreground=LOG_TEXT, insertbackground=LOG_TEXT,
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

    def say(self, text, tag=None):
        if tag is None:
            low = text.lower()
            tag = "warn" if "warning" in low else "bad" if "error" in low or "traceback" in low else None
        self.log.insert("end", text + "\n", tag)
        self.log.see("end")

    def refresh(self):
        people = project.personas()
        self.ids = sorted(set(people) | self.folders())
        self.people.delete(0, "end")
        for persona in self.ids:
            done = sum(self.state(persona, key) == "done" for key, *rest in SETUP)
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
        self.lock(self.process is not None)

    def folders(self):
        if not project.PERSONAS.exists():
            return set()
        return {path.name for path in project.PERSONAS.iterdir() if path.is_dir()}

    def file(self, name):
        return project.persona_file(self.persona, name)

    def state(self, persona, key):
        files = {"normal": ["normal.mp4"], "scripted": ["scripted.mp4", "timeline.csv"], "persona": ["normal.csv"]}
        paths = [project.persona_file(persona, name) for name in files[key]]
        if not all(path.exists() for path in paths):
            return "todo"
        video = project.persona_file(persona, "normal.mp4")
        if key == "persona" and video.exists() and video.stat().st_mtime > paths[0].stat().st_mtime:
            return "old"
        return "done"

    def show_persona(self):
        if not self.persona:
            self.setup_title.configure(text="Persona setup")
            for label in self.marks.values():
                label.configure(text="○", foreground=TODO)
            self.talks.delete(*self.talks.get_children())
            return
        self.setup_title.configure(text=f"Persona setup  -  {self.persona}  {project.name_of(self.persona)}")
        looks = {"done": ("✓", OK), "todo": ("○", TODO), "old": ("!", WARN)}
        for key, label in self.marks.items():
            text, color = looks[self.state(self.persona, key)]
            label.configure(text=text, foreground=color)
        for key, title, text, action in SETUP:
            info = project.video_info(self.persona, key)
            color = MUTED
            if info and self.file(f"{key}.mp4").exists():
                minutes, seconds = divmod(int(info["seconds"]), 60)
                text = f"Recorded {info['recorded']}   {minutes}:{seconds:02d}   {info['fps']:.0f} fps"
                if info["warnings"]:
                    text += f"   {len(info['warnings'])} warning(s), see Output"
                    color = WARN
            self.notes[key].configure(text=text, foreground=color)

        chosen = self.talks.selection()
        self.talks.delete(*self.talks.get_children())
        for path in project.talks(self.persona):
            folder = project.results_folder(self.persona, path.stem)
            video = folder / f"{project.recording_id(self.persona, path.stem)}_events.mp4"
            marks = ["✓" if done.exists() else "-" for done in
                     [folder / "body_events.csv", video, folder / "pose_check.csv"]]
            self.talks.insert("", "end", iid=path.name, text=f"  {path.stem}", values=marks)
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
        self.root.after(100, self.poll)

    def stop(self):
        if self.process and messagebox.askyesno(TITLE, f"Stop '{self.label}'? Unsaved work is lost."):
            self.process.terminate()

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
        self.say(f"Created {persona} ({project.name_of(persona)}). Next: 1  Record normal video.", "good")

    def replace(self, names, what):
        paths = [self.file(name) for name in names]
        if not any(path.exists() for path in paths):
            return True
        if not messagebox.askyesno(TITLE, f"{self.persona} already has a {what}. Record it again and replace it?"):
            return False
        for path in paths:
            path.unlink(missing_ok=True)
        return True

    def setup_step(self, key):
        if not self.need_persona():
            return
        if key == "normal" and self.replace(["normal.mp4"], "normal video"):
            self.run("normal", self.persona, label=f"Record normal video ({self.persona})")
        if key == "scripted" and self.replace(["scripted.mp4", "timeline.csv"], "scripted video"):
            self.run("scripted", self.persona, label=f"Record scripted video ({self.persona})")
        if key == "persona":
            if not self.file("normal.mp4").exists():
                messagebox.showinfo(TITLE, "Record the normal video first (step 1).")
                return
            self.run("persona", self.persona, label=f"Make persona ({self.persona})")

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

    def talk_step(self, step):
        if not self.need_persona():
            return
        talk = self.talk()
        if not talk:
            return
        folder = project.results_folder(self.persona, Path(talk).stem)
        if step == "show" and not (folder / "body_events.csv").exists():
            messagebox.showinfo(TITLE, "Analyse this talk first.")
            return
        names = {"analyse": "Analyse", "show": "Show events", "check": "Check pose model"}
        self.run(step, self.persona, talk, label=f"{names[step]} {Path(talk).stem} ({self.persona})")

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

    def open(self, path):
        path = Path(path)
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
