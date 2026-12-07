"""Small desktop window for the gesture component (same steps as the body and face apps).

Run from the repository root:  python Claudio/app.py

Each step asks for the original video, tracks the wrists with MediaPipe and writes the results in
Claudio/data/results/<persona>/<talk>/. It needs nothing from the other components.
"""
import os
import queue
import subprocess
import sys
import threading
import tkinter as tk
import webbrowser
from pathlib import Path
from tkinter import filedialog, messagebox, ttk

HERE = Path(__file__).resolve().parent
DATA = HERE / "data"     # results and personas, not in git
VIDEOS = [("Video", "*.mp4 *.mov *.mkv *.avi *.m4v"), ("All files", "*")]


def script(name, *args):
    return [sys.executable, str(HERE / name), *map(str, args)]


class GestureApp:
    def __init__(self, root):
        self.root = root
        root.title("Body Language Analyser · Gestures")
        root.minsize(640, 420)
        self.persona = tk.StringVar(value="F01")
        self.talk = tk.StringVar(value="talk1")
        self.lines = queue.Queue()
        self.busy = False
        self.buttons = []

        frame = ttk.Frame(root, padding=14)
        frame.grid(sticky="nsew")
        root.columnconfigure(0, weight=1)
        root.rowconfigure(0, weight=1)
        frame.columnconfigure(1, weight=1)
        frame.rowconfigure(5, weight=1)

        ttk.Label(frame, text="Persona").grid(row=0, column=0, sticky="w")
        ttk.Entry(frame, textvariable=self.persona, width=10).grid(row=0, column=1, sticky="w", padx=6)
        ttk.Label(frame, text="Talk").grid(row=1, column=0, sticky="w", pady=6)
        ttk.Entry(frame, textvariable=self.talk, width=10).grid(row=1, column=1, sticky="w", padx=6)

        row1 = ttk.Frame(frame)
        row1.grid(row=2, column=0, columnspan=2, sticky="w", pady=(8, 2))
        self.add(row1, "1. Normal style", self.make_normal)
        self.add(row1, "2. Scripted video", self.analyse_scripted)
        self.add(row1, "3. Analyse talk", self.analyse_talk)
        row2 = ttk.Frame(frame)
        row2.grid(row=3, column=0, columnspan=2, sticky="w", pady=2)
        self.add(row2, "Check with marks...", self.check_marks)
        self.add(row2, "Timeline", self.open_timeline)
        self.add(row2, "Results folder", self.open_folder)

        self.status = tk.StringVar(value="Use the same persona and talk IDs as the other components.")
        ttk.Label(frame, textvariable=self.status).grid(row=4, column=0, columnspan=2, sticky="w", pady=6)
        self.log = tk.Text(frame, height=12, wrap="word", state="disabled")
        self.log.grid(row=5, column=0, columnspan=2, sticky="nsew")

    def add(self, parent, text, action):
        button = ttk.Button(parent, text=text, command=lambda: self.safe(action))
        button.pack(side="left", padx=(0, 6))
        self.buttons.append(button)

    def safe(self, action):
        try:
            action()
        except ValueError as error:
            messagebox.showerror("Gestures", str(error), parent=self.root)

    # ---- paths ----
    def ids(self):
        persona, talk = self.persona.get().strip().upper(), self.talk.get().strip()
        if not persona or not talk:
            raise ValueError("Fill in persona and talk, e.g. F01 and talk1.")
        return persona, talk

    def video(self, persona, name):
        chosen = filedialog.askopenfilename(parent=self.root, title=f"Video for {persona}_{name}", filetypes=VIDEOS)
        if not chosen:
            raise ValueError("No video chosen.")
        return Path(chosen)

    def results(self, persona, name):
        return DATA / "results" / persona / name

    def normal_json(self, persona):
        return DATA / "personas" / persona / "normal.json"

    # ---- steps ----
    def analysis(self, persona, name, video):
        out = self.results(persona, name)
        return [script("gesture_style.py", "--video", video, "--recording-id", f"{persona}_{name}", "--output", out),
                script("plot_gestures.py", "--results", out)]

    def make_normal(self):
        persona, _ = self.ids()
        out = self.results(persona, "normal")
        steps = self.analysis(persona, "normal", self.video(persona, "normal"))
        steps.append(script("review.py", "baseline", out / "gesture_style.csv", self.normal_json(persona)))
        self.start(f"Normal style for {persona}", steps)

    def analyse_scripted(self):
        persona, _ = self.ids()
        self.start(f"Scripted video of {persona}", self.analysis(persona, "scripted", self.video(persona, "scripted")))

    def analyse_talk(self):
        persona, talk = self.ids()
        steps = self.analysis(persona, talk, self.video(persona, talk))
        out = self.results(persona, talk)
        if self.normal_json(persona).is_file():
            steps.append(script("review.py", "events", out / "gesture_style.csv", self.normal_json(persona),
                                out / "gesture_review.csv"))
        else:
            self.write(f"No normal style for {persona} yet, so no comparison (step 1 first).\n")
        self.start(f"Talk {persona}_{talk}", steps)

    def check_marks(self):
        persona, talk = self.ids()
        events = self.results(persona, talk) / "gesture_events.csv"
        if not events.is_file():
            raise ValueError("Analyse the talk first.")
        marks = filedialog.askopenfilename(parent=self.root, title="marks.csv (start_ms, end_ms, arm)",
                                           filetypes=[("CSV", "*.csv")])
        if marks:
            self.start("Checking against marks", [script("check_gestures.py", events, marks)])

    def open_path(self, path):
        if not path.exists():
            raise ValueError(f"Not there yet: {path}")
        if sys.platform == "win32":
            os.startfile(path)
        elif sys.platform == "darwin":
            subprocess.run(["open", str(path)])
        else:
            webbrowser.open(path.resolve().as_uri())

    def open_timeline(self):
        self.open_path(self.results(*self.ids()) / "gestures_timeline.png")

    def open_folder(self):
        self.open_path(self.results(*self.ids()))

    # ---- running ----
    def start(self, label, steps):
        if self.busy:
            return
        self.busy = True
        self.status.set(label + "...")
        for button in self.buttons:
            button.state(["disabled"])
        self.write(f"\n== {label}\n")
        threading.Thread(target=self.run, args=(steps,), daemon=True).start()
        self.root.after(100, self.poll)

    def run(self, steps):
        flags = {"creationflags": subprocess.CREATE_NO_WINDOW} if sys.platform == "win32" else {}
        result = "Done"
        for step in steps:
            process = subprocess.Popen(step, cwd=HERE, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                       text=True, errors="replace", **flags)
            for line in process.stdout:
                self.lines.put(line)
            if process.wait() != 0:
                result = "Stopped, see the messages above"
                break
        self.lines.put(None)
        self.result = result

    def poll(self):
        while not self.lines.empty():
            line = self.lines.get()
            if line is None:
                self.busy = False
                self.status.set(self.result)
                for button in self.buttons:
                    button.state(["!disabled"])
            else:
                self.write(line)
        if self.busy:
            self.root.after(100, self.poll)

    def write(self, text):
        self.log.configure(state="normal")
        self.log.insert("end", text)
        self.log.see("end")
        self.log.configure(state="disabled")


if __name__ == "__main__":
    window = tk.Tk()
    GestureApp(window)
    window.mainloop()
