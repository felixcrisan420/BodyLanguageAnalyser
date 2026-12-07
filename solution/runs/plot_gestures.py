"""Timeline picture of one recording: wrist speed on top, one bar per gesture below.

  python plot_gestures.py --results <gesture results folder> [--frames <frames csv>]

--frames defaults to gesture_frames.csv in the results folder.

Saves gestures_timeline.png in the results folder. Needs matplotlib.
"""
import argparse
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import gesture_style as gs

COLOURS = {"left": "#3b7dd8", "right": "#d8833b", "both": "#5aa05a"}
ROWS = {"left": 2, "right": 1, "both": 0}


def plot(results, frames=None):
    frames = frames or results / "gesture_frames.csv"
    data = gs.read_body_frames(frames)
    with (results / "gesture_events.csv").open(newline="", encoding="utf-8") as file:
        gestures = list(csv.DictReader(file))
    seconds = data["times"] / 1000

    fig, (top, bottom) = plt.subplots(2, 1, figsize=(12, 5), sharex=True, gridspec_kw={"height_ratios": [3, 1]})
    for arm in gs.ARMS:
        top.plot(seconds, data[arm]["speed"], color=COLOURS[arm], lw=1, label=f"{arm} wrist")
    top.axhline(gs.START_SPEED, color="grey", ls="--", lw=0.8, label="start")
    top.axhline(gs.STOP_SPEED, color="grey", ls=":", lw=0.8, label="stop")
    top.set_ylabel("wrist speed (shoulder widths/s)")
    top.legend(loc="upper right", fontsize=8)
    for g in gestures:
        start, end = int(g["start_ms"]) / 1000, int(g["end_ms"]) / 1000
        bottom.barh(ROWS[g["arm"]], end - start, left=start, height=0.7, color=COLOURS[g["arm"]],
                    hatch="//" if g["beat_like"] == "1" else None, edgecolor="white")
        if g["pattern_id"]:
            bottom.text((start + end) / 2, ROWS[g["arm"]], g["pattern_id"], ha="center", va="center",
                        fontsize=7, color="black")
    bottom.set_yticks([0, 1, 2], ["both", "right", "left"])
    bottom.set_xlabel("time (s)   ·   striped = beat-like")
    top.set_title(f"{data['recording_id']}: {len(gestures)} gestures")
    fig.tight_layout()
    out = results / "gestures_timeline.png"
    fig.savefig(out, dpi=150)
    plt.close(fig)
    print(f"Saved {out}")
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--results", type=Path, required=True)
    parser.add_argument("--frames", type=Path)
    args = parser.parse_args()
    plot(args.results, args.frames)


if __name__ == "__main__":
    main()
