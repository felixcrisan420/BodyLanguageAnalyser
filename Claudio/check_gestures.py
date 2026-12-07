"""Compares detected gestures with hand-marked ones (paper, section 3: "compare candidate events
against manually marked gestures").

marks.csv: one row per real gesture, columns start_ms, end_ms, arm (left / right / both).
Mark them by watching the video (e.g. with show_events.py or any player that shows the time).

A detected gesture matches a marked one when they overlap in time by at least MIN_OVERLAP of the
shorter one. Each marked gesture can be matched once.

Run:  python check_gestures.py path/to/gesture_events.csv path/to/marks.csv
"""
import csv
import sys

MIN_OVERLAP = 0.3


def read(path):
    with open(path, newline="") as file:
        return [{"start": float(r["start_ms"]), "end": float(r["end_ms"]), "arm": r["arm"]}
                for r in csv.DictReader(file)]


def overlap(a, b):
    shared = min(a["end"], b["end"]) - max(a["start"], b["start"])
    shorter = min(a["end"] - a["start"], b["end"] - b["start"])
    return shared / shorter if shorter > 0 else 0.0


def main():
    if len(sys.argv) != 3:
        raise SystemExit(__doc__)
    found, marks = read(sys.argv[1]), read(sys.argv[2])
    used = set()
    hits, same_arm = 0, 0
    for g in found:
        best, best_j = 0.0, None
        for j, m in enumerate(marks):
            if j not in used and overlap(g, m) > best:
                best, best_j = overlap(g, m), j
        if best_j is not None and best >= MIN_OVERLAP:
            used.add(best_j)
            hits += 1
            same_arm += g["arm"] == marks[best_j]["arm"]
            g["match"] = marks[best_j]
    precision = hits / len(found) if found else 0.0
    recall = hits / len(marks) if marks else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    print(f"Marked: {len(marks)}, detected: {len(found)}, matched: {hits}")
    print(f"Precision {precision:.2f}  Recall {recall:.2f}  F1 {f1:.2f}")
    print(f"Arm correct in {same_arm} of {hits} matches")
    for j, m in enumerate(marks):
        if j not in used:
            print(f"  missed: {m['start'] / 1000:.1f}-{m['end'] / 1000:.1f} s {m['arm']}")
    for g in found:
        if "match" not in g:
            print(f"  extra:  {g['start'] / 1000:.1f}-{g['end'] / 1000:.1f} s {g['arm']}")


if __name__ == "__main__":
    main()
