import csv

import numpy as np

import arbee_body as ab
import project
import script_check

PERSONAS = []  # personas to use, [] = all with a script_check.csv (run Check script first)
SHUFFLES = 10000  # random time shifts; the smallest possible p is 1 / (SHUFFLES + 1)
SEED = 1
CHANNELS = ["body", "gestures", "face", "voice"]


def read(path):
    with open(path, newline="", encoding="utf-8") as file:
        return list(csv.DictReader(file))


def load(persona):
    folder = project.results_folder(persona, "scripted")
    start, end = ab.video_span(project.persona_file(persona, "scripted.mp4"))
    events = {channel: [] for channel in CHANNELS}
    for event in script_check.read_events(folder):
        if event["channel"] in events:
            events[event["channel"]].append((event["event"], event["start_ms"], event["end_ms"]))
    checks = []
    for step in read(project.persona_file(persona, "timeline.csv")):
        for channel, kinds in script_check.EXPECTED.get(step["event"], []):
            checks.append((channel, set(kinds), float(step["start_s"]) * 1000, float(step["end_s"]) * 1000))
    return {"start": start, "length": end - start, "events": events, "checks": checks}


def found(data, shifts):
    """Checks found per channel when each channel's events are moved by shifts[channel] ms, wrapping at the end."""
    counts = dict.fromkeys(CHANNELS, 0)
    for channel, kinds, start, end in data["checks"]:
        for kind, s, e in data["events"][channel]:
            if kind not in kinds:
                continue
            s2 = data["start"] + (s - data["start"] + shifts[channel]) % data["length"]
            if s2 < end and s2 + (e - s) > start:
                counts[channel] += 1
                break
    return counts


def main():
    chosen = PERSONAS or sorted(p.parent.parent.name for p in project.RESULTS.glob("*/scripted/script_check.csv"))
    people = [load(persona) for persona in chosen]
    observed = dict.fromkeys(CHANNELS, 0)
    for data in people:
        for channel, n in found(data, dict.fromkeys(CHANNELS, 0.0)).items():
            observed[channel] += n
    random = np.random.default_rng(SEED)
    null = {channel: np.zeros(SHUFFLES) for channel in CHANNELS}
    for i in range(SHUFFLES):
        for data in people:
            shifts = {channel: random.uniform(0, data["length"]) for channel in CHANNELS}
            for channel, n in found(data, shifts).items():
                null[channel][i] += n
    print(f"Instructed changes found against chance (events shifted at random, {SHUFFLES} times), "
          f"personas: {', '.join(chosen)}")
    rows = [(channel, observed[channel], null[channel]) for channel in CHANNELS]
    rows.append(("all", sum(observed.values()), sum(null.values())))
    for name, n, shuffled in rows:
        total = sum(c[0] == name or name == "all" for data in people for c in data["checks"])
        p = (1 + np.sum(shuffled >= n)) / (1 + SHUFFLES)
        print(f"  {name:9s} found {n} of {total}, by chance {shuffled.mean():.1f} "
              f"({np.percentile(shuffled, 2.5):.0f}-{np.percentile(shuffled, 97.5):.0f}), p = {p:.4f}")


if __name__ == "__main__":
    main()
