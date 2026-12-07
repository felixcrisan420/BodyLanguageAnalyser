import csv
import os
from itertools import combinations
from pathlib import Path

import numpy as np

import project

RESULTS = project.RESULTS  # label sheets: data/results/<persona>/<talk>/labels_<rater>.csv
CHANNELS = {  # the body channel includes the gesture features: they come from the same pose tracks (paper, section 1)
    "body": ["body_windows.csv", "gesture/gesture_windows.csv"],
    "face": ["face/face_windows.csv"],
    "voice": ["voice/voice_windows.csv"],
}
INFO = {  # also trained and shown, for information only: the paper's test compares the three channels above
    "body without gestures": ["body_windows.csv"],
    "gestures only": ["gesture/gesture_windows.csv"],
}
MAJORITY = 0.5  # a window is emphasis when more than this share of its raters marked it
MIN_RATERS = 2  # talks with fewer label sheets are left out
VALIDATION = []  # speakers (persona IDs) that choose the strongest single channel, [] = automatic
TEST = []  # speakers held out for the final comparison, [] = automatic
STEPS = 3000  # training steps of the logistic regression
RATE = 0.1  # learning rate
PENALTY = 0.01  # keeps the weights small, there are many features (88 eGeMAPS alone)
BOOTSTRAP = 2000  # resamples of the test speakers for the uncertainty interval
SEED = 1
KEY = {"recording_id", "start_ms", "end_ms"}


def read(path):
    with open(path, newline="", encoding="utf-8-sig") as file:
        lines = file.read().splitlines()
    header = lines[0] if lines else ""
    separator = ";" if header.count(";") > header.count(",") else ","  # Excel saves ; with a Romanian list separator
    return list(csv.DictReader(lines, delimiter=separator))


def number(text):
    try:
        return float(text)
    except (TypeError, ValueError):
        return np.nan


def clock(ms):
    seconds = int(ms // 1000)
    return f"{seconds // 60:02d}:{seconds % 60:02d}"


def make_sheet(folder, rater):
    """One row per window of the talk, to fill in while watching it with sound: 1 = emphasis, blank = none."""
    folder = Path(folder)
    windows = read(folder / "body_windows.csv")
    path = folder / f"labels_{rater}.csv"
    with open(path, "w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(["recording_id", "start_ms", "end_ms", "time", "emphasis"])
        for row in windows:
            start = int(float(row["start_ms"]))
            writer.writerow([row["recording_id"], start, int(float(row["end_ms"])), clock(start), ""])
    return path


def read_labels(folder):
    """Starts of the windows every rater saw, and a raters x windows array of 0/1."""
    sheets = sorted(Path(folder).glob("labels_*.csv"))
    marks = []
    for sheet in sheets:
        marks.append({int(float(row["start_ms"])): int(row["emphasis"].strip() == "1") for row in read(sheet)})
    starts = sorted(set.intersection(*(set(m) for m in marks))) if marks else []
    return starts, np.array([[m[s] for s in starts] for m in marks]), [s.stem[len("labels_"):] for s in sheets]


def kappa(first, second):
    agree = np.mean(first == second)
    chance = np.mean(first) * np.mean(second) + np.mean(1 - first) * np.mean(1 - second)
    return 1.0 if chance == 1 else (agree - chance) / (1 - chance)


def read_features(folder, files):
    """{start_ms: {column: value}} from the channel's windows files (missing files give no columns)."""
    rows = {}
    for name in files:
        path = Path(folder) / name
        if not path.exists():
            continue
        for row in read(path):
            start = int(float(row["start_ms"]))
            rows.setdefault(start, {}).update({k: number(v) for k, v in row.items() if k not in KEY})
    return rows


def collect():
    talks = []
    folders = sorted({path.parent for path in Path(RESULTS).glob("*/*/labels_*.csv")})
    for folder in folders:
        starts, ratings, raters = read_labels(folder)
        if len(raters) < MIN_RATERS:
            print(f"  {folder.parent.name}/{folder.name}: only {len(raters)} label sheet(s), left out "
                  f"(needs {MIN_RATERS})")
            continue
        talks.append({"speaker": folder.parent.name, "talk": folder.name, "starts": starts, "ratings": ratings,
                      "raters": raters, "labels": (ratings.mean(axis=0) > MAJORITY).astype(int),
                      "features": {name: read_features(folder, files) for name, files in {**CHANNELS, **INFO}.items()}})
    return talks


def matrix(talks, channel):
    columns = sorted({c for talk in talks for row in talk["features"][channel].values() for c in row})
    rows = []
    for talk in talks:
        features = talk["features"][channel]
        rows += [[features.get(s, {}).get(c, np.nan) for c in columns] for s in talk["starts"]]
    return np.array(rows, dtype=float).reshape(len(rows), len(columns)), columns


def scale(train, other):
    """Standardise with the training windows only; a missing value becomes the training mean (0)."""
    usable = ~np.isnan(train).all(axis=0)
    train, other = train[:, usable], other[:, usable]
    mean = np.nanmean(train, axis=0)
    spread = np.nanstd(train, axis=0)
    keep = spread > 0
    train = (train[:, keep] - mean[keep]) / spread[keep]
    other = (other[:, keep] - mean[keep]) / spread[keep]
    return np.nan_to_num(train), np.nan_to_num(other)


def fit(x, y):
    """Logistic regression by gradient descent, both classes weighted equally (emphasis is rare)."""
    weights = np.zeros(x.shape[1])
    bias = 0.0
    share = np.where(y == 1, len(y) / (2 * max(y.sum(), 1)), len(y) / (2 * max((1 - y).sum(), 1)))
    for _ in range(STEPS):
        chance = 1 / (1 + np.exp(-np.clip(x @ weights + bias, -30, 30)))
        error = (chance - y) * share
        weights -= RATE * (x.T @ error / len(y) + PENALTY * weights)
        bias -= RATE * error.mean()
    return weights, bias


def predict(model, x):
    weights, bias = model
    return (x @ weights + bias > 0).astype(int)


def macro_f1(truth, found):
    scores = []
    for kind in (1, 0):
        right = np.sum((found == kind) & (truth == kind))
        wrong = np.sum((found == kind) & (truth != kind))
        missed = np.sum((found != kind) & (truth == kind))
        scores.append(1.0 if right + wrong + missed == 0 else 2 * right / (2 * right + wrong + missed))
    return float(np.mean(scores))


def split(speakers):
    test = TEST or speakers[-max(1, len(speakers) // 3):]  # automatic: the last third (at least one) is held out
    validation = VALIDATION or [s for s in speakers if s not in test][-1:]
    train = [s for s in speakers if s not in test and s not in validation]
    return train, validation, test


def write_results(rows):
    path = Path(RESULTS) / "emphasis.csv"
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(["model", "split", "speakers", "windows", "macro_f1"])
        writer.writerows(rows)
    return path


def main():
    os.chdir(project.ROOT)
    talks = collect()
    if not talks:
        print(f"No talk has label sheets from {MIN_RATERS} or more raters yet. For each talk: 'Label sheet...' in the app,")
        print("one sheet per rater. Each rater")
        print("watches the talk with sound and writes 1 in the emphasis column of the seconds they perceive as emphasis.")
        return False

    print("Agreement between raters:")
    for talk in talks:
        pairs = list(combinations(range(len(talk["raters"])), 2))
        agree = np.mean([np.mean(talk["ratings"][a] == talk["ratings"][b]) for a, b in pairs])
        kappas = np.mean([kappa(talk["ratings"][a], talk["ratings"][b]) for a, b in pairs])
        print(f"  {talk['speaker']}/{talk['talk']}: {len(talk['raters'])} raters, {len(talk['starts'])} windows, "
              f"agreement {agree:.0%}, Cohen's kappa {kappas:.2f}, emphasis in {talk['labels'].mean():.0%}")

    speakers = sorted({talk["speaker"] for talk in talks})
    train_speakers, validation_speakers, test_speakers = split(speakers)
    if not train_speakers or not validation_speakers or not test_speakers:
        print(f"Speakers with labels: {', '.join(speakers)}. The test needs at least 3 speakers "
              "(training, validation and test each need their own).")
        return False
    print(f"Training: {', '.join(train_speakers)}   validation: {', '.join(validation_speakers)}   "
          f"test: {', '.join(test_speakers)}")

    labels = np.concatenate([talk["labels"] for talk in talks])
    owner = np.concatenate([[talk["speaker"]] * len(talk["starts"]) for talk in talks])
    train = np.isin(owner, train_speakers)
    validation = np.isin(owner, validation_speakers)
    test = np.isin(owner, test_speakers)
    if labels[train].min() == labels[train].max():
        print("The training speakers' labels are all the same class, so no model can be trained yet.")
        return False

    data = {}
    for channel in CHANNELS:
        x, columns = matrix(talks, channel)
        missing = [f"{t['speaker']}/{t['talk']}" for t in talks if not t["features"][channel]]
        if missing:
            print(f"  {channel}: no features for {', '.join(missing)} (not analysed), they count as average values")
        data[channel] = x
    data["combined"] = np.hstack([data[channel] for channel in CHANNELS])
    for name in INFO:
        data[name] = matrix(talks, name)[0]

    rows = []
    found = {}
    for name in list(CHANNELS) + ["combined"] + list(INFO):
        x = data[name]
        if x.shape[1] == 0:
            print(f"  {name}: no features at all, skipped")
            continue
        x_train, x_rest = scale(x[train], x)
        if x_train.shape[1] == 0:
            print(f"  {name}: no usable features in the training windows, skipped")
            continue
        model = fit(x_train, labels[train])
        found[name] = predict(model, x_rest)
        for part, mask, who in [("validation", validation, validation_speakers), ("test", test, test_speakers)]:
            rows.append([name, part, " ".join(who), int(mask.sum()), round(macro_f1(labels[mask], found[name][mask]), 4)])

    singles = [name for name in CHANNELS if name in found]
    if not singles or "combined" not in found:
        print("Not enough features to compare the channels.")
        return False
    best = max(singles, key=lambda name: macro_f1(labels[validation], found[name][validation]))
    for name in singles:
        print(f"  {name:8s} validation macro-F1 {macro_f1(labels[validation], found[name][validation]):.3f}")
    print(f"Strongest single channel on the validation speakers: {best}")
    for name in INFO:
        if name in found:
            print(f"  {name}: validation macro-F1 {macro_f1(labels[validation], found[name][validation]):.3f}, "
                  f"test {macro_f1(labels[test], found[name][test]):.3f} (for information, not part of the test)")

    def difference(mask):
        return macro_f1(labels[mask], found["combined"][mask]) - macro_f1(labels[mask], found[best][mask])

    delta = difference(test)
    print(f"Test macro-F1: combined {macro_f1(labels[test], found['combined'][test]):.3f}, "
          f"{best} {macro_f1(labels[test], found[best][test]):.3f}, difference {delta:+.3f}")
    for speaker in test_speakers:
        print(f"  {speaker}: difference {difference(owner == speaker):+.3f}")

    random = np.random.default_rng(SEED)
    resampled = []
    for _ in range(BOOTSTRAP):
        chosen = random.choice(test_speakers, size=len(test_speakers), replace=True)
        resampled.append(difference(np.concatenate([np.flatnonzero(owner == s) for s in chosen])))
    low, high = np.percentile(resampled, [2.5, 97.5])
    print(f"95% interval over test speakers: {low:+.3f} to {high:+.3f}")
    if len(test_speakers) < 2:
        print("With one test speaker the interval has no spread, so there is no conclusion yet: put more speakers in TEST.")
    elif low > 0:
        print("The combined model is better on held-out speakers: this supports H1.")
    else:
        print("The interval includes 0 or less: H0 (no improvement) cannot be rejected with these speakers.")

    rows.append([f"combined - {best}", "test", " ".join(test_speakers), int(test.sum()), round(delta, 4)])
    rows.append(["interval_low", "test", " ".join(test_speakers), int(test.sum()), round(low, 4)])
    rows.append(["interval_high", "test", " ".join(test_speakers), int(test.sum()), round(high, 4)])
    print(f"Saved in: {write_results(rows)}")
    return True


if __name__ == "__main__":
    main()
