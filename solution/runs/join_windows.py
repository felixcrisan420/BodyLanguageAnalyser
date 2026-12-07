"""Puts the 1 s windows of all four components in one table (input for the emphasis model).

  python join_windows.py --body <body_windows.csv> [--gesture ...] [--voice ...] [--face ...] --output all.csv

Left join from the body windows (the video timeline) on recording_id, start_ms, end_ms, as Adrian's
README suggests: a second without audio or face stays in the table with blanks.
A column name used by two files gets the component's name in front.
"""
import argparse
import csv
from pathlib import Path

KEY = ("recording_id", "start_ms", "end_ms")


def read(path):
    with Path(path).open(encoding="utf-8-sig", newline="") as file:
        return list(csv.DictReader(file))


def key(row):
    return row["recording_id"], int(float(row["start_ms"])), int(float(row["end_ms"]))


def join(tables, output):
    """tables = [(name, rows), ...] with the body first: its windows are the video timeline."""
    header, seen, parts = list(KEY), set(KEY), []
    for name, rows in tables:
        columns = [c for c in (rows[0] if rows else {}) if c not in KEY]
        renamed = [c if c not in seen else f"{name}_{c}" for c in columns]
        header += renamed
        seen.update(renamed)
        parts.append((columns, {key(r): r for r in rows}))
        print(f"{name}: {len(rows)} windows")

    body_rows = tables[0][1]
    with Path(output).open("w", encoding="utf-8", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(header)
        for row in body_rows:
            k = key(row)
            line = list(k)
            for columns, lookup in parts:
                match = lookup.get(k, {})
                line += [match.get(c, "") for c in columns]
            writer.writerow(line)
    missing = {name: sum(key(r) not in parts[i][1] for r in body_rows) for i, (name, _) in enumerate(tables)}
    print(f"Saved {output}: {len(body_rows)} windows, {len(header)} columns")
    for name, count in missing.items():
        if count:
            print(f"  {name}: {count} windows have no row (blank), check the recording_id and timestamps")
    return len(body_rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--body", type=Path, required=True)
    for name in ("gesture", "voice", "face"):
        parser.add_argument(f"--{name}", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    tables = [("body", read(args.body))]
    tables += [(name, read(getattr(args, name))) for name in ("gesture", "voice", "face") if getattr(args, name)]
    join(tables, args.output)


if __name__ == "__main__":
    main()
