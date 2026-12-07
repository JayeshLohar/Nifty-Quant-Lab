"""Load the event calendar (events.csv) into the events table, replacing what's there.

events.csv is the source of truth: edit it, then re-run. Lines starting with # are
comments (a # elsewhere, e.g. in a description, is kept); quote a description that has a
comma. The old rows are replaced in one transaction, so a failed load changes nothing.

Usage:
    python ingest/events.py                  # load events.csv
    python ingest/events.py --file other.csv
"""

import argparse
import csv
from pathlib import Path

import pandas as pd
from sqlalchemy import text

from database import engine

DEFAULT_FILE = Path(__file__).with_name("events.csv")
HEADER = ["date", "kind", "description"]


# The events in the file, checked: 3 fields a row, ISO dates, no duplicate (date, kind).
def read_events(path: Path) -> pd.DataFrame:
    rows = []
    for n, line in enumerate(path.read_text().splitlines(), start=1):
        if not line.strip() or line.lstrip().startswith("#"):
            continue
        fields = next(csv.reader([line]))
        if len(fields) != 3:
            raise SystemExit(
                f"{path}:{n}: expected date,kind,description, got {len(fields)} fields "
                "(quote a description that has a comma)"
            )
        rows.append([f.strip() for f in fields])

    if not rows or rows[0] != HEADER:
        raise SystemExit(f"{path}: header must be date,kind,description")
    df = pd.DataFrame(rows[1:], columns=HEADER)
    try:
        df["date"] = pd.to_datetime(df["date"], format="%Y-%m-%d").dt.date
    except ValueError as e:
        raise SystemExit(f"{path}: {e}") from None

    dupes = df[df.duplicated(["date", "kind"], keep=False)]
    if not dupes.empty:
        raise SystemExit(f"{path}: duplicate (date, kind) rows:\n{dupes.to_string(index=False)}")
    return df


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    parser.add_argument("--file", type=Path, default=DEFAULT_FILE)
    args = parser.parse_args()

    df = read_events(args.file)
    # Plain inserts in the same transaction as the delete (database.upsert uses its own
    # connection, so a failure there would leave the table empty)
    with engine.begin() as conn:
        conn.execute(text("delete from events"))
        if len(df):
            conn.execute(
                text("insert into events (date, kind, description) values (:date, :kind, :description)"),
                df.to_dict("records")
            )

    counts = ", ".join(f"{kind} {n}" for kind, n in df["kind"].value_counts().items())
    print(f"{len(df)} events loaded from {args.file}" + (f" ({counts})" if counts else ""))


if __name__ == "__main__":
    main()
