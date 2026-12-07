"""Create the tables, function and view in schema.sql (the database itself must already exist).
Safe to re-run.

    python database/create_tables.py
"""

import argparse
from pathlib import Path

from database import engine, read

SCHEMA = Path(__file__).with_name("schema.sql")


def main():
    argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter).parse_args()

    # Run as one script on the raw connection: the function in it has semicolons in its
    # body, so it can't be split into statements
    raw = engine.raw_connection()
    try:
        with raw.driver_connection.cursor() as cur:
            cur.execute(SCHEMA.read_text())
        raw.driver_connection.commit()
    finally:
        raw.close()

    tables = read("select tablename from pg_tables where schemaname = 'public' order by tablename")
    print(f"Schema applied. Tables: {', '.join(tables['tablename'])}")


if __name__ == "__main__":
    main()
