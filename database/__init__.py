"""Postgres: the connection, reads into DataFrames and bulk upserts. Tables: schema.sql."""

import io

import pandas as pd
from decouple import config
from sqlalchemy import create_engine, text

IST = "Asia/Kolkata"
UNDERLYINGS = ("NIFTY", "SENSEX")

engine = create_engine(config("APP_DB_URL"), pool_pre_ping=True)


# Run a query into a DataFrame; a `ts` column comes back as IST timestamps.
def read(sql: str, **params) -> pd.DataFrame:
    with engine.connect() as conn:
        df = pd.read_sql(text(sql), conn, params=params)
    if "ts" in df:
        df["ts"] = pd.to_datetime(df["ts"], utc=True).dt.tz_convert(IST)
    return df


# Insert the rows of df (fast, via COPY); a row whose key already exists is overwritten.
def upsert(table: str, df: pd.DataFrame, key_cols: list[str]) -> int:
    if df.empty:
        return 0

    columns = ", ".join(df.columns)
    keys = ", ".join(key_cols)
    updates = ", ".join(f"{c} = excluded.{c}" for c in df.columns if c not in key_cols)
    on_conflict = f"do update set {updates}" if updates else "do nothing"

    csv = io.StringIO()
    df.to_csv(csv, index=False, header=False, na_rep="")

    raw = engine.raw_connection()
    try:
        pg = raw.driver_connection
        with pg.cursor() as cur:
            cur.execute(f"create temp table _stage (like {table}) on commit drop")
            with cur.copy(f"copy _stage ({columns}) from stdin (format csv)") as copy:
                copy.write(csv.getvalue())
            cur.execute(
                f"insert into {table} ({columns}) select {columns} from _stage "
                f"on conflict ({keys}) {on_conflict}"
            )
        pg.commit()
    finally:
        raw.close()
    return len(df)
