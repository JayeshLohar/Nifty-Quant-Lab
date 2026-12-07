"""Writing Upstox instruments and candles into Postgres (shared by index, options and futures)."""

from datetime import date, datetime, timedelta
from zoneinfo import ZoneInfo

import pandas as pd
from sqlalchemy import text

from database import IST, engine, upsert

from .client import CANDLE_COLUMNS


# Upsert an instrument's 1-minute candles into candles_1m; returns the row count.
def save_candles(instrument_id: int, candles: list[list]) -> int:
    df = pd.DataFrame(candles, columns=CANDLE_COLUMNS)
    df.insert(0, "instrument_id", instrument_id)
    return upsert("candles_1m", df.drop_duplicates("ts"), ["instrument_id", "ts"])


# Insert the instrument if new; returns its (id, candles_fetched_at).
def ensure_instrument(conn, **fields):
    columns = ", ".join(fields)
    values = ", ".join(f":{k}" for k in fields)
    return conn.execute(text(f"""
        insert into instruments ({columns}) values ({values})
        on conflict (upstox_key) do update set lot_size = excluded.lot_size
        returning id, candles_fetched_at
    """), fields).one()


# Record that a contract's candles are complete, so re-runs skip it.
def mark_fetched(instrument_id: int):
    with engine.begin() as conn:
        conn.execute(text("update instruments set candles_fetched_at = now() where id = :id"), {"id": instrument_id})


def ist_day(ts: datetime | None) -> date | None:
    return ts.astimezone(ZoneInfo(IST)).date() if ts else None


# The parts of [start, end] still to fetch, given the first and last stored day (None: nothing
# stored yet): the days before the first stored one, and from the last stored day on (fetched
# again, so a partly stored day is completed).
def missing_ranges(start: date, end: date, first_day: date | None, last_day: date | None) -> list[tuple[date, date]]:
    if first_day is None:
        ranges = [(start, end)]
    else:
        ranges = [(start, first_day - timedelta(days=1)), (max(start, last_day), end)]
    return [(a, b) for a, b in ranges if a <= b]
