"""Backfill 1-minute candles of Nifty 50, Sensex and India VIX from Kotak Neo into Postgres
(candles_1m), for the trading days that aren't stored yet (Upstox's 1-minute history starts in
January 2022).

- Only trading days with no candles stored are fetched and written; a stored day is never
  touched. The trading days come from index_daily, so run
  `python ingest/upstox/backfill.py index-daily --from <the same date>` first.
- The candles go to the same instruments as Upstox's, so everything reading candles_1m (the
  metrics, the daily model) uses them.
- Before writing, the last stored day is fetched from Kotak too and compared: Kotak's
  timestamps are lined up with the stored ones (bar open, IST; shifted a minute if Kotak's are
  a minute off) and the closes must match, or nothing is written.
- Only the 09:15-15:29 bars are kept, like Upstox's.
- Kotak keeps 5 years of 1-minute history: an earlier --from starts at the oldest day it has.
- Requests are paced by historical.py's LIMITS (1 a second, 30 a minute).

Usage:
    python ingest/kotak/backfill.py --from 2019-01-01                     # all three, up to today
    python ingest/kotak/backfill.py --from 2019-01-01 --to 2021-12-31 --only "India VIX"
"""

import argparse
import logging
from datetime import date, datetime, time, timedelta

import numpy as np
import pandas as pd

from database import IST, engine, read, upsert
from ingest.kotak.client import get_client
from ingest.kotak.historical import MAX_DAYS, fetch_historical
from ingest.upstox.client import UNDERLYINGS, VIX
from ingest.upstox.store import ensure_instrument

# Instrument name -> Kotak segment and index name (the name is the token for an index)
KOTAK = {
    "Nifty 50": ("nse_cm", "Nifty 50"),
    "SENSEX": ("bse_cm", "SENSEX"),
    "India VIX": ("nse_cm", "India VIX"),
}
FIRST_BAR, LAST_BAR = time(9, 15), time(15, 29)
CLOSE_TOLERANCE = 0.1           # index points: the same bar from both sources
MIN_MATCH = 0.9                 # share of the compared day's bars that must match
HISTORY_DAYS = 5 * 365          # Kotak: "fromDate cannot be older than 5 years" (365-day years: safely inside)


# The instruments as Upstox stores them (instruments row fields).
def targets() -> list[dict]:
    out = [
        dict(underlying=u, type="INDEX", trading_symbol=cfg["symbol"], upstox_key=cfg["key"])
        for u, cfg in UNDERLYINGS.items()
    ]
    out.append(dict(underlying=VIX["underlying"], type="VIX", trading_symbol=VIX["symbol"], upstox_key=VIX["key"]))
    return out


# The trading days of the underlying in [start, end], from index_daily.
def trading_days(underlying: str, start: date, end: date) -> list[date]:
    df = read("""
        select date
        from index_daily
        where underlying = :u and date between :start and :end
        order by date
    """, u=underlying, start=start, end=end)
    return list(pd.to_datetime(df["date"]).dt.date)


# The days (IST) the instrument has candles on.
def stored_days(instrument_id: int) -> set[date]:
    df = read("""
        select distinct (ts at time zone 'Asia/Kolkata')::date as day
        from candles_1m
        where instrument_id = :id
    """, id=instrument_id)
    return set(pd.to_datetime(df["day"]).dt.date)


# The missing trading days as (first, last) ranges to request: runs of consecutive trading days
# without candles, each at most max_days long.
def missing_runs(calendar: list[date], stored: set[date], max_days: int) -> list[tuple[date, date]]:
    runs, current = [], []
    for day in calendar:
        if day in stored:
            if current:
                runs.append(current)
                current = []
            continue
        if current and (day - current[0]).days >= max_days:
            runs.append(current)
            current = []
        current.append(day)
    if current:
        runs.append(current)
    return [(run[0], run[-1]) for run in runs]


# Kotak's 1-minute candles of [start, end] as candles_1m columns, ts in IST.
def kotak_candles(client, name: str, start: date, end: date) -> pd.DataFrame:
    segment, token = KOTAK[name]
    df = fetch_historical(client, segment, token, "1min", start, end)
    ts = df["timestamp"]
    if ts.dt.tz is None:
        ts = ts.dt.tz_localize(IST)
    out = pd.DataFrame({"ts": ts.dt.tz_convert(IST)})
    for column in ["open", "high", "low", "close"]:
        out[column] = df[column].astype(float)
    for column in ["volume", "oi"]:
        if column in df:
            out[column] = df[column].fillna(0).astype("int64")
        else:
            out[column] = 0
    return out


# Only the session's bars (09:15-15:29 bar opens).
def session_bars(df: pd.DataFrame) -> pd.DataFrame:
    bar = df["ts"].dt.time
    return df[(bar >= FIRST_BAR) & (bar <= LAST_BAR)]


# Share of the stored bars whose close Kotak's bar at the same time (after the shift) matches.
def match_share(stored: pd.DataFrame, kotak: pd.DataFrame, shift_minutes: int) -> float:
    shifted = kotak.assign(ts=kotak["ts"] + pd.to_timedelta(shift_minutes, unit="min"))
    joined = stored.merge(shifted, on="ts", suffixes=("", "_kotak"))
    matches = np.abs(joined["close"] - joined["close_kotak"]) <= CLOSE_TOLERANCE
    return float(matches.sum()) / len(stored)


# The minutes to add to Kotak's timestamps so they match the stored ones, from the last stored
# day before today; stops the run if no shift makes the closes agree.
def timestamp_shift(client, name: str, instrument_id: int, stored: set[date]) -> int:
    earlier = [d for d in stored if d < date.today()]
    if not earlier:
        print(f"  {name}: nothing stored to compare with; using Kotak's timestamps as they are")
        return 0
    day = max(earlier)
    start = datetime.combine(day, time(0, 0))
    stored_bars = read("""
        select ts, close::float8 as close
        from candles_1m
        where instrument_id = :id
            and ts >= (:start)::timestamp at time zone 'Asia/Kolkata'
            and ts < (:end)::timestamp at time zone 'Asia/Kolkata'
    """, id=instrument_id, start=start, end=start + timedelta(days=1))
    kotak = kotak_candles(client, name, day, day)
    if kotak.empty:
        raise SystemExit(f"{name}: Kotak returned no candles for {day} (stored: {len(stored_bars)}); check the name / segment in KOTAK")

    shares = {shift: match_share(stored_bars, kotak, shift) for shift in (0, -1, 1)}
    best = max(shares, key=shares.get)
    print(f"  {name}: compared {day} with the stored bars: {shares[best]:.0%} match (shift {best:+d} min)")
    if shares[best] < MIN_MATCH:
        print("  stored:\n" + stored_bars.head(5).to_string(index=False))
        print("  kotak:\n" + kotak.head(5).to_string(index=False))
        raise SystemExit(f"{name}: Kotak's candles don't match the stored ones; nothing written")
    return best


# One instrument: every missing trading day in [start, end] from Kotak into candles_1m.
def backfill(client, target: dict, start: date, end: date):
    name = target["trading_symbol"]
    with engine.begin() as conn:
        instrument_id = ensure_instrument(conn, **target).id
    stored = stored_days(instrument_id)
    calendar = trading_days(target["underlying"], start, end)
    runs = missing_runs(calendar, stored, MAX_DAYS["1min"])
    missing = sum(1 for d in calendar if d not in stored)
    print(f"{name}: {len(calendar)} trading days, {missing} without candles in {len(runs)} request(s)")
    if not runs:
        return

    shift = timestamp_shift(client, name, instrument_id, stored)
    total = 0
    for first, last in runs:
        try:
            df = kotak_candles(client, name, first, last)
        except RuntimeError as e:                       # Kotak refused this range: report, go on
            print(f"  {first} -> {last}: {str(e)[:200]}")
            continue
        df["ts"] = df["ts"] + pd.to_timedelta(shift, unit="min")
        df = session_bars(df)
        df = df[~df["ts"].dt.date.isin(stored)]          # never touch a stored day
        df.insert(0, "instrument_id", instrument_id)
        n = upsert("candles_1m", df.drop_duplicates("ts"), ["instrument_id", "ts"])
        total += n
        print(f"  {first} -> {last}: {n} candles")
    print(f"  {name}: {total} candles written")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    parser.add_argument("--from", dest="from_date", type=date.fromisoformat, required=True)
    parser.add_argument("--to", dest="to_date", type=date.fromisoformat, default=date.today())
    parser.add_argument("--only", choices=list(KOTAK), help="One instrument (default: all three)")
    args = parser.parse_args()

    start = args.from_date
    oldest = date.today() - timedelta(days=HISTORY_DAYS)
    if start < oldest:
        print(f"Kotak keeps 5 years of 1-minute history: starting at {oldest}, not {start}")
        start = oldest

    client = get_client()
    logging.getLogger("neo_api_client").setLevel(logging.CRITICAL)     # its errors are printed below, one line each
    started = datetime.now()
    for target in targets():
        if args.only and target["trading_symbol"] != args.only:
            continue
        backfill(client, target, start, args.to_date)
    print(f"Done in {datetime.now() - started}")


if __name__ == "__main__":
    main()
