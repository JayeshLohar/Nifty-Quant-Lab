"""Nifty 50, Sensex and India VIX: 1-minute candles, and the official daily OHLC (index_daily)."""

from datetime import date

import pandas as pd
from sqlalchemy import text

from database import engine, upsert

from .client import CANDLE_COLUMNS, UNDERLYINGS, VIX, Upstox
from .store import ensure_instrument, ist_day, missing_ranges, save_candles


# 1-minute candles of both indices and India VIX; only the days not stored yet.
def backfill_index(api: Upstox, from_date: date, to_date: date):
    targets = [
        dict(underlying=u, type="INDEX", trading_symbol=cfg["symbol"], upstox_key=cfg["key"])
        for u, cfg in UNDERLYINGS.items()
    ]
    targets.append(dict(underlying=VIX["underlying"], type="VIX", trading_symbol=VIX["symbol"], upstox_key=VIX["key"]))

    for target in targets:
        with engine.begin() as conn:
            instrument_id = ensure_instrument(conn, **target).id
            first_ts, last_ts = conn.execute(text(
                "select min(ts), max(ts) from candles_1m where instrument_id = :id"
            ), {"id": instrument_id}).one()

        for start, end in missing_ranges(from_date, to_date, ist_day(first_ts), ist_day(last_ts)):
            print(f"{target['trading_symbol']}: {start} -> {end}")
            n = save_candles(instrument_id, api.candles_1m(target["upstox_key"], start, end))
            print(f"  {n} candles")


# Official daily OHLC per index into index_daily (2 requests); re-running overwrites.
def backfill_index_daily(api: Upstox, from_date: date, to_date: date):
    for underlying, cfg in UNDERLYINGS.items():
        df = pd.DataFrame(api.index_candles_1d(cfg["key"], from_date, to_date), columns=CANDLE_COLUMNS)
        df["date"] = pd.to_datetime(df["ts"].str[:10]).dt.date
        df["underlying"] = underlying
        n = upsert("index_daily", df[["underlying", "date", "open", "high", "low", "close"]], ["underlying", "date"])
        print(f"{cfg['symbol']}: {n} daily candles")
