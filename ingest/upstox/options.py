"""Expired Nifty / Sensex options: the last trading days before each expiry, strikes around the spot."""

from datetime import date

from sqlalchemy import text

from database import engine

from .client import UNDERLYINGS, Upstox
from .store import ensure_instrument, mark_fetched, save_candles


# The last `days` trading days up to the expiry, from the stored spot candles.
def _trading_days(conn, underlying: str, expiry: date, days: int) -> list[date]:
    rows = conn.execute(text("""
        select distinct (c.ts at time zone 'Asia/Kolkata')::date as day
        from candles_1m c
        join instruments i on i.id = c.instrument_id
        where i.underlying = :u and i.type = 'INDEX'
            and c.ts <  (:expiry + 1)::timestamp at time zone 'Asia/Kolkata'
            and c.ts >= (:expiry - :lookback)::timestamp at time zone 'Asia/Kolkata'
        order by day desc
        limit :days
    """), {"u": underlying, "expiry": expiry, "lookback": days * 3 + 10, "days": days}).scalars().all()
    return sorted(rows)


def _spot_range(conn, underlying: str, start: date, end: date) -> tuple[float, float]:
    low, high = conn.execute(text("""
        select min(c.low), max(c.high)
        from candles_1m c
        join instruments i on i.id = c.instrument_id
        where i.underlying = :u and i.type = 'INDEX'
            and c.ts >= (:start)::timestamp at time zone 'Asia/Kolkata'
            and c.ts <  (:end + 1)::timestamp at time zone 'Asia/Kolkata'
    """), {"u": underlying, "start": start, "end": end}).one()
    return float(low), float(high)


# For each expiry: every strike within `strikes` steps of the spot's range over its last
# `days` trading days, candles over those days. Contracts already fetched are skipped.
def backfill_options(api: Upstox, underlying: str, from_date: date, to_date: date, days: int, strikes: int):
    cfg = UNDERLYINGS[underlying]
    expiries = [e for e in api.expired_expiries(cfg["key"]) if from_date <= e <= to_date and e < date.today()]
    print(f"{underlying}: {len(expiries)} expiries from {from_date}")

    for n, expiry in enumerate(expiries, 1):
        with engine.connect() as conn:
            window = _trading_days(conn, underlying, expiry, days)
            if not window:
                raise RuntimeError(
                    f"No {underlying} spot candles around {expiry}; "
                    "run `python ingest/upstox/backfill.py index` first"
                )
            low, high = _spot_range(conn, underlying, window[0], window[-1])

        k_min = low - strikes * cfg["step"]
        k_max = high + strikes * cfg["step"]
        contracts = [
            c for c in api.expired_option_contracts(cfg["key"], expiry)
            if c["instrument_type"] in ("CE", "PE") and k_min <= c["strike_price"] <= k_max
        ]
        to_fetch = _store_contracts(underlying, expiry, contracts)

        print(
            f"[{n}/{len(expiries)}] {underlying} {expiry}: {window[0]}..{window[-1]}, "
            f"strikes {k_min:.0f}-{k_max:.0f}, {len(contracts)} contracts, {len(to_fetch)} to fetch"
        )

        total = 0
        for instrument_id, key in to_fetch:
            total += save_candles(instrument_id, api.expired_candles_1m(key, window[0], expiry))
            mark_fetched(instrument_id)
        if to_fetch:
            print(f"  {total} candles")


# Add the expiry's contracts to instruments; returns (instrument_id, upstox_key) of those not fetched yet.
def _store_contracts(underlying: str, expiry: date, contracts: list[dict]) -> list[tuple[int, str]]:
    to_fetch = []
    with engine.begin() as conn:
        for c in contracts:
            row = ensure_instrument(
                conn, underlying=underlying, type=c["instrument_type"], expiry=expiry,
                strike=int(c["strike_price"]), lot_size=c["lot_size"],
                trading_symbol=c["trading_symbol"], upstox_key=c["instrument_key"]
            )
            if row.candles_fetched_at is None:
                to_fetch.append((row.id, c["instrument_key"]))
    return to_fetch
