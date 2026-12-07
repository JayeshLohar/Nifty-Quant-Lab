"""Postgres reads for the daily model: one function per input, each indexed by date (a pandas Timestamp)."""

import pandas as pd

from database import read


def _by_date(df: pd.DataFrame) -> pd.DataFrame:
    df["date"] = pd.to_datetime(df["date"])
    return df.set_index("date").sort_index()


# Official daily OHLC of the index, with its count of 1-minute bars (null before the 1-minute data starts).
def index_daily(underlying: str, first_date) -> pd.DataFrame:
    return _by_date(read("""
        select d.date, d.open::float8 as open, d.high::float8 as high, d.low::float8 as low,
            d.close::float8 as close, m.minutes
        from index_daily d
        left join (
            select (c.ts at time zone 'Asia/Kolkata')::date as date, count(*) as minutes
            from candles_1m c
            join instruments i on i.id = c.instrument_id
            where i.underlying = :u and i.type = 'INDEX'
                and (c.ts at time zone 'Asia/Kolkata')::time between '09:15' and '15:29'
            group by 1
        ) m on m.date = d.date
        where d.underlying = :u and d.date >= :first
    """, u=underlying, first=first_date))


# The close of each day's last 1-minute bar from 09:15 up to `until` (HH:MM, the bar's open time).
def minute_close(underlying: str, instrument_type: str, until: str) -> pd.Series:
    return _by_date(read("""
        select distinct on (day) day as date, close::float8 as close
        from (
            select (c.ts at time zone 'Asia/Kolkata')::date as day, c.ts, c.close
            from candles_1m c
            join instruments i on i.id = c.instrument_id
            where i.underlying = :u and i.type = :t
                and (c.ts at time zone 'Asia/Kolkata')::time between '09:15' and :until
        ) x
        order by day, ts desc
    """, u=underlying, t=instrument_type, until=until))["close"]


# Each day's 1-minute bars of the index from 09:15 up to `last_bar` (HH:MM, the bar's open time),
# several rows per date: ts, open, high, low, close.
def opening_bars(underlying: str, last_bar: str) -> pd.DataFrame:
    return _by_date(read("""
        select (c.ts at time zone 'Asia/Kolkata')::date as date, c.ts,
            c.open::float8 as open, c.high::float8 as high, c.low::float8 as low, c.close::float8 as close
        from candles_1m c
        join instruments i on i.id = c.instrument_id
        where i.underlying = :u and i.type = 'INDEX'
            and (c.ts at time zone 'Asia/Kolkata')::time between '09:15' and :last_bar
    """, u=underlying, last_bar=last_bar))


# PCR (OI) of the nearest expiry at each day's last chain minute up to `until`. With
# include_expiring false the expiry ending that day is skipped (at the close, the chain that
# carries into the next day).
def pcr(underlying: str, until: str, include_expiring: bool) -> pd.Series:
    if include_expiring:
        expiry_rule = "expiry >= day"
    else:
        expiry_rule = "expiry > day"
    return _by_date(read(f"""
        select distinct on (day) day as date, pcr_oi
        from (
            select (ts at time zone 'Asia/Kolkata')::date as day, expiry, ts, pcr_oi
            from chain_metrics_1m
            where underlying = :u and pcr_oi is not null
                and (ts at time zone 'Asia/Kolkata')::time <= :until
        ) x
        where {expiry_rule}
        order by day, expiry, ts desc
    """, u=underlying, until=until))["pcr_oi"]


# Every option expiry stored for the underlying.
def expiries(underlying: str) -> set[pd.Timestamp]:
    df = read("""
        select distinct expiry
        from instruments
        where underlying = :u and type in ('CE', 'PE')
    """, u=underlying)
    return set(pd.to_datetime(df["expiry"]))


# global_daily per symbol (open, close by date), without the weekend rows: no market here trades
# on a weekend, so those are Yahoo's quote snapshots, not sessions.
def global_daily() -> dict[str, pd.DataFrame]:
    df = _by_date(read("select symbol, date, open::float8 as open, close::float8 as close from global_daily"))
    df = df[df.index.dayofweek < 5]
    return {symbol: rows[["open", "close"]] for symbol, rows in df.groupby("symbol")}
