"""Per underlying per day: close, HV 10 / 20, India VIX, ATM IV, IV rank / percentile, VRP (daily_metrics)."""

import numpy as np
import pandas as pd

from database import read


# The last 1-minute close of each day, by date.
def _daily_close(underlying: str, instrument_type: str) -> pd.Series:
    return read("""
        select distinct on (day) day as date, close::float8 as close
        from (
            select (c.ts at time zone 'Asia/Kolkata')::date as day, c.ts, c.close
            from candles_1m c
            join instruments i on i.id = c.instrument_id
            where i.underlying = :u and i.type = :t
        ) x
        order by day, ts desc
    """, u=underlying, t=instrument_type).set_index("date")["close"]


def daily_metrics(underlying: str) -> pd.DataFrame:
    close = _daily_close(underlying, "INDEX")
    if close.empty:
        return pd.DataFrame()

    # Nearest expiry's ATM IV at 15:25, skipping expiry day itself (IV is unstable at expiry)
    atm_iv = read("""
        select distinct on (day) day as date, atm_iv
        from (
            select (ts at time zone 'Asia/Kolkata')::date as day, expiry, ts, atm_iv
            from chain_metrics_1m
            where underlying = :u and atm_iv is not null
                and (ts at time zone 'Asia/Kolkata')::time <= '15:25'
        ) x
        where expiry > day
        order by day, expiry, ts desc
    """, u=underlying).set_index("date")["atm_iv"]

    out = pd.DataFrame({"close": close})
    log_ret = np.log(out["close"]).diff()
    out["hv_10"] = log_ret.rolling(10).std() * np.sqrt(252)
    out["hv_20"] = log_ret.rolling(20).std() * np.sqrt(252)
    out["vix_close"] = _daily_close("NIFTY", "VIX")         # India VIX is stored under NIFTY
    out["atm_iv"] = atm_iv

    window = out["atm_iv"].rolling(252, min_periods=20)
    lo, hi = window.min(), window.max()
    out["iv_rank"] = (out["atm_iv"] - lo) / (hi - lo)
    out["iv_percentile"] = window.apply(lambda x: (x[:-1] < x[-1]).mean(), raw=True)
    out["vrp"] = out["atm_iv"] - out["hv_20"]

    out = out.replace([np.inf, -np.inf], np.nan).reset_index(names="date")
    out.insert(0, "underlying", underlying)
    return out.round({"close": 2, "vix_close": 2})
