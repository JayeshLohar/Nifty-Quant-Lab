"""Per option per minute: the put-call-parity forward, IV and Greeks (option_metrics_1m).

Zero-volume option candles are filler rows in the Upstox data (OHLC copied from the
previous close, OI 0), so only minutes with a real trade get metrics: filler prices would
give stale IV / Greeks / forwards.
"""

from datetime import date

import numpy as np
import pandas as pd
from decouple import config

from database import IST, read
from metrics.greeks import greeks, implied_vol

RATE = float(config("RISK_FREE_RATE", default=0.065))
YEAR_SECONDS = 365 * 24 * 3600


# Forward per minute from put-call parity, F = K + e^(rT) * (C - P).
#
# Median over the 3 strikes nearest spot where both CE and PE traded that
# minute; falls back to spot * e^(rT) when none did.
def implied_forward(df: pd.DataFrame) -> pd.Series:
    pairs = df.pivot_table(index=["ts", "strike"], columns="type", values="close").dropna().reset_index()
    per_ts = df.drop_duplicates("ts").set_index("ts")[["spot", "time_to_expiry"]]
    pairs = pairs.join(per_ts, on="ts")

    pairs = pairs[(pairs["strike"] - pairs["spot"]).abs().groupby(pairs["ts"]).rank(method="first") <= 3]
    pairs["f"] = pairs["strike"] + np.exp(RATE * pairs["time_to_expiry"]) * (pairs["CE"] - pairs["PE"])

    fallback = per_ts["spot"] * np.exp(RATE * per_ts["time_to_expiry"])
    forward = pairs.groupby("ts")["f"].median().reindex(per_ts.index).fillna(fallback)
    return df["ts"].map(forward)


# Every traded option minute of one expiry with its spot, forward, IV and Greeks.
def option_metrics(underlying: str, expiry: date) -> pd.DataFrame:
    opts = read("""
        select c.instrument_id, i.strike, i.type, c.ts, c.close::float8 as close, c.volume, c.oi
        from candles_1m c
        join instruments i on i.id = c.instrument_id
        where i.underlying = :u and i.expiry = :e and i.type in ('CE', 'PE') and c.volume > 0
    """, u=underlying, e=expiry)
    if opts.empty:
        return opts

    spot = read("""
        select c.ts, c.close::float8 as spot
        from candles_1m c
        join instruments i on i.id = c.instrument_id
        where i.underlying = :u and i.type = 'INDEX' and c.ts between :a and :b
    """, u=underlying, a=opts["ts"].min(), b=opts["ts"].max())

    df = opts.merge(spot, on="ts", how="inner")

    # Candle close is the price at bar end; expiry is 15:30 IST on expiry day
    expires_at = pd.Timestamp(f"{expiry} 15:30", tz=IST)
    df["time_to_expiry"] = ((expires_at - df["ts"]).dt.total_seconds() - 60) / YEAR_SECONDS
    df = df[df["time_to_expiry"] > 0].reset_index(drop=True)

    df["forward"] = implied_forward(df)

    F, K, T = df["forward"].to_numpy(), df["strike"].to_numpy(float), df["time_to_expiry"].to_numpy()
    is_call = (df["type"] == "CE").to_numpy()
    df["iv"] = implied_vol(df["close"].to_numpy(), F, K, T, RATE, is_call)
    for name, values in greeks(F, K, T, RATE, df["iv"].to_numpy(), is_call).items():
        df[name] = values
    return df
