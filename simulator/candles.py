"""5 / 15-minute bars from 1-minute data, and candle patterns.

Bars are aligned to the 09:15 open (a 5-minute bar covers 09:15-09:19, 09:20-09:24 ...)
and indexed by their first minute, as on a chart. Volume (summed) and OI (last) are kept
when the 1-minute bars have them (futures). A bar is complete once its last minute
has closed (09:19 for the 09:15 bar); completed() keeps only those.

Patterns take any bars (open, high, low, close) and return a True / False Series: the
value at a bar uses only that bar and the ones before it.

Usage:
    from simulator import candles
    b5 = candles.resample(bars1, 5)
    b5 = candles.completed(b5, now, 5)
    candles.hammer(b5).iloc[-1]          # is the last completed bar a hammer?
"""

import numpy as np
import pandas as pd

SESSION_OPEN = pd.Timedelta(hours=9, minutes=15)      # 09:15 IST, from midnight
COLUMNS = ["open", "high", "low", "close"]


# N-minute bars from 1-minute bars (one or more days), indexed by each bar's first minute.
def resample(bars1: pd.DataFrame, minutes: int) -> pd.DataFrame:
    extra = [c for c in ("volume", "oi") if c in bars1]
    if bars1.empty:
        return pd.DataFrame(columns=COLUMNS + extra, index=bars1.index[:0], dtype=float)
    day_open = bars1.index.normalize() + SESSION_OPEN
    size = pd.Timedelta(minutes=minutes)
    start = day_open + ((bars1.index - day_open) // size) * size
    g = bars1.groupby(start)
    out = pd.DataFrame({
        "open": g["open"].first(), "high": g["high"].max(), "low": g["low"].min(),
        "close": g["close"].last()
    })
    if "volume" in extra:
        out["volume"] = g["volume"].sum()
    if "oi" in extra:
        out["oi"] = g["oi"].last()
    out.index.name = "ts"
    return out


# The bars whose last minute is at or before `now`.
def completed(bars: pd.DataFrame, now: pd.Timestamp, minutes: int) -> pd.DataFrame:
    return bars[bars.index + pd.Timedelta(minutes=minutes - 1) <= now]


# (body, range, upper wick, lower wick) of each bar.
def _shape(b: pd.DataFrame):
    o, h, l, c = b["open"], b["high"], b["low"], b["close"]
    body = (c - o).abs()
    upper = h - np.maximum(o, c)
    lower = np.minimum(o, c) - l
    return body, h - l, upper, lower


# Long lower wick (>= wick x the body), small upper wick (<= max_upper x the range) and a
# real body (>= min_body x the range, so a doji isn't a hammer).
def hammer(b: pd.DataFrame, wick: float = 2.0, max_upper: float = 0.25, min_body: float = 0.05) -> pd.Series:
    body, rng, upper, lower = _shape(b)
    return (rng > 0) & (lower >= wick * body) & (upper <= max_upper * rng) & (body >= min_body * rng)


# A hammer upside down: long upper wick, small lower wick.
def shooting_star(b: pd.DataFrame, wick: float = 2.0, max_lower: float = 0.25, min_body: float = 0.05) -> pd.Series:
    body, rng, upper, lower = _shape(b)
    return (rng > 0) & (upper >= wick * body) & (lower <= max_lower * rng) & (body >= min_body * rng)


# A rising bar whose body covers the previous falling bar's body.
def bullish_engulfing(b: pd.DataFrame) -> pd.Series:
    o, c = b["open"], b["close"]
    po, pc = o.shift(1), c.shift(1)
    return (pc < po) & (c > o) & (o <= pc) & (c >= po) & ((c - o) > (po - pc))


# A falling bar whose body covers the previous rising bar's body.
def bearish_engulfing(b: pd.DataFrame) -> pd.Series:
    o, c = b["open"], b["close"]
    po, pc = o.shift(1), c.shift(1)
    return (pc > po) & (c < o) & (o >= pc) & (c <= po) & ((o - c) > (pc - po))


# High and low within the previous bar's (and not identical to it).
def inside_bar(b: pd.DataFrame) -> pd.Series:
    ph, pl = b["high"].shift(1), b["low"].shift(1)
    return (b["high"] <= ph) & (b["low"] >= pl) & ((b["high"] < ph) | (b["low"] > pl))


# Open and close almost equal: body <= body_pct x the range.
def doji(b: pd.DataFrame, body_pct: float = 0.1) -> pd.Series:
    body, rng, _, _ = _shape(b)
    return (rng > 0) & (body <= body_pct * rng)


# Range strictly narrower than each of the previous n - 1 bars (NR7; n=4 gives NR4).
def nr7(b: pd.DataFrame, n: int = 7) -> pd.Series:
    rng = b["high"] - b["low"]
    before = rng.shift(1).rolling(n - 1)
    return (rng < before.min()) & before.count().eq(n - 1)
