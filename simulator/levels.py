"""Price levels for a trading day, from COMPLETED periods only.

for_day() uses only the daily bars before the day. swings() confirms a swing k bars after
it, from the bars it is given (which end at the current minute). The opening range and the
first candle exist only once their last minute has closed.

Names returned by for_day (None when there isn't enough history yet):
    pdh pdl pdc               previous day high / low / close
    h2 l2 h3 l3               2-day / 3-day high / low (the last 2 / 3 completed days)
    pwh pwl pwc               previous calendar week high / low / close
    pmh pml pmc               previous calendar month high / low / close
    pivot bc tc               central pivot range (CPR), tc >= bc
    cpr_width cpr_width_pct   tc - bc, and that as % of the pivot
    r1 r2 r3 s1 s2 s3         floor pivots

Usage:
    from simulator import levels
    lv = levels.for_day(market.daily, day)        # {"pdh": 24310.5, ...}
    levels.round_numbers(24037, 100)              # [23900, 24000, 24100, 24200]
    levels.opening_range(bars1, 15)               # (high, low) once 09:29 has closed, else None
    levels.swings(bars5, k=2)                     # confirmed swing highs / lows
"""

from datetime import date

import pandas as pd

from simulator.candles import SESSION_OPEN

NAMES = (
    "pdh", "pdl", "pdc", "h2", "l2", "h3", "l3", "pwh", "pwl", "pwc", "pmh", "pml", "pmc",
    "pivot", "bc", "tc", "cpr_width", "cpr_width_pct", "r1", "r2", "r3", "s1", "s2", "s3"
)
ROUND_STEPS = {"NIFTY": (100, 500), "SENSEX": (500, 1000)}     # minor / major round numbers


# High / low / close of the last calendar week ('W') or month ('M') that ended before `day`.
def _period(before: pd.DataFrame, day: date, freq: str) -> tuple[float, float, float] | None:
    periods = pd.to_datetime(before.index).to_period(freq)
    done = periods < pd.Period(day, freq=freq)
    if not done.any():
        return None
    last = before[periods == periods[done].max()]
    return float(last["high"].max()), float(last["low"].min()), float(last["close"].iloc[-1])


# Every level in NAMES for `day`, from the daily bars (open, high, low, close by date) before it.
def for_day(daily: pd.DataFrame, day: date) -> dict:
    out = dict.fromkeys(NAMES)
    before = daily[daily.index < day]
    if before.empty:
        return out
    h = float(before["high"].iloc[-1])
    l = float(before["low"].iloc[-1])
    c = float(before["close"].iloc[-1])
    out.update(pdh=h, pdl=l, pdc=c)
    if len(before) >= 2:
        out.update(h2=float(before["high"].iloc[-2:].max()), l2=float(before["low"].iloc[-2:].min()))
    if len(before) >= 3:
        out.update(h3=float(before["high"].iloc[-3:].max()), l3=float(before["low"].iloc[-3:].min()))
    for prefix, freq in (("pw", "W"), ("pm", "M")):
        hlc = _period(before, day, freq)
        if hlc:
            out.update({f"{prefix}h": hlc[0], f"{prefix}l": hlc[1], f"{prefix}c": hlc[2]})

    # CPR and floor pivots from the previous day
    pivot = (h + l + c) / 3
    mid = (h + l) / 2
    other = 2 * pivot - mid
    bc, tc = min(mid, other), max(mid, other)
    out.update(pivot=pivot, bc=bc, tc=tc, cpr_width=tc - bc, cpr_width_pct=(tc - bc) / pivot * 100)
    out.update(
        r1=2 * pivot - l, r2=pivot + (h - l), r3=h + 2 * (pivot - l),
        s1=2 * pivot - h, s2=pivot - (h - l), s3=l - 2 * (h - pivot)
    )
    return out


# The n multiples of `step` at or below the price and the n above it.
def round_numbers(price: float, step: float, n: int = 2) -> list[float]:
    below = (price // step) * step
    return [below + i * step for i in range(-n + 1, n + 1)]


# (high, low) of the first `minutes` 1-minute bars (09:15 onwards), once the last has closed.
def opening_range(bars1: pd.DataFrame, minutes: int = 15) -> tuple[float, float] | None:
    if bars1.empty:
        return None
    last = bars1.index[0].normalize() + SESSION_OPEN + pd.Timedelta(minutes=minutes - 1)
    if bars1.index[-1] < last:
        return None
    r = bars1[bars1.index <= last]
    return float(r["high"].max()), float(r["low"].min())


# (high, low) of the day's first completed N-minute bar (bars: today's completed bars).
def first_candle(bars: pd.DataFrame) -> tuple[float, float] | None:
    if bars.empty:
        return None
    return float(bars["high"].iloc[0]), float(bars["low"].iloc[0])


# Confirmed swing highs and lows in `bars`: columns kind ('high' / 'low'), price,
# indexed by the swing bar's ts.
#
# A bar is a swing high when its high is above the k bars before it and at least the k
# bars after it (lows mirrored). It needs those k later bars, so it is confirmed k bars
# after it and the last k bars can't be swings yet.
def swings(bars: pd.DataFrame, k: int = 2) -> pd.DataFrame:
    found = []
    for col, kind, sign in (("high", "high", 1), ("low", "low", -1)):
        x = bars[col] * sign
        before = x.shift(1).rolling(k).max()
        after = x[::-1].shift(1).rolling(k).max()[::-1]
        is_swing = (x > before) & (x >= after)
        found.append(pd.DataFrame({"kind": kind, "price": bars[col][is_swing]}))
    return pd.concat(found).sort_index()
