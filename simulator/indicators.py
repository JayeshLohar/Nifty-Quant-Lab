"""EMA, ATR, RSI and Supertrend on any bars (open, high, low, close), and the session VWAP
and its bands on bars with volume (the futures).

Each value uses only its bar and the bars before it, so it is the same whether computed
on the whole history or on the bars up to now. The context computes them on the bars up
to now (previous days included, as on a chart).

Usage:
    from simulator import indicators
    indicators.ema(bars["close"], 20)
    indicators.supertrend(bars, 10, 3.0)     # columns line, direction (+1 up / -1 down)
    indicators.vwap(fut_bars)                # session VWAP, reset each day
    indicators.vwap_bands(fut_bars, 2.0)     # columns vwap, upper, lower
"""

import numpy as np
import pandas as pd


def ema(x: pd.Series, n: int) -> pd.Series:
    return x.ewm(span=n, adjust=False, min_periods=n).mean()


# Wilder's moving average (TradingView's ta.rma): starts with the mean of the first n
# values, then each bar adds 1/n of the new value.
def _rma(x: pd.Series, n: int) -> pd.Series:
    out = pd.Series(np.nan, index=x.index)
    valid = np.flatnonzero(x.notna().to_numpy())
    if len(valid) < n:
        return out
    first = valid[0]
    seed = x.iloc[first:first + n].mean()
    rest = x.iloc[first + n:].reset_index(drop=True)
    smoothed = pd.concat([pd.Series([seed]), rest]).ewm(alpha=1 / n, adjust=False).mean()
    out.iloc[first + n - 1:] = smoothed.to_numpy()
    return out


def true_range(b: pd.DataFrame) -> pd.Series:
    prev = b["close"].shift(1)
    return pd.concat(
        [b["high"] - b["low"], (b["high"] - prev).abs(), (b["low"] - prev).abs()],
        axis=1
    ).max(axis=1)


# Wilder ATR.
def atr(b: pd.DataFrame, n: int = 14) -> pd.Series:
    return _rma(true_range(b), n)


def rsi(x: pd.Series, n: int = 14) -> pd.Series:
    d = x.diff()
    up, down = _rma(d.clip(lower=0), n), _rma(-d.clip(upper=0), n)
    with np.errstate(divide="ignore", invalid="ignore"):
        out = 100 - 100 / (1 + up / down)
    return out.where(down != 0, 100.0).where(up.notna())


# Supertrend line and direction (+1 up: the line is the lower band, -1 down: the upper
# band), NaN until the ATR exists. As TradingView: bands on (high + low) / 2, a band only
# tightens while the previous close stays inside it, and the first bar starts down.
def supertrend(b: pd.DataFrame, n: int = 10, mult: float = 3.0) -> pd.DataFrame:
    a = atr(b, n).to_numpy()
    h, l, c = b["high"].to_numpy(), b["low"].to_numpy(), b["close"].to_numpy()
    mid = (h + l) / 2
    up_basic, lo_basic = mid + mult * a, mid - mult * a
    line, direction = np.full(len(b), np.nan), np.full(len(b), np.nan)
    upper = lower = np.nan
    d = -1
    for i in range(len(b)):
        if np.isnan(a[i]):
            continue
        if np.isnan(upper):
            upper, lower, d = up_basic[i], lo_basic[i], -1
        else:
            # A band only tightens, unless the previous close broke through it
            if up_basic[i] < upper or c[i - 1] > upper:
                upper = up_basic[i]
            if lo_basic[i] > lower or c[i - 1] < lower:
                lower = lo_basic[i]
            if d == 1 and c[i] < lower:
                d = -1
            elif d == -1 and c[i] > upper:
                d = 1
        line[i] = lower if d == 1 else upper
        direction[i] = d
    return pd.DataFrame({"line": line, "direction": direction}, index=b.index)


# Session VWAP: cumulative (typical price x volume) / cumulative volume from each day's
# first bar (09:15), typical price = (high + low + close) / 3. NaN until the day has volume.
def vwap(b: pd.DataFrame) -> pd.Series:
    return vwap_bands(b, 0.0)["vwap"]


# VWAP and VWAP +/- k x the volume-weighted standard deviation of the typical price around
# it, both from each day's first bar: columns vwap, upper, lower.
def vwap_bands(b: pd.DataFrame, k: float = 1.0) -> pd.DataFrame:
    day = b.index.date
    v = b["volume"]
    # Typical price relative to the day's first one: the same deviation, without the rounding
    # error of squaring index-sized prices
    tp = (b["high"] + b["low"] + b["close"]) / 3
    ref = tp.groupby(day).transform("first")
    x = tp - ref
    volume = v.groupby(day).cumsum()
    with np.errstate(divide="ignore", invalid="ignore"):
        mean = (x * v).groupby(day).cumsum() / volume
        var = (x * x * v).groupby(day).cumsum() / volume - mean * mean
    sd = np.sqrt(var.clip(lower=0))
    mid = (ref + mean).where(volume > 0)
    return pd.DataFrame({"vwap": mid, "upper": mid + k * sd, "lower": mid - k * sd}, index=b.index)
