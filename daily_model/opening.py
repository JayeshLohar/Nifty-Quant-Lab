"""The opening features of the 9:45 / 10:00 / 10:15 models: how the index moved from the 09:15
open up to the run time, from its 1-minute bars (stored from 2022; NaN on days without them).

Moves are in % of the price, or in σ units (σ: the day's normal daily move, targets.py).

- gap_today: the 09:15 open against the previous close
- ret_prevclose_to_now, ret_open_to_now: the last bar's close against the previous close / the open
- range_so_far: high - low since the open
- vix_change_so_far, pcr_now: India VIX against the previous close, and the PCR, at the last bar
- Swings (the up / down legs, ignoring wiggles under swing_threshold σ):
    swing_count       how many times it turned: 0 = one move, 3+ = up, down, up, down
    first_swing       the opening move, signed (σ)
    last_swing        the leg running at the run time, signed (σ)
    largest_swing     the biggest leg (σ)
    retracement       the last leg's size against the one before: 0.3 a pullback, 1+ a full reversal
    path_efficiency   |net move| / total distance of the legs: 1 = straight, near 0 = choppy
- gap_filled: after a gap up, the price came back down to the previous close (after a gap down, up to it)
- broke_prev_high, broke_prev_low: it traded above the previous day's high / below its low
"""

import numpy as np
import pandas as pd

BAR_FEATURES = [
    "gap_today", "ret_prevclose_to_now", "ret_open_to_now", "range_so_far",
    "swing_count", "first_swing", "last_swing", "largest_swing", "retracement", "path_efficiency",
    "gap_filled", "broke_prev_high", "broke_prev_low",
]
SWINGS = ["swing_count", "first_swing", "last_swing", "largest_swing", "retracement", "path_efficiency"]


# The swings of a price path: the signed moves (in points) between its first price, each turning
# point and its last price. A turn counts once the price has moved back from the running leg's high
# (or low) by at least `threshold` points; smaller moves against it don't end the leg.
def swing_legs(prices: list[float], threshold: float) -> list[float]:
    pivots = [0]            # indexes of the start and of each turning point
    direction = 0           # +1 rising, -1 falling, 0 not `threshold` away from the start yet
    extreme = 0             # index of the running leg's high (rising) or low (falling)
    for i in range(1, len(prices)):
        if direction == 0:
            if abs(prices[i] - prices[0]) >= threshold:
                direction = np.sign(prices[i] - prices[0])
                extreme = i
            continue
        move = prices[i] - prices[extreme]
        if move * direction > 0:
            extreme = i                         # the leg goes further
        elif abs(move) >= threshold:
            pivots.append(extreme)              # turned: the leg's high (low) is a turning point
            direction = -direction
            extreme = i
    points = [prices[i] for i in pivots] + [prices[-1]]
    return [b - a for a, b in zip(points, points[1:])]


# The swing features of one day's price path; `scale` is one σ in points.
def swing_features(prices: list[float], scale: float, threshold_sigmas: float) -> dict:
    if not scale > 0:
        return dict.fromkeys(SWINGS, np.nan)
    legs = np.array(swing_legs(prices, threshold_sigmas * scale)) / scale
    size = np.abs(legs)
    out = {
        "swing_count": len(legs) - 1,
        "first_swing": legs[0],
        "last_swing": legs[-1],
        "largest_swing": size.max(),
        "retracement": np.nan,
        "path_efficiency": np.nan,
    }
    if len(legs) >= 2 and size[-2] > 0:
        out["retracement"] = size[-1] / size[-2]
    if size.sum() > 0:
        out["path_efficiency"] = abs(legs.sum()) / size.sum()
    return out


# 1 if the gap was filled by the last bar (no gap: filled), 0 if not; NaN without a previous close.
def gap_filled(open_: float, high: float, low: float, prev_close: float) -> float:
    if pd.isna(prev_close):
        return np.nan
    if open_ > prev_close:
        return float(low <= prev_close)
    if open_ < prev_close:
        return float(high >= prev_close)
    return 1.0


# 1 if `crossed` is true, 0 if not; NaN when the level it's compared with is unknown.
def flag(crossed: bool, level: float) -> float:
    if pd.isna(level):
        return np.nan
    return float(crossed)


# One day's bar features from its bars (sorted by time) and the previous day's close / high / low.
def day_features(bars: pd.DataFrame, prev: pd.Series, sigma: float, threshold_sigmas: float) -> dict:
    open_ = bars["open"].iloc[0]
    now = bars["close"].iloc[-1]
    high, low = bars["high"].max(), bars["low"].min()
    out = {
        "gap_today": (open_ / prev["close"] - 1) * 100,
        "ret_prevclose_to_now": (now / prev["close"] - 1) * 100,
        "ret_open_to_now": (now / open_ - 1) * 100,
        "range_so_far": (high - low) / open_ * 100,
        "gap_filled": gap_filled(open_, high, low, prev["close"]),
        "broke_prev_high": flag(high > prev["high"], prev["high"]),
        "broke_prev_low": flag(low < prev["low"], prev["low"]),
    }
    prices = [open_] + list(bars["close"])
    out.update(swing_features(prices, sigma * open_, threshold_sigmas))
    return out


# Every opening feature of the days. inputs: opening_bars (the 1-minute bars up to the run time,
# indexed by date), vix_now, pcr_now, vix_close; target: σ of each day.
def opening_features(days: pd.DataFrame, inputs: dict, target: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    index = days.index
    prev = pd.DataFrame({
        "close": days["close"].shift(1), "high": days["high"].shift(1), "low": days["low"].shift(1),
    }, index=index)
    threshold = cfg["features"]["swing_threshold"]

    rows = {}
    for day, bars in inputs["opening_bars"].groupby(level=0):
        if day in index:
            rows[day] = day_features(bars.sort_values("ts"), prev.loc[day], target.loc[day, "sigma"], threshold)
    out = pd.DataFrame.from_dict(rows, orient="index", columns=BAR_FEATURES).reindex(index)

    vix_prev = inputs["vix_close"].reindex(index).shift(1)
    out["vix_change_so_far"] = (inputs["vix_now"].reindex(index) / vix_prev - 1) * 100
    out["pcr_now"] = inputs["pcr_now"].reindex(index)
    return out
