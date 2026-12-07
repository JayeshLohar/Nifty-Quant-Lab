"""One row per Indian trading day D of an underlying, from values known by 8:45 IST on D (the
9:45 / 10:00 / 10:15 models also: the opening up to their run time, opening.py). Changes are in %
(1.2 = 1.2%), the US 10-year in basis points.

How each source is lined up with D (no value from after the run time):
- Global changes (US, commodities, USD/INR, yields, the Asian previous-day changes): the last
  daily close before D against the last close before the previous Indian trading day. On a
  normal day that is the previous session's close-to-close; after an Indian holiday it covers
  every session since. NaN when that market had no session in between (closed is NaN, never 0).
- Asian gaps: today's open against the last close before D (Tokyo, Hong Kong and Shanghai
  open before 8:45 IST). NaN when that market is closed today.
- Index, India VIX, PCR: the previous Indian trading day, and the past week up to it
  (momentum: each day's z, multi-day moves, streak, distance from moving averages).
- The days before (add_lags): any feature's value 1 or 2 trading days earlier, as c_day2 / c_day3.
"""

import numpy as np
import pandas as pd

from daily_model import data
from daily_model.opening import opening_features
from daily_model.targets import targets

# Run time -> the last 1-minute bar its model sees (the bar's open time); 0845 is before the open
RUN_TIMES = {"0845": None, "0945": "09:44", "1000": "09:59", "1015": "10:14"}

# Feature -> (Yahoo symbol, how it's computed)
GLOBAL = {
    "sp500_change": ("^GSPC", "change"),
    "sp500_change_5d": ("^GSPC", "change_5d"),
    "nasdaq_change": ("^IXIC", "change"),
    "us_intraday": ("^GSPC", "intraday"),
    "nikkei_gap": ("^N225", "gap"),
    "nikkei_prev_change": ("^N225", "change"),
    "hsi_gap": ("^HSI", "gap"),
    "hsi_prev_change": ("^HSI", "change"),
    "shanghai_gap": ("000001.SS", "gap"),
    "crude_change": ("BZ=F", "change"),
    "gold_change": ("GC=F", "change"),
    "silver_change": ("SI=F", "change"),
    "usdinr_change": ("INR=X", "change"),
    "us10y_change_bps": ("^TNX", "bps"),
    "dxy_change": ("DX-Y.NYB", "change"),
}


# The model's feature columns for a run time (RUN_TIMES).
def feature_columns(cfg: dict, at: str) -> list[str]:
    columns = list(cfg["features"]["at_0845"])
    for group in cfg["features"]["groups"]:
        columns += cfg["features"][group]
    if RUN_TIMES[at]:
        columns += cfg["features"]["opening"]
    return columns


# Column name of feature c, `back` days back (c_day2: its value on the trading day before).
def lag_name(c: str, back: int) -> str:
    return f"{c}_day{back}"


# Every column of a lag spec: {days back: [features]} (training/lags.py chooses them).
def lag_columns(spec: dict[int, list[str]]) -> list[str]:
    return [lag_name(c, back) for back, columns in spec.items() for c in columns]


# The table with the spec's columns added: c_dayK is c's value K-1 trading days (rows) before.
# Day 1 is the features themselves, the previous day's metrics.
def add_lags(table: pd.DataFrame, spec: dict[int, list[str]]) -> pd.DataFrame:
    if not spec:
        return table
    columns = {}
    for back, names in spec.items():
        for c in names:
            columns[lag_name(c, back)] = table[c].shift(back - 1)
    return pd.concat([table, pd.DataFrame(columns, index=table.index)], axis=1)


# Every input of one underlying from Postgres, each indexed by date; for a model after the open
# also the 1-minute bars, India VIX and PCR up to its last bar.
def load_inputs(underlying: str, cfg: dict, at: str = "0845") -> dict:
    inputs = {
        "daily": data.index_daily(underlying, cfg["data"]["first_date"]),
        "close_1429": data.minute_close(underlying, "INDEX", "14:29"),
        "close_1529": data.minute_close(underlying, "INDEX", "15:29"),
        "vix_close": data.minute_close("NIFTY", "VIX", "15:29"),     # India VIX is stored under NIFTY
        "pcr_close": data.pcr(underlying, "15:29", include_expiring=False),
        "expiries": data.expiries(underlying),
        "global": data.global_daily(),
    }
    last_bar = RUN_TIMES[at]
    if last_bar:
        inputs["opening_bars"] = data.opening_bars(underlying, last_bar)
        inputs["vix_now"] = data.minute_close("NIFTY", "VIX", last_bar)
        inputs["pcr_now"] = data.pcr(underlying, last_bar, include_expiring=True)
    return inputs


# Live values (predict.py) for days the database doesn't have yet; stored values win.
def add_live(inputs: dict, live: dict):
    inputs["expiries"] = inputs["expiries"] | live.get("expiries", set())
    for key in ("pcr_close", "vix_now", "pcr_now"):
        if key not in live:
            continue
        series = inputs[key]
        for day, value in live[key].items():
            if day not in series.index or pd.isna(series[day]):
                series.loc[day] = value
        inputs[key] = series.sort_index()
    for day, bars in live.get("opening_bars", {}).items():
        if day not in inputs["opening_bars"].index:
            bars = bars.set_index(pd.DatetimeIndex([day] * len(bars), name="date"))
            inputs["opening_bars"] = pd.concat([inputs["opening_bars"], bars])


# The feature table of one underlying for a run time: one row per trading day, every feature plus
# the targets. `today` adds a row for a day not in index_daily yet (a live run; its targets are NaN).
def build(
    underlying: str, cfg: dict, at: str = "0845", today: pd.Timestamp | None = None, live: dict | None = None
) -> pd.DataFrame:
    inputs = load_inputs(underlying, cfg, at)
    if live:
        add_live(inputs, live)
    return make_table(inputs, cfg, today)


def make_table(inputs: dict, cfg: dict, today: pd.Timestamp | None = None) -> pd.DataFrame:
    days = trading_days(inputs["daily"], cfg, today)
    prev = days.index.to_series().shift(1)
    target = targets(days["close"], cfg)
    parts = [
        global_features(inputs["global"], days.index, prev, cfg),
        india_features(days, inputs, prev),
        momentum_features(days, inputs, target),
    ]
    if "opening_bars" in inputs:
        parts.append(opening_features(days, inputs, target, cfg))
    parts.append(target)
    return pd.concat(parts, axis=1)


# index_daily's days without the short special sessions, plus `today` for a live run.
def trading_days(daily: pd.DataFrame, cfg: dict, today: pd.Timestamp | None = None) -> pd.DataFrame:
    short = daily["minutes"].notna() & (daily["minutes"] < cfg["data"]["min_session_minutes"])
    days = daily[~short]
    if today is not None and today not in days.index:
        days = pd.concat([days, pd.DataFrame(index=pd.DatetimeIndex([today]))])
    return days


# Every global feature for the days, optionally divided by its own recent std (scale_global).
def global_features(globals_: dict, days: pd.DatetimeIndex, prev: pd.Series, cfg: dict) -> pd.DataFrame:
    out = pd.DataFrame(index=days)
    for feature, (symbol, kind) in GLOBAL.items():
        out[feature] = _global_feature(globals_.get(symbol), kind, days, prev)

    if cfg["features"]["scale_global"]:
        n = cfg["features"]["scale_days"]
        for feature in GLOBAL:
            out[feature] = out[feature] / out[feature].rolling(n, min_periods=n // 2).std().shift(1)
    return out


# One global feature for each day, lined up as the module docstring says.
def _global_feature(g: pd.DataFrame | None, kind: str, days: pd.DatetimeIndex, prev: pd.Series) -> np.ndarray:
    if g is None or g.empty:
        return np.full(len(days), np.nan)
    dates = g.index.to_numpy()
    open_, close = g["open"].to_numpy(), g["close"].to_numpy()

    new = np.searchsorted(dates, days.to_numpy(), side="left") - 1     # last session before D
    ref = np.searchsorted(dates, prev.to_numpy(), side="left") - 1     # last before the previous Indian day
    fresh = prev.notna().to_numpy() & (ref >= 0) & (new > ref)
    n, r = np.clip(new, 0, None), np.clip(ref, 0, None)

    with np.errstate(divide="ignore", invalid="ignore"):
        if kind == "change_5d":
            back = np.clip(new - 5, 0, None)
            return np.where(new >= 5, (close[n] / close[back] - 1) * 100, np.nan)
        if kind == "change":
            return np.where(fresh, (close[n] / close[r] - 1) * 100, np.nan)
        if kind == "bps":
            return np.where(fresh, (close[n] - close[r]) * 100, np.nan)
        if kind == "intraday":
            return np.where(fresh, (close[n] / open_[n] - 1) * 100, np.nan)

        # gap: today's session open against the last close before it
        today = np.searchsorted(dates, days.to_numpy(), side="left")
        t = np.clip(today, 0, len(dates) - 1)
        has_today = (today < len(dates)) & (dates[t] == days.to_numpy()) & (new >= 0)
        return np.where(has_today, (open_[t] / close[n] - 1) * 100, np.nan)


# The previous Indian trading day's index, VIX and PCR features, and the calendar ones.
def india_features(days: pd.DataFrame, inputs: dict, prev: pd.Series) -> pd.DataFrame:
    index = days.index
    out = pd.DataFrame(index=index)
    out["index_prev_change"] = days["close"].pct_change(fill_method=None).shift(1) * 100
    out["index_prev_close_pos"] = ((days["close"] - days["low"]) / (days["high"] - days["low"])).shift(1)
    last_hour = (inputs["close_1529"] / inputs["close_1429"] - 1) * 100       # 14:30 -> 15:30
    out["index_prev_last_hour"] = last_hour.reindex(index).shift(1)

    vix = inputs["vix_close"].reindex(index)
    out["vix_prev"] = vix.shift(1)
    out["vix_prev_change"] = vix.pct_change(fill_method=None).shift(1) * 100
    out["pcr_prev"] = inputs["pcr_close"].reindex(index).shift(1)

    out["days_since_last_session"] = (index.to_series() - prev).dt.days
    # Expiry flags only from the first stored expiry on (earlier days aren't known: NaN)
    is_expiry = pd.Series(index.isin(list(inputs["expiries"])), index=index).astype(float)
    if inputs["expiries"]:
        out["is_expiry_day"] = is_expiry.where(index >= min(inputs["expiries"]))
    else:
        out["is_expiry_day"] = np.nan
    return out


# The past week up to the previous close: each day's z, the 3 / 5-day move in σ units, the
# up / down streak, the distance from the 5 / 10 / 20-day averages, the close within the
# 5-day range, and India VIX's and PCR's 5-day changes.
def momentum_features(days: pd.DataFrame, inputs: dict, target: pd.DataFrame) -> pd.DataFrame:
    close = days["close"]
    out = pd.DataFrame(index=days.index)
    for k in range(1, 6):
        out[f"z_lag{k}"] = target["z"].shift(k)
    for n in (3, 5):
        move = close.shift(1) / close.shift(1 + n) - 1
        out[f"ret_{n}d_z"] = move / (target["sigma"] * np.sqrt(n))
    out["up_streak"] = _streak(target["ret"]).shift(1)
    for n in (5, 10, 20):
        out[f"dist_ma{n}"] = ((close / close.rolling(n).mean() - 1) * 100).shift(1)
    low, high = days["low"].rolling(5).min(), days["high"].rolling(5).max()
    out["week_range_pos"] = ((close - low) / (high - low)).shift(1)

    vix = inputs["vix_close"].reindex(days.index)
    out["vix_change_5d"] = ((vix / vix.shift(5) - 1) * 100).shift(1)
    out["vix_vs_ma20"] = (vix / vix.rolling(20, min_periods=10).mean()).shift(1)
    pcr = inputs["pcr_close"].reindex(days.index)
    out["pcr_change_5d"] = (pcr - pcr.shift(5)).shift(1)
    return out


# Consecutive up days (+n) or down days (-n) ending each day; 0 on an unchanged or missing day.
def _streak(ret: pd.Series) -> pd.Series:
    sign = np.sign(ret).fillna(0)
    run = (sign != sign.shift()).cumsum()
    return sign * (sign.groupby(run).cumcount() + 1)

