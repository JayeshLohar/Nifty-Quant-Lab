"""Live inputs from Upstox for a predict run on a day the database doesn't have yet: the option
expiries, the chain's PCR at the previous close (prev_oi) and now (oi), and after the open (9:45 /
10:00 / 10:15) the index's 1-minute bars and India VIX up to the run time.

The live PCR sums OI over the strikes within pcr_strikes steps of the spot, close to the stored
chains (every strike within 20 steps of the spot's range over each expiry's last days).
"""

import pandas as pd

from daily_model.features import RUN_TIMES
from ingest.upstox.client import CANDLE_COLUMNS, UNDERLYINGS, VIX, Upstox, _expiry_date


# Every option expiry of the underlying that hasn't passed.
def expiries(api: Upstox, underlying: str) -> set[pd.Timestamp]:
    contracts = api.option_contracts(UNDERLYINGS[underlying]["key"])
    return {pd.Timestamp(_expiry_date(c["expiry"])) for c in contracts}


# PCR of one expiry's chain over the strikes near the spot, from `oi_field` ("oi": now,
# "prev_oi": the previous close); None without call OI.
def chain_pcr(chain: list[dict], underlying: str, strikes: int, oi_field: str) -> float | None:
    if not chain:
        return None
    spot = chain[0]["underlying_spot_price"]
    width = strikes * UNDERLYINGS[underlying]["step"]
    call_oi = put_oi = 0
    for row in chain:
        if abs(row["strike_price"] - spot) > width:
            continue
        call_oi += row["call_options"]["market_data"].get(oi_field) or 0
        put_oi += row["put_options"]["market_data"].get(oi_field) or 0
    if call_oi == 0:
        return None
    return put_oi / call_oi


# Today's 1-minute bars of an instrument from 09:15 up to `last_bar` (HH:MM): ts, open, high, low,
# close; None until the last bar has closed.
def bars_until(api: Upstox, key: str, last_bar: str) -> pd.DataFrame | None:
    candles = pd.DataFrame(api.intraday_candles_1m(key), columns=CANDLE_COLUMNS)
    if candles.empty:
        return None
    candles["ts"] = pd.to_datetime(candles["ts"])
    hhmm = candles["ts"].dt.strftime("%H:%M")
    bars = candles[(hhmm >= "09:15") & (hhmm <= last_bar)].sort_values("ts")
    if bars.empty or bars["ts"].iloc[-1].strftime("%H:%M") != last_bar:
        return None
    bars = bars[["ts", "open", "high", "low", "close"]]
    return bars.astype({"open": float, "high": float, "low": float, "close": float})


# Today's live inputs for features.add_live; `prev` is the previous trading day.
def live_inputs(api: Upstox, underlying: str, today: pd.Timestamp, prev: pd.Timestamp, at: str, cfg: dict) -> dict:
    found = expiries(api, underlying)
    live = {"expiries": found}
    upcoming = sorted(e for e in found if e >= today)
    chain = []
    if upcoming:
        chain = api.option_chain(UNDERLYINGS[underlying]["key"], upcoming[0].date())
    strikes = cfg["live"]["pcr_strikes"]
    live["pcr_close"] = {prev: chain_pcr(chain, underlying, strikes, "prev_oi")}

    last_bar = RUN_TIMES[at]
    if last_bar:
        index = bars_until(api, UNDERLYINGS[underlying]["key"], last_bar)
        vix = bars_until(api, VIX["key"], last_bar)
        if index is None or vix is None:
            raise SystemExit(f"The {last_bar} bar isn't in yet: run the {at} prediction after {at[:2]}:{at[2:]}")
        live["opening_bars"] = {today: index}
        live["vix_now"] = {today: float(vix["close"].iloc[-1])}
        live["pcr_now"] = {today: chain_pcr(chain, underlying, strikes, "oi")}
    return live
