"""Market data from Postgres, loaded once per run and kept in memory.

- Spot, India VIX, official daily closes and the expiry list load for the whole range at
  once, plus LOOKBACK_DAYS before it (previous month's levels, indicator warm-up).
- Option chains and forwards load one day at a time, when first asked for.
- Futures: each day uses the near-month contract, the nearest expiry on or after the day.
- Zero-volume option / futures candles are filler rows in the Upstox data and are dropped:
  a minute without a trade has no row.
- A trading day has at least 120 one-minute bars in 09:15-15:29; shorter special sessions
  (muhurat, Saturday drills) are left out.

Usage:
    m = Market("NIFTY", date(2025, 1, 1), date(2025, 12, 31))
    m.days                          # trading days in the range
    m.minutes(day)                  # that day's 1-minute spot, indexed by ts (IST)
    m.daily                         # daily bars (official close), for levels
    m.expiry_for(day)               # nearest expiry on or after the day
    chain = m.chain(day, expiry)    # that day's option candles of one expiry
    chain.quote(24000, "CE", ts)    # last trade at or before ts (price, IV, delta, OI)
    m.forward_at(day, expiry, ts)   # the expiry's forward at ts (at most 5 minutes old), or None
    m.futures(day)                  # that day's near-month futures (open high low close volume oi)
"""

import bisect
from dataclasses import dataclass
from datetime import date, timedelta

import numpy as np
import pandas as pd

from database import IST, read

SESSION_START, SESSION_END = "09:15", "15:29"
MIN_SESSION_MINUTES = 120
# Fixed lot sizes for the whole history (the exchanges changed them over time, and
# instruments.lot_size records that per contract), so P&L stays comparable across years
LOT_SIZE = {"NIFTY": 65, "SENSEX": 20}
STEP = {"NIFTY": 50, "SENSEX": 100}            # strike step
EXCHANGE = {"NIFTY": "NSE", "SENSEX": "BSE"}
LOOKBACK_DAYS = 70                # calendar days loaded before the range
PROXY_MINUTES = 30                # settlement without an official close: mean of the last 30 closes
FRESH = pd.Timedelta(minutes=5)   # a quote up to 5 minutes old counts as current
FUT_MIN_COVERAGE = 0.8            # futures_ok: a futures trade in at least 80% of the minutes
FUT_MIN_LOTS_PER_MINUTE = 1       # and at least 1 lot (LOT_SIZE units) traded a minute on average
FUT_COLUMNS = ["open", "high", "low", "close", "volume", "oi"]


# Midnight IST of a date, for timestamptz query bounds.
def _ist(day: date) -> pd.Timestamp:
    return pd.Timestamp(day).tz_localize(IST)


# True for the times in 09:15..15:29 (times: a DatetimeIndex, or a Series' .dt).
def _in_session(times):
    hhmm = times.strftime("%H:%M")
    return (hhmm >= SESSION_START) & (hhmm <= SESSION_END)


def _num(x) -> float | None:
    return None if x is None or pd.isna(x) else float(x)


# An option's last real trade at or before some minute.
@dataclass
class Quote:
    strike: int
    type: str
    ts: pd.Timestamp
    price: float
    iv: float | None
    delta: float | None
    oi: float


# One day's real 1-minute candles of every contract of one expiry.
class OptionChain:
    def __init__(self, underlying: str, expiry: date, day: date, candles: pd.DataFrame, strikes: list[int]):
        self.underlying = underlying
        self.expiry = expiry
        self.day = day
        self.strikes = sorted(strikes)
        self._contracts = {
            key: g.drop(columns=["strike", "type"]).set_index("ts")
            for key, g in candles.groupby(["strike", "type"])
        }
        self._first_trade = {int(k): t for k, t in candles.groupby("strike")["ts"].min().items()}

    # Strikes with a trade today (CE or PE) at or before ts.
    def strikes_traded(self, ts: pd.Timestamp) -> list[int]:
        return sorted(k for k, t in self._first_trade.items() if t <= ts)

    # The contract's candles for the whole day (for the broker and the charts).
    def series(self, strike: int, option_type: str) -> pd.DataFrame | None:
        return self._contracts.get((strike, option_type))

    # The candle of exactly minute ts, or None if the contract didn't trade then.
    def candle(self, strike: int, option_type: str, ts: pd.Timestamp) -> pd.Series | None:
        g = self._contracts.get((strike, option_type))
        if g is None or ts not in g.index:
            return None
        return g.loc[ts]

    # The last trade at or before ts (today), or None.
    def quote(self, strike: int, option_type: str, ts: pd.Timestamp) -> Quote | None:
        g = self._contracts.get((strike, option_type))
        if g is None:
            return None
        i = int(g.index.searchsorted(ts, side="right")) - 1
        if i < 0:
            return None
        row = g.iloc[i]
        return Quote(
            strike, option_type, g.index[i], float(row["close"]), _num(row["iv"]), _num(row["delta"]),
            float(row["oi"])
        )

    # Every contract of this type that traded in the 5 minutes up to ts.
    def fresh_quotes(self, option_type: str, ts: pd.Timestamp) -> list[Quote]:
        out = []
        for strike, t in self._contracts:
            if t != option_type:
                continue
            q = self.quote(strike, t, ts)
            if q is not None and q.ts >= ts - FRESH:
                out.append(q)
        return out


# Enough futures data over `minutes` session minutes (fut: the futures rows of those minutes):
# a trade in FUT_MIN_COVERAGE of them, and FUT_MIN_LOTS_PER_MINUTE lots a minute on average.
def futures_ok(minutes: int, fut: pd.DataFrame, lot_size: int) -> bool:
    if minutes <= 0:
        return False
    enough_minutes = len(fut) >= FUT_MIN_COVERAGE * minutes
    enough_volume = float(fut["volume"].sum()) >= FUT_MIN_LOTS_PER_MINUTE * lot_size * minutes
    return enough_minutes and enough_volume


# Spot, VIX, daily bars, official closes, expiries and futures of one underlying for a date range.
class Market:
    def __init__(self, underlying: str, from_day: date, to_day: date):
        self.underlying = underlying
        self.lot_size = LOT_SIZE[underlying]
        self.step = STEP[underlying]
        self.exchange = EXCHANGE[underlying]
        first_day = from_day - timedelta(days=LOOKBACK_DAYS)
        start, end = _ist(first_day), _ist(to_day + timedelta(days=1))

        self._load_spot(start, end, from_day, to_day)
        self._load_vix_closes_expiries(start, end, first_day, to_day)
        self.daily = self._daily_bars()
        self._load_futures(_ist(from_day), end)
        self._strikes = {}
        self._chains = {}
        self._forwards = {}
        self._cached_day = None

    # 1-minute spot in session of every full trading day; sets all_days (with the lookback), days
    # (from_day..to_day) and the per-day minutes.
    def _load_spot(self, start: pd.Timestamp, end: pd.Timestamp, from_day: date, to_day: date):
        spot = read("""
            select c.ts, c.open::float8 as open, c.high::float8 as high, c.low::float8 as low,
                c.close::float8 as close
            from candles_1m c
            join instruments i on i.id = c.instrument_id
            where i.underlying = :u and i.type = 'INDEX' and c.ts >= :a and c.ts < :b
            order by c.ts
        """, u=self.underlying, a=start, b=end).set_index("ts")
        spot = spot[_in_session(spot.index)]
        bars_per_day = spot.groupby(spot.index.date).size()
        self.all_days = sorted(d for d, n in bars_per_day.items() if n >= MIN_SESSION_MINUTES)   # with lookback
        self.days = [d for d in self.all_days if from_day <= d <= to_day]
        spot = spot[pd.Index(spot.index.date).isin(self.all_days)]
        self._minutes = {d: g for d, g in spot.groupby(spot.index.date)}

    # India VIX per minute, the official daily closes and the option expiries.
    def _load_vix_closes_expiries(self, start: pd.Timestamp, end: pd.Timestamp, first_day: date, to_day: date):
        self.vix = read("""
            select c.ts, c.close::float8 as close
            from candles_1m c
            join instruments i on i.id = c.instrument_id
            where i.type = 'VIX' and c.ts >= :a and c.ts < :b
            order by c.ts
        """, a=start, b=end).set_index("ts")["close"]
        self.closes = read("""
            select date, close::float8 as close
            from index_daily
            where underlying = :u and date >= :a and date <= :b
        """, u=self.underlying, a=first_day, b=to_day).set_index("date")["close"].to_dict()
        self.expiries = read("""
            select distinct expiry
            from instruments
            where underlying = :u and type in ('CE', 'PE')
            order by expiry
        """, u=self.underlying)["expiry"].tolist()

    # The near-month futures of each trading day in the range (no lookback: strategies use today's).
    def _load_futures(self, start: pd.Timestamp, end: pd.Timestamp):
        self.fut_expiries = read("""
            select distinct expiry
            from instruments
            where underlying = :u and type = 'FUT'
            order by expiry
        """, u=self.underlying)["expiry"].tolist()
        fut = read("""
            select i.expiry, c.ts, c.open::float8 as open, c.high::float8 as high, c.low::float8 as low,
                c.close::float8 as close, c.volume::float8 as volume, c.oi::float8 as oi
            from candles_1m c
            join instruments i on i.id = c.instrument_id
            where i.underlying = :u and i.type = 'FUT' and c.volume > 0 and c.ts >= :a and c.ts < :b
            order by c.ts
        """, u=self.underlying, a=start, b=end)
        fut = fut[_in_session(fut["ts"].dt)]
        self._futures = {}
        for d, g in fut.groupby(fut["ts"].dt.date):
            if d in self._minutes:
                near_month = g[g["expiry"] == self.fut_expiry_for(d)]
                self._futures[d] = near_month.set_index("ts")[FUT_COLUMNS]

    # Session OHLC of each trading day; the close is the official one when index_daily has it.
    def _daily_bars(self) -> pd.DataFrame:
        rows = []
        for d in self.all_days:
            bars = self._minutes[d]
            rows.append({
                "date": d, "open": bars["open"].iloc[0], "high": bars["high"].max(),
                "low": bars["low"].min(), "close": self.closes.get(d, bars["close"].iloc[-1])
            })
        return pd.DataFrame(rows, columns=["date", "open", "high", "low", "close"]).set_index("date")

    # 1-minute spot (open, high, low, close) of a trading day, 09:15..15:29, indexed by ts.
    def minutes(self, day: date) -> pd.DataFrame:
        return self._minutes[day]

    # The near-month futures contract of a day: the nearest expiry on or after it.
    def fut_expiry_for(self, day: date) -> date | None:
        i = bisect.bisect_left(self.fut_expiries, day)
        return self.fut_expiries[i] if i < len(self.fut_expiries) else None

    # That day's near-month futures, 1-minute (open, high, low, close, volume, oi), indexed by
    # ts; only minutes with a trade. Empty without futures data.
    def futures(self, day: date) -> pd.DataFrame:
        if day not in self._futures:
            return pd.DataFrame(columns=FUT_COLUMNS, index=pd.DatetimeIndex([], tz=IST, name="ts"), dtype=float)
        return self._futures[day]

    # The day's futures data: contract expiry, minutes with a trade (of the session's), volume, ok.
    def futures_coverage(self, day: date) -> dict:
        fut, minutes = self.futures(day), len(self._minutes[day])
        return {
            "expiry": self.fut_expiry_for(day), "minutes": len(fut), "session_minutes": minutes,
            "volume": float(fut["volume"].sum()), "ok": futures_ok(minutes, fut, self.lot_size)
        }

    # The n trading days before `day` (fewer at the start of the data).
    def days_before(self, day: date, n: int) -> list[date]:
        i = bisect.bisect_left(self.all_days, day)
        return self.all_days[max(0, i - n):i]

    # The last India VIX close at or before ts, same day only.
    def vix_at(self, ts: pd.Timestamp) -> float | None:
        i = int(self.vix.index.searchsorted(ts, side="right")) - 1
        if i < 0 or self.vix.index[i].date() != ts.date():
            return None
        return float(self.vix.iloc[i])

    # The nearest expiry on or after `day` that has option data.
    def expiry_for(self, day: date) -> date | None:
        i = bisect.bisect_left(self.expiries, day)
        return self.expiries[i] if i < len(self.expiries) else None

    # Trading days from `day` to `expiry` (0 on expiry day). Past the loaded data, weekdays count.
    def trading_days_to(self, day: date, expiry: date) -> int:
        last = self.all_days[-1]
        if expiry <= last:
            return bisect.bisect_left(self.all_days, expiry) - bisect.bisect_left(self.all_days, day)
        loaded = len(self.all_days) - bisect.bisect_left(self.all_days, day) - 1
        return loaded + int(np.busday_count(last + timedelta(days=1), expiry + timedelta(days=1)))

    # Expiry settlement price: the official close (index_daily), else the mean of the last
    # 30 one-minute closes (how the exchanges build it), flagged 'proxy'.
    def settlement(self, day: date) -> tuple[float, str]:
        if day in self.closes:
            return float(self.closes[day]), "official"
        return float(self._minutes[day]["close"].iloc[-PROXY_MINUTES:].mean()), "proxy"

    def strikes(self, expiry: date) -> list[int]:
        if expiry not in self._strikes:
            self._strikes[expiry] = read("""
                select distinct strike
                from instruments
                where underlying = :u and expiry = :e and type in ('CE', 'PE')
                order by strike
            """, u=self.underlying, e=expiry)["strike"].astype(int).tolist()
        return self._strikes[expiry]

    # Chains and forwards are cached for one day at a time.
    def _use_day(self, day: date):
        if day != self._cached_day:
            self._chains = {}
            self._forwards = {}
            self._cached_day = day

    # That day's forward per minute of one expiry (chain_metrics_1m), indexed by ts.
    def forwards(self, day: date, expiry: date) -> pd.Series:
        self._use_day(day)
        if expiry not in self._forwards:
            self._forwards[expiry] = read("""
                select ts, forward::float8 as forward
                from chain_metrics_1m
                where underlying = :u and expiry = :e and forward is not null and ts >= :a and ts < :b
                order by ts
            """, u=self.underlying, e=expiry, a=_ist(day), b=_ist(day + timedelta(days=1))).set_index("ts")["forward"]
        return self._forwards[expiry]

    # The expiry's latest forward at or before ts, if it is at most 5 minutes old.
    def forward_at(self, day: date, expiry: date, ts: pd.Timestamp) -> float | None:
        f = self.forwards(day, expiry)
        i = int(f.index.searchsorted(ts, side="right")) - 1
        if i < 0 or f.index[i] < ts - FRESH:
            return None
        return float(f.iloc[i])

    # That day's option candles of one expiry, with IV, delta and OI.
    def chain(self, day: date, expiry: date) -> OptionChain:
        self._use_day(day)
        if expiry not in self._chains:
            candles = read("""
                select i.strike, i.type, c.ts, c.open::float8 as open, c.high::float8 as high,
                    c.low::float8 as low, c.close::float8 as close, c.oi::float8 as oi, m.iv, m.delta
                from instruments i
                join candles_1m c on c.instrument_id = i.id
                left join option_metrics_1m m on m.instrument_id = c.instrument_id and m.ts = c.ts
                where i.underlying = :u and i.expiry = :e and i.type in ('CE', 'PE')
                    and c.volume > 0 and c.ts >= :a and c.ts < :b
                order by c.ts
            """, u=self.underlying, e=expiry, a=_ist(day), b=_ist(day + timedelta(days=1)))
            self._chains[expiry] = OptionChain(self.underlying, expiry, day, candles, self.strikes(expiry))
        return self._chains[expiry]
