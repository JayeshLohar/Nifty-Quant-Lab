"""What a strategy sees each minute, and what it can do.

The simulator builds a Context after each minute's close and calls the strategy's
on_minute(ctx). Everything ctx shows ends at that minute: bars1 is today's 1-minute bars
up to and including this one, 5 / 15-minute bars appear once their last minute has
closed, indicators are computed on the bars up to now, levels come from completed days,
and option quotes are each contract's last trade at or before now. Strategies use only
these public attributes and methods, so the future is never in reach.

An order placed now fills at the next minute's open (broker.py), so an entry meant for
09:20 is placed when ctx.next_minute == "09:20".

Market
    ctx.time, ctx.day          the minute just closed (Timestamp, IST) and its date
    ctx.minute                 "HH:MM" of that minute
    ctx.next_minute            "HH:MM" when an order placed now fills
    ctx.spot, ctx.vix          last spot close, India VIX (None if missing)
    ctx.bars1                  today's 1-minute bars so far (open, high, low, close)
    ctx.bars(5)                today's completed 5-minute bars (any N), indexed by first minute
    ctx.bar_closed(5)          True if a 5-minute bar completed this minute
    ctx.history(5)             completed bars of the previous 5 trading days and today
Futures (near month: the nearest expiry on or after today, data.py)
    ctx.fut                    last futures close (None without futures data today)
    ctx.fut_bars(5)            today's completed N-minute futures bars (open high low close volume oi)
    ctx.basis                  ctx.fut - ctx.spot now
    ctx.vwap                   session VWAP of the futures from 09:15 (futures price)
    ctx.vwap_bands(2)          (upper, lower): VWAP +/- 2 volume-weighted standard deviations
    ctx.vwap_spot              ctx.vwap - ctx.basis: the VWAP moved onto the spot, to compare with ctx.spot
    ctx.volume_spike(20, 2, 5) True if the last 5-minute bar's futures volume >= 2 x the average of the
                               20 bars before it (bars without a trade count as 0)
    ctx.futures_ok             enough futures data so far today: a trade in >= 80% of the minutes and
                               >= 1 lot a minute on average (SENSEX futures are thin); check it first
Levels and indicators
    ctx.levels["pdh"]          today's levels (levels.py: pdh pdl pwh ... pivot bc tc r1 s1 ...)
    ctx.opening_range(15)      (high, low) of 09:15-09:29, None until 09:29 has closed
    ctx.first_candle(5)        (high, low) of the first 5-minute bar
    ctx.swings(5, k=2)         confirmed swing highs / lows (kind, price)
    ctx.round_numbers()        round numbers around the spot (NIFTY 100s, SENSEX 500s)
    ctx.ema(20, 5), ctx.atr(14, 5), ctx.rsi(14, 5), ctx.supertrend(10, 3, 5)   on history(5)
Options (nearest expiry)
    ctx.expiry, ctx.days_to_expiry, ctx.is_expiry_day
    ctx.forward                the expiry's forward now (chain_metrics_1m, at most 5 minutes old),
                               else the spot; ctx.forward_source says which: "forward" / "spot"
    ctx.atm                    ATM strike: the strike nearest ctx.forward among the expiry's strikes
                               traded today up to now (the forward rounded if none has)
    ctx.spot_atm               the spot rounded to the strike step (for reference)
    ctx.strike("CE", "ATM+2")  ATM+n is n strikes out of the money, ATM-n in the money (from ctx.atm)
    ctx.strike_by_delta("PE", 0.20)
    ctx.option("CE", "ATM")    Quote: price, iv, delta, oi, ts of the last trade
Positions
    ctx.positions, ctx.pending, ctx.flat, ctx.open_pnl, ctx.capital, ctx.trades_today
                               (a trade being closed because a leg didn't fill is no longer in
                               positions / pending; open_pnl counts it until its exits fill)
    ctx.params                 the strategy's PARAMS with any --set overrides
    ctx.today, ctx.state       dicts for the strategy's notes: reset every day / kept
Actions
    ctx.buy("CE", "ATM", reason="...", stop_pct=0.3, target_pct=0.6)   -> Leg
    ctx.sell("PE", delta=0.20, reason="...")
    ctx.set_stop(leg, price), ctx.set_target(leg, price)     option prices
    ctx.exit(leg, reason), ctx.exit_all(reason)
    ctx.mark("Support", 24000), ctx.mark_box("Opening range", low, high)   drawn on the day chart

lots in buy / sell is per unit of the trade: the simulator multiplies it by the trade's size
(the strategy's PARAMS["lots"] / --lots, or sized from capital). Every entry's reason ends
with the ATM and the forward it came from, e.g. "[ATM 24050 from forward 24,031.40]".
"""

from datetime import date
from functools import cached_property

import pandas as pd

from simulator import candles, data, indicators, levels
from simulator.candles import SESSION_OPEN

PRIOR_DAYS = 5            # previous trading days of bars in history(), for indicators and swings
ONE_MINUTE = pd.Timedelta(minutes=1)


# What a day's contexts share: the levels, the expiry, the previous days' bars, caches
# and the strategy's chart marks.
class Day:
    def __init__(self, market, day: date):
        self.market, self.day = market, day
        self.levels = levels.for_day(market.daily, day)
        self.expiry = market.expiry_for(day)
        self.days_to_expiry = market.trading_days_to(day, self.expiry) if self.expiry else None
        self.prior_days = market.days_before(day, PRIOR_DAYS)
        self.futures = market.futures(day)
        self.cache = {}
        self.marks = []           # (label, price, ts)
        self.boxes = []           # (label, low, high, start, end)

    def chain(self, expiry: date):
        return self.market.chain(self.day, expiry)

    # N-minute bars of the previous trading days (all complete); None at the start of the data.
    def prior(self, minutes: int) -> pd.DataFrame | None:
        key = ("prior", minutes)
        if key not in self.cache:
            frames = [self.market.minutes(d) for d in self.prior_days]
            if not frames:
                self.cache[key] = None
            else:
                b1 = pd.concat(frames)
                self.cache[key] = b1 if minutes == 1 else candles.resample(b1, minutes)
        return self.cache[key]

    # The day's futures VWAP and bands per minute. Each row is cumulative from 09:15, so it
    # uses that minute and the ones before it only; the context reads the row of now.
    def vwap_bands(self, k: float) -> pd.DataFrame:
        return self.cached(("vwap", k), 0, lambda: indicators.vwap_bands(self.futures, k))

    # compute() once per version (e.g. the number of completed bars).
    def cached(self, key, version, compute):
        hit = self.cache.get(key)
        if hit is None or hit[0] != version:
            hit = (version, compute())
            self.cache[key] = hit
        return hit[1]


class Context:
    def __init__(self, day: Day, bars1: pd.DataFrame, broker, params: dict, today: dict, state: dict):
        self._day = day
        self._broker = broker
        self.params = params
        self.today = today
        self.state = state
        self.bars1 = bars1
        self.time = bars1.index[-1]
        self.day = day.day
        self.minute = self.time.strftime("%H:%M")
        self.next_minute = (self.time + ONE_MINUTE).strftime("%H:%M")
        self.spot = float(bars1["close"].iloc[-1])
        self.underlying = day.market.underlying
        self.step = day.market.step
        self.lot_size = day.market.lot_size
        self.levels = dict(day.levels)
        self.expiry = day.expiry
        self.days_to_expiry = day.days_to_expiry
        self.is_expiry_day = self.expiry == self.day
        self._since_open = int((self.time - self.time.normalize() - SESSION_OPEN) / ONE_MINUTE)

    # -- market ----------------------------------------------------------------------

    @property
    def vix(self) -> float | None:
        return self._day.market.vix_at(self.time)

    # True if an N-minute bar completed with this minute (09:19, 09:24 ... for 5).
    def bar_closed(self, minutes: int) -> bool:
        return (self._since_open + 1) % minutes == 0

    # Today's completed N-minute bars, indexed by each bar's first minute.
    def bars(self, minutes: int = 5) -> pd.DataFrame:
        if minutes == 1:
            return self.bars1
        done = (self._since_open + 1) // minutes
        return self._day.cached(("bars", minutes), done, lambda: candles.completed(
            candles.resample(self.bars1, minutes), self.time, minutes))

    # Completed N-minute bars of the previous PRIOR_DAYS trading days and of today.
    def history(self, minutes: int = 5) -> pd.DataFrame:
        today, prior = self.bars(minutes), self._day.prior(minutes)
        if prior is None:
            return today
        return self._day.cached(("history", minutes), len(today), lambda: pd.concat([prior, today]))

    # -- futures ---------------------------------------------------------------------

    # How many of today's futures rows are at or before now.
    @cached_property
    def _fut_minutes(self) -> int:
        return int(self._day.futures.index.searchsorted(self.time, side="right"))

    # The last futures close today at or before now.
    @property
    def fut(self) -> float | None:
        n = self._fut_minutes
        return float(self._day.futures["close"].iloc[n - 1]) if n else None

    # Today's completed N-minute futures bars (open, high, low, close, volume, oi), indexed by
    # each bar's first minute; minutes without a trade have no bar.
    def fut_bars(self, minutes: int = 1) -> pd.DataFrame:
        b1 = self._day.futures.iloc[:self._fut_minutes]
        if minutes == 1:
            return b1
        done = (self._since_open + 1) // minutes
        return self._day.cached(("fut_bars", minutes), done, lambda: candles.completed(
            candles.resample(b1, minutes), self.time, minutes))

    # Futures - spot now.
    @property
    def basis(self) -> float | None:
        return None if self.fut is None else self.fut - self.spot

    def _vwap_now(self, k: float = 1.0):
        n = self._fut_minutes
        if not n:
            return None
        row = self._day.vwap_bands(k).iloc[n - 1]
        return None if pd.isna(row["vwap"]) else row

    # Session VWAP of the futures now (futures price).
    @property
    def vwap(self) -> float | None:
        row = self._vwap_now()
        return None if row is None else float(row["vwap"])

    # (upper, lower) = VWAP +/- k volume-weighted standard deviations now (futures price).
    def vwap_bands(self, k: float = 1.0) -> tuple[float, float] | None:
        row = self._vwap_now(k)
        return None if row is None else (float(row["upper"]), float(row["lower"]))

    # The VWAP moved onto the spot by the current basis (VWAP - basis), to compare with ctx.spot.
    @property
    def vwap_spot(self) -> float | None:
        return None if self.vwap is None else self.vwap - self.basis

    # True if the last completed N-minute bar's futures volume is at least mult x the average of
    # the n_bars bars before it, today (bars without a trade count as 0). False until there are
    # n_bars bars before it.
    def volume_spike(self, n_bars: int = 20, mult: float = 2.0, minutes: int = 5) -> bool:
        size = pd.Timedelta(minutes=minutes)
        session_open = self.time.normalize() + SESSION_OPEN
        this = session_open + ((self._since_open + 1) // minutes - 1) * size
        before = [this - i * size for i in range(1, n_bars + 1)]
        if before[-1] < session_open:
            return False
        volume = self.fut_bars(minutes)["volume"]
        average = float(volume.reindex(before, fill_value=0).mean())
        return average > 0 and float(volume.get(this, 0)) >= mult * average

    # Enough futures data so far today (data.futures_ok): use the futures only when True.
    @property
    def futures_ok(self) -> bool:
        return data.futures_ok(len(self.bars1), self._day.futures.iloc[:self._fut_minutes], self.lot_size)

    # -- levels and indicators -------------------------------------------------------

    def opening_range(self, minutes: int = 15) -> tuple[float, float] | None:
        return levels.opening_range(self.bars1, minutes)

    def first_candle(self, minutes: int = 5) -> tuple[float, float] | None:
        return levels.first_candle(self.bars(minutes))

    def swings(self, minutes: int = 5, k: int = 2) -> pd.DataFrame:
        b = self.history(minutes)
        return self._day.cached(("swings", minutes, k), len(b), lambda: levels.swings(b, k))

    def round_numbers(self, step: float | None = None, n: int = 2) -> list[float]:
        return levels.round_numbers(self.spot, step or levels.ROUND_STEPS[self.underlying][0], n)

    def _indicator(self, name, minutes, compute):
        b = self.history(minutes)
        return self._day.cached(("indicator", name, minutes), len(b), lambda: compute(b))

    def ema(self, n: int = 20, minutes: int = 5) -> pd.Series:
        return self._indicator(("ema", n), minutes, lambda b: indicators.ema(b["close"], n))

    def atr(self, n: int = 14, minutes: int = 5) -> pd.Series:
        return self._indicator(("atr", n), minutes, lambda b: indicators.atr(b, n))

    def rsi(self, n: int = 14, minutes: int = 5) -> pd.Series:
        return self._indicator(("rsi", n), minutes, lambda b: indicators.rsi(b["close"], n))

    def supertrend(self, n: int = 10, mult: float = 3.0, minutes: int = 5) -> pd.DataFrame:
        return self._indicator(("supertrend", n, mult), minutes, lambda b: indicators.supertrend(b, n, mult))

    # -- options ---------------------------------------------------------------------

    # (the forward, "forward"), or (the spot, "spot") without a forward in the last 5 minutes.
    @cached_property
    def _forward_now(self) -> tuple[float, str]:
        f = self._day.market.forward_at(self.day, self.expiry, self.time) if self.expiry else None
        if f is None:
            return self.spot, "spot"
        return f, "forward"

    # The expiry's forward now (at most 5 minutes old), else the spot (see forward_source).
    @property
    def forward(self) -> float:
        return self._forward_now[0]

    # "forward" (chain_metrics_1m) or "spot" (no forward in the last 5 minutes).
    @property
    def forward_source(self) -> str:
        return self._forward_now[1]

    # The spot rounded to the strike step.
    @property
    def spot_atm(self) -> int:
        return int(round(self.spot / self.step) * self.step)

    # The strike nearest the forward among the expiry's strikes traded today up to now.
    @cached_property
    def atm(self) -> int:
        strikes = self._day.chain(self.expiry).strikes_traded(self.time) if self.expiry else []
        if not strikes:
            return int(round(self.forward / self.step) * self.step)
        return min(strikes, key=lambda k: abs(k - self.forward))

    # A strike from "ATM", "ATM+2" (2 strikes out of the money), "ATM-1" (1 in the money) or a number.
    def strike(self, option_type: str, spec="ATM") -> int:
        if not isinstance(spec, str):
            return int(spec)
        s = spec.replace(" ", "").upper()
        if not s.startswith("ATM"):
            raise ValueError(f"strike {spec!r}: use 'ATM', 'ATM+2', 'ATM-1' or a number")
        out_of_money = 1 if option_type.upper() == "CE" else -1
        return self.atm + out_of_money * int(s[3:] or 0) * self.step

    # The strike whose |delta| (last 5 minutes' trades) is nearest `delta`, or None.
    def strike_by_delta(self, option_type: str, delta: float) -> int | None:
        if self.expiry is None:
            return None
        quotes = [
            q for q in self._day.chain(self.expiry).fresh_quotes(option_type.upper(), self.time)
            if q.delta is not None
        ]
        if not quotes:
            return None
        return min(quotes, key=lambda q: abs(abs(q.delta) - delta)).strike

    # The option's last trade at or before now (Quote: price, iv, delta, oi, ts), or None.
    def option(self, option_type: str, strike="ATM"):
        if self.expiry is None:
            return None
        option_type = option_type.upper()
        return self._day.chain(self.expiry).quote(self.strike(option_type, strike), option_type, self.time)

    # -- positions -------------------------------------------------------------------

    # Open legs (Leg: type, strike, side, qty, entry_price, stop, target ...).
    @property
    def positions(self) -> list:
        return self._broker.positions()

    # Legs ordered but not filled yet.
    @property
    def pending(self) -> list:
        return self._broker.legs("pending") + self._broker.placed_now()

    @property
    def flat(self) -> bool:
        return not self.positions and not self.pending

    # Rs P&L of the open trades at the last traded prices, after the costs paid so far.
    @property
    def open_pnl(self) -> float:
        return self._broker.open_pnl(self.time)

    @property
    def capital(self) -> float:
        return self._broker.capital

    @property
    def trades_today(self) -> int:
        placed = sum(1 for t in self._broker.trades if t.opened.date() == self.day and t.status != "cancelled")
        return placed + (1 if self._broker.placed_now() else 0)

    # -- actions ---------------------------------------------------------------------

    # Buy an option at the next minute's open. stop_pct / target_pct: from the fill price.
    def buy(
        self, option_type: str, strike="ATM", lots: int = 1, reason: str = "", delta: float | None = None,
        stop_pct: float | None = None, target_pct: float | None = None
    ):
        return self._order(+1, option_type, strike, lots, reason, delta, stop_pct, target_pct)

    # Sell (write) an option at the next minute's open. The stop is above the fill, the target below.
    def sell(
        self, option_type: str, strike="ATM", lots: int = 1, reason: str = "", delta: float | None = None,
        stop_pct: float | None = None, target_pct: float | None = None
    ):
        return self._order(-1, option_type, strike, lots, reason, delta, stop_pct, target_pct)

    def _order(self, side, option_type, strike, lots, reason, delta, stop_pct, target_pct):
        option_type = option_type.upper()
        action = "BUY" if side > 0 else "SELL"
        if delta is not None:
            what = f"{action} {self.underlying} {option_type} delta {delta}"
            k = self.strike_by_delta(option_type, delta) if self.expiry else None
        else:
            what = f"{action} {self.underlying} {strike} {option_type}"
            k = self.strike(option_type, strike) if self.expiry else None

        if self.expiry is None:
            return self._broker.reject(self.time, what, "no option expiry in the data")
        if k is None:
            return self._broker.reject(self.time, what, "no strike traded in the last 5 minutes with a delta")
        if k not in self._day.market.strikes(self.expiry):
            return self._broker.reject(self.time, what, f"strike {k} isn't in the data for {self.expiry}")

        if self.forward_source == "forward":
            source = f"forward {self.forward:,.2f}"
        else:
            source = f"spot {self.spot:,.2f} (no forward)"
        reason = f"{reason} [ATM {self.atm} from {source}]".strip()
        return self._broker.order(self.time, option_type, k, self.expiry, side, lots, reason, stop_pct, target_pct)

    def set_stop(self, leg, price: float | None):
        self._broker.set_stop(leg, self.time, price)

    def set_target(self, leg, price: float | None):
        self._broker.set_target(leg, self.time, price)

    # Close a leg at the next minute's open (an unfilled one is cancelled).
    def exit(self, leg, reason: str):
        self._broker.exit(leg, self.time, reason)

    def exit_all(self, reason: str):
        for leg in self.positions + self.pending:
            self._broker.exit(leg, self.time, reason)

    # -- chart -----------------------------------------------------------------------

    # A horizontal line on today's chart, from now to the close.
    def mark(self, label: str, price: float):
        same = [m for m in self._day.marks if m[0] == label]
        if not same or same[-1][1] != price:
            self._day.marks.append((label, float(price), self.time))

    # A shaded price band on today's chart (the whole day unless start / end are given).
    def mark_box(self, label: str, low: float, high: float, start=None, end=None):
        if not any(b[0] == label for b in self._day.boxes):
            self._day.boxes.append((label, float(low), float(high), start, end))
