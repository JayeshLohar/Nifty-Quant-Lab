"""Runs a strategy minute by minute over a date range.

For each trading day, for each minute 09:15 .. 15:29:
    1. the broker fills the orders placed the minute before (at this minute's open) and
       checks stops and targets on this minute's option candles;
    2. the strategy sees the market as of this minute's close (context.py) and may place
       orders, which fill next minute;
    3. the capital, and the equity with the open P&L, after this minute are recorded.
After the close, entries that never filled are cancelled, waiting exits fill at the
day's last price, and legs expiring today settle. Positions still open after the last
day are closed at their last price.

A strategy is a module with PARAMS, on_minute(ctx) and optionally CHART_LEVELS (see
strategies/orb.py and README.md, "How a strategy file works").

Usage:
    result = runner.run(orb, "orb", "NIFTY", date(2025, 1, 1), date(2025, 12, 31), capital=100_000)
    result.closed_trades          # broker Trades, in the order they closed
    result.equity                 # per minute: capital, equity
"""

from dataclasses import dataclass
from datetime import date

import pandas as pd

from simulator.broker import Broker
from simulator.context import Context, Day
from simulator.costs import Costs
from simulator.data import Market


# What a day's chart needs besides the market data and the trades.
@dataclass
class DayRecord:
    levels: dict                 # the strategy's CHART_LEVELS and their values
    marks: list                  # ctx.mark lines
    boxes: list                  # ctx.mark_box bands
    options: dict                # "NIFTY 24000 CE" -> that day's candles of a traded option
    vwap: tuple | None = None    # None: no VWAP line; else the k of its bands to draw (() for the line only)


@dataclass
class Result:
    strategy: str
    underlying: str
    from_day: date
    to_day: date
    params: dict
    capital: float               # starting capital
    sizing: str
    lots: int
    market: Market
    broker: Broker
    equity: pd.DataFrame         # index ts; capital (closed trades only), equity (with open P&L)
    days: dict                   # date -> DayRecord, for the days that get a chart

    @property
    def closed_trades(self) -> list:
        closed = [t for t in self.broker.trades if t.status == "closed"]
        return sorted(closed, key=lambda t: (t.closed, t.id))


# From CHART_LEVELS: "vwap" -> () (the line only), "vwap_bands" -> (1, 2) standard deviations,
# "vwap_bands:1.5" -> (1.5,); None when neither is there.
def _vwap_bands_to_draw(chart_levels: list[str]) -> tuple | None:
    names = [k for k in chart_levels if k.startswith("vwap")]
    if not names:
        return None
    ks = set()
    for name in names:
        if name == "vwap_bands":
            ks.update([1.0, 2.0])
        elif name.startswith("vwap_bands:"):
            ks.add(float(name.split(":", 1)[1]))
    return tuple(sorted(ks))


# Simulate `strategy` (a module) and return everything the report and charts need.
# chart_every_day: keep a day chart for days without trades too (single-day runs).
# slippage: None (costs.toml), "1" (points per fill), "0.5%" (of the price) or "2x" (costs.toml x 2).
def run(
    strategy, name: str, underlying: str, from_day: date, to_day: date, capital: float,
    sizing: str = "fixed", lots: int | None = None, params: dict | None = None,
    chart_every_day: bool = False, slippage: str | None = None, log=print
) -> Result:
    params = {**strategy.PARAMS, **(params or {})}
    lots = lots or params.get("lots", 1)
    chart_levels = list(getattr(strategy, "CHART_LEVELS", []))
    vwap = _vwap_bands_to_draw(chart_levels)
    chart_levels = [k for k in chart_levels if not k.startswith("vwap")]

    market = Market(underlying, from_day, to_day)
    if not market.days:
        raise SystemExit(f"No {underlying} trading days with data between {from_day} and {to_day}")
    broker = Broker(market, capital, sizing, lots, costs=Costs(slippage=slippage))
    state = {}           # the strategy's notes kept across days (ctx.state)
    rows = []            # (ts, capital, equity) per minute
    records = {}         # date -> DayRecord
    month = None

    for day in market.days:
        if log and day.strftime("%Y-%m") != month:
            month = day.strftime("%Y-%m")
            log(f"  {month}  capital Rs {broker.capital:,.0f}")

        d = Day(market, day)
        _run_day(strategy, d, broker, params, state, rows)
        legs = broker.legs_on(day)
        if legs or chart_every_day:
            records[day] = _day_record(d, legs, chart_levels, vwap)

    last = market.minutes(market.days[-1]).index[-1]
    broker.close_all(last, "end of the simulation")
    rows[-1] = (last, broker.capital, broker.capital)
    equity = pd.DataFrame(rows, columns=["ts", "capital", "equity"]).set_index("ts")
    return Result(
        name, underlying, from_day, to_day, params, float(capital), sizing, lots, market, broker, equity,
        records
    )


# One trading day minute by minute, then the close: unfilled entries cancelled, waiting exits
# filled, expiring legs settled. Appends (ts, capital, equity) per minute to rows.
def _run_day(strategy, d: Day, broker: Broker, params: dict, state: dict, rows: list):
    broker.chain = d.chain
    minutes = d.market.minutes(d.day)
    today = {}       # the strategy's notes for today (ctx.today)
    for i, ts in enumerate(minutes.index):
        broker.on_minute(ts)
        ctx = Context(d, minutes.iloc[:i + 1], broker, params, today, state)
        strategy.on_minute(ctx)
        broker.end_of_minute(ts, ctx.spot)
        rows.append((ts, broker.capital, broker.equity(ts)))
    broker.end_of_day(d.day)
    broker.settle(d.day)
    rows[-1] = (ts, broker.capital, broker.equity(ts))     # the close, after settlement


# What the day's chart needs: the levels, the strategy's marks and bands, the traded options' candles.
def _day_record(d: Day, legs: list, chart_levels: list[str], vwap: tuple | None) -> DayRecord:
    options = {}
    for leg in legs:
        series = d.chain(leg.expiry).series(leg.strike, leg.type)
        if series is not None:
            options[leg.label] = series
    levels = {k: d.levels.get(k) for k in chart_levels}
    return DayRecord(levels, d.marks, d.boxes, options, vwap)
