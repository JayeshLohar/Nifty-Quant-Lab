"""Paper broker: fills, stops and targets, expiry settlement and capital.

The rules (README.md, "Rules the simulator applies"):
- An order placed at minute t fills at the open of the option's next trade (t+1 or later),
  plus slippage against us. An entry with no trade within 5 minutes is cancelled.
- Stops and targets fill at the trigger price, or at the open if the minute opens beyond it.
  A minute reaching both counts as the stop. Stop fills pay extra slippage.
- All-or-none trades: the legs placed in one minute are one trade. If one entry leg doesn't
  fill, the trade's other pending legs are cancelled and its filled legs are closed.
- Legs open after the close on their expiry day settle at intrinsic value (no exit costs).
- The capital changes by each trade's net P&L when the trade closes.

Usage (runner.py and context.py do this):
    broker = Broker(market, capital=100_000, sizing="fixed", lots=1)
    broker.chain = lambda expiry: market.chain(day, expiry)
    broker.on_minute(ts)                       # fills, stops / targets at minute ts
    leg = broker.order(ts, "CE", 24000, expiry, side=+1, lots=1, reason="breakout")
    broker.end_of_minute(ts, spot)             # this minute's new legs become one trade
    broker.end_of_day(day); broker.settle(day)
"""

import itertools
from dataclasses import dataclass, field
from datetime import date

import pandas as pd

from simulator.costs import FEES, Costs, margin

ENTRY_WAIT = pd.Timedelta(minutes=5)     # an entry with no trade within 5 minutes is cancelled
MAX_MARGIN_USE = 0.8                     # capital sizing uses at most 80% of capital as margin
MAX_LOTS = 50
TICK = 0.05                              # lowest option price


# One option position: pending, then open, then closed (or cancelled before it filled).
@dataclass(eq=False)
class Leg:
    id: int
    underlying: str
    expiry: date
    type: str                    # CE / PE
    strike: int
    side: int                    # +1 bought, -1 sold
    lots: int                    # per unit of the trade; qty = lots x the trade's size x lot size
    reason: str
    placed: pd.Timestamp
    stop_pct: float | None = None
    target_pct: float | None = None
    trade: "Trade" = None
    status: str = "pending"      # pending / open / closed / cancelled, or skipped (never placed)
    qty: int = 0
    entry_ts: pd.Timestamp = None
    entry_price: float = None
    entry_cost: float = 0.0
    exit_ts: pd.Timestamp = None
    exit_price: float = None
    exit_cost: float = 0.0
    exit_reason: str = ""
    stop: float | None = None
    target: float | None = None
    exit_order: tuple | None = None       # (ts placed, reason) of an exit waiting to fill
    slippage: float = 0.0                 # Rs lost to slippage on its fills
    mark: float | None = None             # last known price (kept overnight, for the open P&L)
    history: list = field(default_factory=list)   # (ts, stop, target) each time they change

    @property
    def label(self) -> str:
        return f"{self.underlying} {self.strike} {self.type}"

    @property
    def action(self) -> str:
        return "BUY" if self.side > 0 else "SELL"

    # Rs P&L before costs if closed at this price.
    def gross(self, price: float) -> float:
        return self.side * (price - self.entry_price) * self.qty

    # Rs P&L after costs, once closed.
    @property
    def net(self) -> float:
        return self.gross(self.exit_price) - self.entry_cost - self.exit_cost

    # True if the leg was open at some point of `day`.
    def open_on(self, day: date) -> bool:
        if self.entry_ts is None or self.entry_ts.date() > day:
            return False
        return self.exit_ts is None or self.exit_ts.date() >= day


# The legs a strategy opened in one minute.
@dataclass(eq=False)
class Trade:
    id: int
    legs: list[Leg]
    opened: pd.Timestamp
    capital_before: float
    size: int = 0                # lots multiplier (fixed lots or sized from capital)
    margin: float = 0.0
    status: str = "pending"      # pending / open / closed / cancelled
    closed: pd.Timestamp = None
    net: float = 0.0
    capital_after: float = None
    notes: list = field(default_factory=list)
    partial_fill: str | None = None       # set when a leg didn't fill and the trade was closed (all-or-none)


class Broker:
    def __init__(self, market, capital: float, sizing: str = "fixed", lots: int = 1, costs: Costs | None = None):
        self.m = market
        self.capital = float(capital)
        self.sizing = sizing
        self.fixed_lots = lots
        self.costs = costs or Costs()
        self.trades: list[Trade] = []        # every trade that was placed (not skipped)
        self.active: list[Trade] = []        # trades not yet closed
        self.orders: list[dict] = []         # every order: filled, cancelled, skipped
        self.skipped: list[dict] = []
        self.chain = None                    # expiry -> today's OptionChain, set each day by the runner
        self._new: list[Leg] = []            # entry legs placed this minute
        self._leg_ids = itertools.count(1)
        self._trade_ids = itertools.count(1)

    # -- legs ------------------------------------------------------------------------

    def legs(self, *statuses: str) -> list[Leg]:
        return [leg for t in self.active for leg in t.legs if leg.status in statuses]

    # Open legs as the strategy sees them: a trade being closed for a partial fill is already gone.
    def positions(self) -> list[Leg]:
        return [leg for leg in self.legs("open") if leg.trade.partial_fill is None]

    # Entry legs placed this minute (they become a trade at end_of_minute).
    def placed_now(self) -> list[Leg]:
        return list(self._new)

    # Every leg that was open at some point of `day`.
    def legs_on(self, day: date) -> list[Leg]:
        return [leg for t in self.trades for leg in t.legs if leg.open_on(day)]

    def margin_in_use(self) -> float:
        return sum(t.margin for t in self.active)

    # The leg's last traded price at or before ts: today's, else the last one seen before.
    def last_price(self, leg: Leg, ts: pd.Timestamp) -> float | None:
        quote = self.chain(leg.expiry).quote(leg.strike, leg.type, ts)
        if quote is not None:
            leg.mark = quote.price
        return leg.mark

    # Rs P&L of the active trades marked at the last traded prices, after the costs paid so far.
    def open_pnl(self, ts: pd.Timestamp) -> float:
        total = 0.0
        for t in self.active:
            for leg in t.legs:
                if leg.status == "closed":
                    total += leg.net
                elif leg.status == "open":
                    price = self.last_price(leg, ts)
                    if price is None:
                        price = leg.entry_price
                    total += leg.gross(price) - leg.entry_cost
        return total

    def equity(self, ts: pd.Timestamp) -> float:
        return self.capital + self.open_pnl(ts)

    # -- orders from the strategy ----------------------------------------------------

    # A new entry leg; the legs placed in one minute become one trade at end_of_minute.
    def order(self, now, option_type, strike, expiry, side, lots, reason, stop_pct=None, target_pct=None) -> Leg:
        leg = Leg(
            next(self._leg_ids), self.m.underlying, expiry, option_type, int(strike), side, int(lots), reason,
            now, stop_pct, target_pct
        )
        self._new.append(leg)
        return leg

    # Close a leg at the next minute's open (or cancel it if it hasn't filled yet).
    def exit(self, leg: Leg, now: pd.Timestamp, reason: str):
        if leg.status == "pending" and leg in self._new:      # placed this minute: just withdraw it
            self._new.remove(leg)
            leg.status = "cancelled"
        elif leg.status == "pending":
            self._cancel(leg, now, f"cancelled: {reason}")
        elif leg.status == "open" and leg.exit_order is None:
            leg.exit_order = (now, reason)

    def set_stop(self, leg: Leg, now: pd.Timestamp, price: float | None):
        leg.stop = price
        leg.history.append((now, leg.stop, leg.target))

    def set_target(self, leg: Leg, now: pd.Timestamp, price: float | None):
        leg.target = price
        leg.history.append((now, leg.stop, leg.target))

    # An order the strategy asked for that can't be placed (no strike, no data, no capital ...).
    def reject(self, now: pd.Timestamp, what: str, reason: str):
        self.skipped.append({"ts": now, "what": what, "reason": reason})
        self.orders.append({"placed": now, "status": "skipped", "option": what, "reason": reason})

    # Turn this minute's new legs into one trade: size it and check the capital can afford it.
    def end_of_minute(self, now: pd.Timestamp, spot: float):
        legs, self._new = self._new, []
        if not legs:
            return
        what = " + ".join(f"{leg.action} {leg.label}" for leg in legs)
        for leg in legs:
            leg.status = "skipped"          # until the trade is placed below

        specs = []
        for leg in legs:
            quote = self.chain(leg.expiry).quote(leg.strike, leg.type, now)
            if quote is None or quote.ts < now - ENTRY_WAIT:
                return self.reject(now, what, f"{leg.label} hasn't traded in the last 5 minutes")
            specs.append({
                "type": leg.type, "strike": leg.strike, "side": leg.side,
                "qty": leg.lots * self.m.lot_size, "price": quote.price
            })

        rates = self.costs.rates["margin"]
        expiry_day = any(leg.expiry == now.date() for leg in legs)
        extra = rates["expiry_day_extra_pct"] if expiry_day else 0.0
        per_lot = margin(specs, spot, rates["naked_pct"], extra)
        size, problem = self._size(legs, per_lot)
        if problem:
            return self.reject(now, what, problem)

        trade = Trade(next(self._trade_ids), legs, now, self.capital, size=size, margin=per_lot * size)
        for leg in legs:
            leg.trade = trade
            leg.qty = leg.lots * size * self.m.lot_size
            leg.status = "pending"
        self.trades.append(trade)
        self.active.append(trade)

    # (size, None): the trade's size in multiples of the legs' lots; (None, why) if the capital can't afford it.
    def _size(self, legs: list, per_lot: float) -> tuple[int | None, str | None]:
        max_size = max(1, MAX_LOTS // max(leg.lots for leg in legs))
        if self.sizing == "capital":
            budget = self.capital * MAX_MARGIN_USE - self.margin_in_use()
            size = min(int(budget // per_lot), max_size) if per_lot > 0 else max_size
            if size < 1:
                problem = (
                    f"capital Rs {self.capital:,.0f} (Rs {budget:,.0f} usable) "
                    f"can't afford the margin of Rs {per_lot:,.0f} per lot"
                )
                return None, problem
            return size, None

        size = self.fixed_lots
        free = self.capital - self.margin_in_use()
        if per_lot * size > free:
            problem = (
                f"capital Rs {free:,.0f} free can't afford the margin of "
                f"Rs {per_lot * size:,.0f} for {size} lot(s)"
            )
            return None, problem
        return size, None

    # -- market events (the runner calls these) ----------------------------------------

    # Minute ts has traded: fill waiting orders at its open, then check stops and targets.
    def on_minute(self, ts: pd.Timestamp):
        for leg in self.legs("pending"):
            if leg.status != "pending":           # cancelled above with the rest of its trade
                continue
            candle = self.chain(leg.expiry).candle(leg.strike, leg.type, ts)
            if candle is not None and ts > leg.placed:
                self._fill_entry(leg, ts, float(candle["open"]))
            elif ts - leg.placed > ENTRY_WAIT:
                self._cancel(leg, ts, "cancelled: no trade within 5 minutes of the order", unfilled=True)

        for leg in self.legs("open"):
            candle = self.chain(leg.expiry).candle(leg.strike, leg.type, ts)
            if candle is None:
                continue
            if leg.exit_order and ts > leg.exit_order[0]:
                self._fill_exit(leg, ts, float(candle["open"]), leg.exit_order[1])
                continue
            hit = self._trigger(leg, candle)
            if hit:
                price, kind = hit
                self._fill_exit(leg, ts, price, f"{kind} {price:.2f}", stop=kind == "stop")

    # (fill price, 'stop' / 'target') if this candle reaches the leg's stop or target.
    @staticmethod
    def _trigger(leg: Leg, candle: pd.Series) -> tuple[float, str] | None:
        o, h, l = float(candle["open"]), float(candle["high"]), float(candle["low"])
        if leg.side > 0:                                   # long: stop below, target above
            if leg.stop is not None and l <= leg.stop:
                return min(o, leg.stop), "stop"
            if leg.target is not None and h >= leg.target:
                return max(o, leg.target), "target"
        else:                                              # short: stop above, target below
            if leg.stop is not None and h >= leg.stop:
                return max(o, leg.stop), "stop"
            if leg.target is not None and l <= leg.target:
                return min(o, leg.target), "target"
        return None

    # After the close: cancel entries that never filled (closing the rest of their trades),
    # fill waiting exits at the day's last price.
    def end_of_day(self, day: date):
        last_ts = self.m.minutes(day).index[-1]
        for leg in self.legs("pending"):
            if leg.status == "pending":
                self._cancel(leg, last_ts, "cancelled: no trade before the close", unfilled=True)
        for leg in self.legs("open"):
            if not leg.exit_order:
                continue
            quote = self.chain(leg.expiry).quote(leg.strike, leg.type, last_ts)
            if quote is None:
                continue
            filled_at = quote.ts if quote.ts > leg.exit_order[0] else last_ts
            self._fill_exit(
                leg, filled_at, quote.price,
                f"{leg.exit_order[1]} (no trade after the order: day's last price)"
            )

    # Legs expiring today settle at intrinsic value against the official close. (A leg whose
    # expiry day is missing from the spot data settles on the next day, at the expiry's
    # official close if there is one.)
    def settle(self, day: date):
        ts = self.m.minutes(day).index[-1]
        for leg in [leg for leg in self.legs("open") if leg.expiry <= day]:
            settle_day = leg.expiry if leg.expiry in self.m.closes else day
            close, source = self.m.settlement(settle_day)
            if leg.type == "CE":
                intrinsic = max(close - leg.strike, 0.0)
            else:
                intrinsic = max(leg.strike - close, 0.0)
            stt = self.costs.exercise(intrinsic, leg.qty, day) if leg.side > 0 and intrinsic > 0 else 0.0
            note = "" if source == "official" else " (proxy: no official close)"
            self._close(
                leg, ts, intrinsic, stt, f"expiry settlement at {close:,.2f}{note}", "settlement",
                fees={"stt": stt}
            )

    # End of the simulation: close every open leg at its last price, cancel the rest.
    def close_all(self, ts: pd.Timestamp, reason: str):
        for leg in self.legs("pending"):
            self._cancel(leg, ts, f"cancelled: {reason}")
        for leg in self.legs("open"):
            price = self.last_price(leg, ts)
            if price is None:
                price = leg.entry_price
            self._fill_exit(leg, ts, price, reason)

    # -- fills -------------------------------------------------------------------------

    def _fill_entry(self, leg: Leg, ts: pd.Timestamp, traded: float):
        buy = leg.side > 0
        price = max(traded + leg.side * self.costs.slippage(leg.underlying, traded), TICK)
        slip = abs(price - traded) * leg.qty
        fees = self.costs.fees(self.m.exchange, price, leg.qty, buy=buy, day=ts.date())

        leg.status = "open"
        leg.entry_ts = ts
        leg.entry_price = price
        leg.entry_cost = sum(fees.values())
        leg.slippage += slip
        if leg.stop_pct is not None and leg.stop is None:
            leg.stop = price * (1 - leg.side * leg.stop_pct)
        if leg.target_pct is not None and leg.target is None:
            leg.target = price * (1 + leg.side * leg.target_pct)
        leg.history.append((ts, leg.stop, leg.target))
        leg.trade.status = "open"
        self._record(leg, "entry", leg.placed, ts, price, leg.entry_cost, leg.reason, buy=buy, fees=fees, slippage=slip)

    def _fill_exit(self, leg: Leg, ts: pd.Timestamp, traded: float, reason: str, stop: bool = False):
        price = max(traded - leg.side * self.costs.slippage(leg.underlying, traded, stop=stop), TICK)
        slip = abs(price - traded) * leg.qty
        leg.slippage += slip
        fees = self.costs.fees(self.m.exchange, price, leg.qty, buy=leg.side < 0, day=ts.date())
        kind = "stop" if stop else "exit"
        self._close(leg, ts, price, sum(fees.values()), reason, kind, fees=fees, slippage=slip)

    def _close(
        self, leg: Leg, ts, price: float, cost: float, reason: str, kind: str, fees: dict | None = None,
        slippage: float = 0.0
    ):
        placed = leg.exit_order[0] if leg.exit_order else ts
        leg.status = "closed"
        leg.exit_ts = ts
        leg.exit_price = price
        leg.exit_cost = cost
        leg.exit_reason = reason
        leg.exit_order = None
        self._record(
            leg, kind, placed, ts, price, cost, reason, buy=leg.side < 0, pnl=leg.net, fees=fees,
            slippage=slippage
        )
        self._check_trade(leg.trade, ts)

    # Cancel a pending leg. unfilled: the broker cancelled it because it didn't fill, so the
    # rest of a multi-leg trade goes too (all-or-none).
    def _cancel(self, leg: Leg, ts, reason: str, unfilled: bool = False):
        leg.status = "cancelled"
        leg.exit_reason = reason
        self.orders.append({
            "placed": leg.placed, "status": "cancelled", "trade": leg.trade.id, "leg": leg.id,
            "option": leg.label, "reason": f"{leg.reason}: {reason}"
        })
        trade = leg.trade
        if len(trade.legs) > 1:
            trade.notes.append(f"{leg.label} not filled ({reason})")
            if unfilled and trade.partial_fill is None:
                self._close_partial(trade, leg, ts)
        self._check_trade(trade, ts)

    # All-or-none: cancel the trade's other pending legs and close its open ones at their next trade.
    def _close_partial(self, trade: Trade, unfilled: Leg, ts):
        reason = f"partial fill: {unfilled.label} did not fill, trade closed"
        trade.partial_fill = reason
        trade.notes.append(reason)
        for leg in trade.legs:
            if leg.status == "pending":
                self._cancel(leg, ts, f"cancelled: {reason}")
            elif leg.status == "open" and leg.exit_order is None:
                leg.exit_order = (ts, reason)

    # A trade closes when none of its legs is pending or open; its net P&L then moves the capital.
    def _check_trade(self, trade: Trade, ts):
        if trade not in self.active or any(leg.status in ("pending", "open") for leg in trade.legs):
            return
        self.active.remove(trade)
        filled = [leg for leg in trade.legs if leg.status == "closed"]
        if not filled:
            trade.status = "cancelled"
            return
        trade.status = "closed"
        trade.closed = ts
        trade.net = sum(leg.net for leg in filled)
        self.capital += trade.net
        trade.capital_after = self.capital

    # One filled order; costs is the sum of the FEES columns, slippage is in Rs (not in costs).
    def _record(
        self, leg: Leg, kind: str, placed, ts, price: float, cost: float, reason: str, buy: bool, pnl=None,
        fees: dict | None = None, slippage: float = 0.0
    ):
        fees = fees or {}
        self.orders.append({
            "placed": placed, "filled": ts, "status": "filled", "kind": kind, "trade": leg.trade.id, "leg": leg.id,
            "action": "BUY" if buy else "SELL", "option": leg.label, "expiry": leg.expiry,
            "lots": leg.qty // self.m.lot_size, "qty": leg.qty, "price": round(price, 2), "costs": round(cost, 2),
            **{k: round(fees.get(k, 0.0), 2) for k in FEES}, "slippage": round(slippage, 2),
            "reason": reason, "pnl": None if pnl is None else round(pnl, 2),
        })
