"""Support / resistance bounce: buy the ATM option when a 5-minute rejection candle forms at a level.

Idea: price often turns at levels many traders watch. A hammer or a bullish engulfing bar
at support shows buyers stepping in (a shooting star or bearish engulfing at resistance,
sellers), so trade the bounce back toward the next level.

Levels: previous day / week / month high and low, confirmed 5-minute swing highs and lows
(this and the previous 5 days, confirmed 2 bars later), round numbers (NIFTY 100s,
SENSEX 500s). A level below the bar's close is support, above it resistance.
Entry (5-minute bars, one position at a time, at most 3 trades a day, before 15:15):
    support:    the bar's low comes within 10 points of a level, the bar closes above it,
                and the bar is a hammer or a bullish engulfing -> buy the ATM CE
    resistance: the mirror (high within 10 points, close below, shooting star or
                bearish engulfing) -> buy the ATM PE
Exit, whichever comes first:
    stop:   the spot closes 10 points beyond the level (below support / above resistance)
    target: the spot reaches the nearest opposite level (at least 10 points away)
    time:   15:15
Uses: levels.py (pdh pdl pwh pwl pmh pml, swings, round numbers), candles.py patterns.
"""

from simulator import candles

PARAMS = {
    "bar_minutes": 5,
    "touch_points": 10,     # the bar's low / high within 10 points of the level
    "stop_points": 10,      # stop: a close this far beyond the level
    "swing_k": 2,           # a swing needs 2 bars on each side
    "round_step": 0,        # round numbers every N points (0: NIFTY 100, SENSEX 500)
    "max_trades": 3,        # per day
    "exit": "15:15",
    "lots": 1,
}
DAY_LEVELS = ("pdh", "pdl", "pwh", "pwl", "pmh", "pml")
CHART_LEVELS = list(DAY_LEVELS)


# Every support / resistance level now: name -> price.
def _levels(ctx) -> dict:
    p = ctx.params
    out = {k: ctx.levels[k] for k in DAY_LEVELS if ctx.levels[k] is not None}
    sw = ctx.swings(p["bar_minutes"], p["swing_k"])
    for ts, row in sw.iterrows():
        out[f"swing {row['kind']} {ts:%d %b %H:%M}"] = float(row["price"])
    for x in ctx.round_numbers(p["round_step"] or None, n=3):
        out[f"round {x:,.0f}"] = x
    return out


def on_minute(ctx):
    p, today = ctx.params, ctx.today
    if ctx.next_minute >= p["exit"]:
        ctx.exit_all(f"{p['exit']} exit")
        return

    trade = today.get("trade")
    if trade and ctx.positions:
        _check_exits(ctx, trade)

    if not ctx.bar_closed(p["bar_minutes"]) or not ctx.flat or ctx.trades_today >= p["max_trades"]:
        return
    bars = ctx.bars(p["bar_minutes"])
    if len(bars) < 2:
        return
    _look_for_entry(ctx, bars)


# Stop and target on the spot, every minute.
def _check_exits(ctx, trade):
    p = ctx.params
    if trade["up"] and ctx.spot < trade["level"] - p["stop_points"]:
        ctx.exit_all(f"spot {ctx.spot:,.0f} below support {trade['name']} {trade['level']:,.0f}")
    elif not trade["up"] and ctx.spot > trade["level"] + p["stop_points"]:
        ctx.exit_all(f"spot {ctx.spot:,.0f} above resistance {trade['name']} {trade['level']:,.0f}")
    elif trade["target"] is not None and _reached(ctx.spot, trade["target"], trade["up"]):
        ctx.exit_all(f"target {trade['target_name']} {trade['target']:,.0f}")


# A rejection candle on the last closed bar at a level it touched -> buy the bounce.
def _look_for_entry(ctx, bars):
    bar, tol = bars.iloc[-1], ctx.params["touch_points"]
    hammer, bull_engulf = bool(candles.hammer(bars).iloc[-1]), bool(candles.bullish_engulfing(bars).iloc[-1])
    star, bear_engulf = bool(candles.shooting_star(bars).iloc[-1]), bool(candles.bearish_engulfing(bars).iloc[-1])
    bullish, bearish = hammer or bull_engulf, star or bear_engulf
    if not bullish and not bearish:
        return

    levels = _levels(ctx)
    close = float(bar["close"])
    if bullish:
        touched = {k: v for k, v in levels.items() if abs(bar["low"] - v) <= tol and close > v}
        if touched:
            name = max(touched, key=touched.get)                  # the highest support touched
            above = {k: v for k, v in levels.items() if v >= close + tol}
            target = min(above, key=above.get) if above else None    # the nearest level above
            _enter(ctx, "CE", name, touched[name], above, target, "hammer" if hammer else "bullish engulfing")
            return
    if bearish:
        touched = {k: v for k, v in levels.items() if abs(bar["high"] - v) <= tol and close < v}
        if touched:
            name = min(touched, key=touched.get)                  # the lowest resistance touched
            below = {k: v for k, v in levels.items() if v <= close - tol}
            target = max(below, key=below.get) if below else None    # the nearest level below
            _enter(ctx, "PE", name, touched[name], below, target, "shooting star" if star else "bearish engulfing")


def _reached(spot: float, target: float, up: bool) -> bool:
    return spot >= target if up else spot <= target


def _enter(ctx, option_type, name, level, targets, target_name, pattern):
    up = option_type == "CE"
    target = targets.get(target_name)
    ctx.today["trade"] = {"up": up, "name": name, "level": level, "target_name": target_name, "target": target}
    ctx.mark(f"{'support' if up else 'resistance'}: {name}", level)
    if target is not None:
        ctx.mark(f"target: {target_name}", target)
    reason = f"{pattern} at {'support' if up else 'resistance'} {name} {level:,.0f}, close {ctx.spot:,.0f}"
    ctx.buy(option_type, "ATM", reason=reason)
