"""Level breakout and retest: buy the ATM option when a broken key level holds on a retest.

Idea: a break of the previous day / week / month high is more reliable when price comes
back to the level and it holds as support (lows mirrored: broken support holds as resistance).

Levels: previous day, week and month high (pdh pwh pmh) and low (pdl pwl pml).
Entry (5-minute closes, one position at a time, each level once a day, before 15:15):
    breakout: a close above a high (the bar before closed at or below it)
    retest:   within 30 minutes, a bar whose low comes within 10 points of the level and
              that closes above it -> buy the ATM CE
              (a close back below the level first cancels the breakout)
    mirror for the lows -> buy the ATM PE
Exit, whichever comes first:
    stop:   a 5-minute close back below the level (above it for a PE)
    target: the spot reaches the next of these levels up (down for a PE)
    time:   15:15
Uses: levels.py (pdh pdl pwh pwl pmh pml), 5-minute bars.
"""

PARAMS = {
    "bar_minutes": 5,
    "retest_minutes": 30,   # the retest must come within 30 minutes of the breakout
    "retest_points": 10,    # the retest bar's low within 10 points of the level
    "exit": "15:15",
    "lots": 1,
}
HIGHS, LOWS = ("pdh", "pwh", "pmh"), ("pdl", "pwl", "pml")
CHART_LEVELS = [*HIGHS, *LOWS]


def on_minute(ctx):
    p, today = ctx.params, ctx.today
    if ctx.next_minute >= p["exit"]:
        ctx.exit_all(f"{p['exit']} exit")
        return
    levels = {k: ctx.levels[k] for k in HIGHS + LOWS if ctx.levels[k] is not None}
    trade = today.get("trade")
    if trade and ctx.positions and trade["target"] is not None:
        _check_target(ctx, trade)

    if not ctx.bar_closed(p["bar_minutes"]):
        return
    bars = ctx.bars(p["bar_minutes"])
    bar = bars.iloc[-1]
    prev_close = bars["close"].iloc[-2] if len(bars) > 1 else bar["open"]
    if trade and ctx.positions:
        _check_stop(ctx, trade, bar)
    if not ctx.flat:
        return
    _look_for_retest(ctx, levels, bar, prev_close)


# Target: the spot reaches the next level, checked every minute.
def _check_target(ctx, trade):
    bar = ctx.bars1.iloc[-1]
    if trade["up"]:
        reached = bar["high"] >= trade["target"]
    else:
        reached = bar["low"] <= trade["target"]
    if reached:
        ctx.exit_all(f"target: spot reached {trade['target_name']} {trade['target']:,.0f}")


# Stop: a close back through the level.
def _check_stop(ctx, trade, bar):
    if trade["up"] and bar["close"] < trade["level"]:
        ctx.exit_all(f"close {bar['close']:,.0f} back below {trade['name']} {trade['level']:,.0f}")
    elif not trade["up"] and bar["close"] > trade["level"]:
        ctx.exit_all(f"close {bar['close']:,.0f} back above {trade['name']} {trade['level']:,.0f}")


# Arm a level on its breakout, drop it when the close breaks back or the window passes,
# and enter on the first retest.
def _look_for_retest(ctx, levels, bar, prev_close):
    p, today = ctx.params, ctx.today
    armed, done = today.setdefault("armed", {}), today.setdefault("done", set())
    window = p["retest_minutes"] * 60
    for name, level in levels.items():
        if name in done:
            continue
        up = name in HIGHS
        if up:
            broke_out = prev_close <= level < bar["close"]
            broke_back = bar["close"] < level
            retested = bar["low"] <= level + p["retest_points"]
        else:
            broke_out = prev_close >= level > bar["close"]
            broke_back = bar["close"] > level
            retested = bar["high"] >= level - p["retest_points"]

        if name not in armed:
            if broke_out:
                armed[name] = bar.name
            continue
        since = armed[name]
        if broke_back or (bar.name - since).total_seconds() > window:
            del armed[name]
        elif retested:
            del armed[name]
            done.add(name)
            _enter(ctx, name, level, up, levels, since)
            return


# Buy the ATM CE (up) or PE and note the level, and the next level as the target.
def _enter(ctx, name, level, up, levels, since):
    spot = ctx.spot
    if up:
        beyond = {k: v for k, v in levels.items() if v > spot}
        target_name = min(beyond, key=beyond.get) if beyond else None      # the nearest level above
    else:
        beyond = {k: v for k, v in levels.items() if v < spot}
        target_name = max(beyond, key=beyond.get) if beyond else None      # the nearest level below
    ctx.today["trade"] = {
        "name": name, "level": level, "up": up, "target_name": target_name,
        "target": beyond.get(target_name)
    }
    if target_name:
        ctx.mark(f"target {target_name}", beyond[target_name])
    side = "CE" if up else "PE"
    reason = (
        f"retest of {name} {level:,.0f} after the {since:%H:%M} breakout "
        f"{'up' if up else 'down'}, spot {spot:,.0f}"
    )
    ctx.buy(side, "ATM", reason=reason)
