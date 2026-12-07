"""Opening range breakout: buy the ATM option in the direction the first 15 minutes break.

Idea: the first 15 minutes set the day's opening range. A move out of it often keeps
going, so buy a call on a break up and a put on a break down.

Entry (one trade a day, before 15:15):
    the first 1-minute close above the range high -> buy the ATM CE
    the first 1-minute close below the range low  -> buy the ATM PE
Exit, whichever comes first:
    stop:   the spot closes back inside the range, or the option falls 30% from the entry
    target: the option gains 2x the risk (2 x 30% = +60%)
    time:   15:15
Uses: the opening range 09:15-09:29 (1-minute highs and lows), 1-minute closes.
"""

PARAMS = {
    "range_minutes": 15,    # opening range: the first 15 minutes, 09:15-09:29
    "stop_pct": 0.30,       # option stop: 30% below the entry price
    "target_r": 2.0,        # target: 2 x the risk, i.e. +60% on the option
    "exit": "15:15",        # time exit
    "lots": 1,              # lots per trade with --sizing fixed
}
CHART_LEVELS = []           # the opening range is drawn as a band (ctx.mark_box)


def on_minute(ctx):
    p, today = ctx.params, ctx.today
    rng = ctx.opening_range(p["range_minutes"])
    if rng is None:
        return                                  # the range isn't complete yet
    high, low = rng
    ctx.mark_box("Opening range", low, high)

    if ctx.next_minute >= p["exit"]:
        ctx.exit_all(f"{p['exit']} exit")
        return

    # Spot stop: back inside the range
    for leg in ctx.positions:
        if leg.type == "CE" and ctx.spot < high:
            ctx.exit(leg, f"spot {ctx.spot:,.0f} back below the range high {high:,.0f}")
        elif leg.type == "PE" and ctx.spot > low:
            ctx.exit(leg, f"spot {ctx.spot:,.0f} back above the range low {low:,.0f}")

    if today.get("traded"):
        return
    stop, target = p["stop_pct"], p["stop_pct"] * p["target_r"]
    if ctx.spot > high:
        ctx.buy(
            "CE", "ATM", reason=f"close {ctx.spot:,.0f} above the range high {high:,.0f}",
            stop_pct=stop, target_pct=target
        )
        today["traded"] = True
    elif ctx.spot < low:
        ctx.buy(
            "PE", "ATM", reason=f"close {ctx.spot:,.0f} below the range low {low:,.0f}",
            stop_pct=stop, target_pct=target
        )
        today["traded"] = True
