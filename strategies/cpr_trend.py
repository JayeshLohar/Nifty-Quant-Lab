"""Narrow CPR trend day: on a narrow-CPR day, buy the breakout of the previous day's high / low in the 09:30 direction.

Idea: a narrow central pivot range (the previous day was balanced) often comes before a
trending day. If the price is already outside the CPR at 09:30, trade a break of the
previous day's extreme in that direction.

Filter: CPR width (TC - BC) below 0.2% of the pivot.
Entry (one trade a day, 5-minute bars from 09:30, before 15:15):
    the price at 09:30 above TC -> buy the ATM CE on the first 5-minute close above the
    previous day high
    the price at 09:30 below BC -> buy the ATM PE on the first 5-minute close below the
    previous day low
Exit, whichever comes first:
    stop: a 5-minute close back inside the CPR (below TC for a CE, above BC for a PE)
    time: 15:15
Uses: levels.py (pivot, bc, tc, cpr_width_pct, pdh, pdl), 5-minute bars.
"""

PARAMS = {
    "max_width_pct": 0.2,   # narrow CPR: width below 0.2% of the pivot
    "check": "09:30",       # the price at 09:30 (the 09:29 close) sets the direction
    "bar_minutes": 5,
    "exit": "15:15",
    "lots": 1,
}
CHART_LEVELS = ["tc", "pivot", "bc", "pdh", "pdl"]


def on_minute(ctx):
    p, today, lv = ctx.params, ctx.today, ctx.levels
    if lv["cpr_width_pct"] is None or lv["cpr_width_pct"] >= p["max_width_pct"]:
        return
    if ctx.next_minute >= p["exit"]:
        ctx.exit_all(f"{p['exit']} exit")
        return
    if "bias" not in today:
        if ctx.next_minute < p["check"]:
            return
        today["bias"] = None
        if ctx.spot > lv["tc"]:
            today["bias"] = "up"
        elif ctx.spot < lv["bc"]:
            today["bias"] = "down"
    if today["bias"] is None or not ctx.bar_closed(p["bar_minutes"]):
        return

    bars = ctx.bars(p["bar_minutes"])
    bar = bars.iloc[-1]
    if bar.name.strftime("%H:%M") < p["check"]:
        return
    close = float(bar["close"])
    for leg in ctx.positions:
        if leg.type == "CE" and close < lv["tc"]:
            ctx.exit(leg, f"close {close:,.0f} back inside the CPR (below TC {lv['tc']:,.0f})")
        elif leg.type == "PE" and close > lv["bc"]:
            ctx.exit(leg, f"close {close:,.0f} back inside the CPR (above BC {lv['bc']:,.0f})")

    if today.get("traded"):
        return
    width = f"CPR width {lv['cpr_width_pct']:.2f}%"
    if today["bias"] == "up" and close > lv["pdh"]:
        ctx.buy("CE", "ATM", reason=f"{width}, above TC at {p['check']}, close {close:,.0f} above PDH {lv['pdh']:,.0f}")
        today["traded"] = True
    elif today["bias"] == "down" and close < lv["pdl"]:
        ctx.buy("PE", "ATM", reason=f"{width}, below BC at {p['check']}, close {close:,.0f} below PDL {lv['pdl']:,.0f}")
        today["traded"] = True
