"""9:20 short straddle: sell the ATM CE and PE at 09:20, 30% stop on each leg, out by 15:15.

Idea: option premium usually decays through the day while the index stays in a range, so
selling both ATM options collects that decay; a stop on each leg limits a trending day.

Entry: every day at 09:20 sell the ATM CE and the ATM PE (ATM from the 09:19 close).
Exit, per leg:
    stop: the option rises 30% above its sell price
    time: whatever is still open is bought back at 15:15
Uses: the ATM strike only (no levels or indicators).
"""

PARAMS = {
    "entry": "09:20",       # the orders fill at this minute's open
    "exit": "15:15",
    "stop_pct": 0.30,       # per leg: 30% above the sell price
    "lots": 1,
}
CHART_LEVELS = []


def on_minute(ctx):
    p, today = ctx.params, ctx.today
    if ctx.next_minute >= p["exit"]:
        ctx.exit_all(f"{p['exit']} exit")
        return
    if ctx.next_minute >= p["entry"] and not today.get("entered"):
        for option_type in ("CE", "PE"):
            ctx.sell(
                option_type, "ATM", reason=f"{p['entry']} straddle, spot {ctx.spot:,.0f}",
                stop_pct=p["stop_pct"]
            )
        today["entered"] = True
