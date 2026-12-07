"""Supertrend + EMA: buy the ATM option when the 5-minute Supertrend flips in the direction of the 20 EMA.

Idea: a Supertrend flip marks a possible new trend; the 20 EMA filters flips against the
broader move.

Entry (5-minute bars, before 15:15):
    Supertrend(10, 3) flips up and the close is above the 20 EMA   -> buy the ATM CE
    Supertrend(10, 3) flips down and the close is below the 20 EMA -> buy the ATM PE
Exit, whichever comes first:
    the opposite flip (which may also enter the other way)
    stop: the option falls 30% from the entry
    time: 15:15
Uses: indicators.py supertrend and ema on 5-minute bars (previous days included, as on a chart).
"""

PARAMS = {
    "bar_minutes": 5,
    "st_period": 10,
    "st_mult": 3.0,
    "ema": 20,
    "stop_pct": 0.30,       # option stop: 30% below the entry price
    "exit": "15:15",
    "lots": 1,
}
CHART_LEVELS = []


def on_minute(ctx):
    p = ctx.params
    if ctx.next_minute >= p["exit"]:
        ctx.exit_all(f"{p['exit']} exit")
        return
    m = p["bar_minutes"]
    if not ctx.bar_closed(m) or ctx.bars(m).empty:
        return                                       # act on today's completed bars only
    st = ctx.supertrend(p["st_period"], p["st_mult"], m)["direction"]
    ema = ctx.ema(p["ema"], m)
    if len(st) < 2 or st.iloc[-2:].isna().any() or ema.isna().iloc[-1]:
        return
    close, average = float(ctx.history(m)["close"].iloc[-1]), float(ema.iloc[-1])
    flip_up, flip_down = st.iloc[-2] < 0 < st.iloc[-1], st.iloc[-2] > 0 > st.iloc[-1]
    if not flip_up and not flip_down:
        return

    against = "PE" if flip_up else "CE"
    for leg in ctx.positions + ctx.pending:
        if leg.type == against:
            ctx.exit(leg, f"Supertrend flipped {'up' if flip_up else 'down'}")
    if flip_up and close > average:
        ctx.buy(
            "CE", "ATM", reason=f"Supertrend flipped up, close {close:,.0f} above EMA{p['ema']} {average:,.0f}",
            stop_pct=p["stop_pct"]
        )
    elif flip_down and close < average:
        ctx.buy(
            "PE", "ATM", reason=f"Supertrend flipped down, close {close:,.0f} below EMA{p['ema']} {average:,.0f}",
            stop_pct=p["stop_pct"]
        )
