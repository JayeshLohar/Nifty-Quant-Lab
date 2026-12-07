"""Weekly iron condor: 4 trading days before expiry, sell 0.20-delta CE and PE with wings, hold to expiry.

Idea: the index usually stays inside a range wide enough for 0.20-delta options to expire
worthless; the wings 4 strikes further out cap the loss on a big move.

Entry: when the nearest expiry is 4 trading days away, at 09:20:
    sell the CE and the PE whose delta is nearest 0.20 (last 5 minutes' trades)
    buy the CE 4 strikes above the short CE and the PE 4 strikes below the short PE
Exit:
    hold to expiry: the legs settle at the official close on expiry day
    early: if the loss reaches 1x the credit received, close everything
Uses: option deltas (option_metrics_1m), the expiry calendar.
"""

PARAMS = {
    "days_before": 4,       # trading days to expiry at entry
    "entry": "09:20",
    "delta": 0.20,          # short strikes
    "wing_strikes": 4,      # long wings this many strikes beyond the shorts
    "max_loss_x": 1.0,      # exit when the loss reaches this x the credit
    "lots": 1,
}
CHART_LEVELS = []


def on_minute(ctx):
    p, today, state = ctx.params, ctx.today, ctx.state

    if not ctx.flat:
        if "credit" not in state and not ctx.pending:         # every leg has filled (or been cancelled)
            state["credit"] = sum(-leg.side * leg.entry_price * leg.qty for leg in ctx.positions)
        credit = state.get("credit")
        if credit and ctx.open_pnl <= -p["max_loss_x"] * credit:
            ctx.exit_all(f"loss Rs {-ctx.open_pnl:,.0f} reached {p['max_loss_x']:g}x the credit Rs {credit:,.0f}")
        return
    state.pop("credit", None)

    if ctx.days_to_expiry != p["days_before"] or ctx.next_minute < p["entry"] or today.get("entered"):
        return
    ce, pe = ctx.strike_by_delta("CE", p["delta"]), ctx.strike_by_delta("PE", p["delta"])
    if ce is None or pe is None:
        return                                   # no recent deltas: try again next minute
    today["entered"] = True
    wing = p["wing_strikes"] * ctx.step
    why = f"{ctx.days_to_expiry} days to expiry {ctx.expiry}, spot {ctx.spot:,.0f}"
    ctx.sell("CE", ce, reason=f"short {p['delta']:g}-delta call, {why}")
    ctx.sell("PE", pe, reason=f"short {p['delta']:g}-delta put, {why}")
    ctx.buy("CE", ce + wing, reason=f"call wing {p['wing_strikes']} strikes out")
    ctx.buy("PE", pe - wing, reason=f"put wing {p['wing_strikes']} strikes out")
