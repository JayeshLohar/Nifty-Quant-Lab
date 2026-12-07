"""Expiry-day short straddle: the 9:20 straddle (straddle_920), only on expiry days.

Idea: on expiry day the options have hours left, so their time value decays fastest.

Entry: on the nearest expiry's expiry day at 09:20, sell the ATM CE and the ATM PE.
Exit, per leg: 30% stop above the sell price, or bought back at 15:15.
Uses: the ATM strike and the expiry calendar.
"""

from strategies import straddle_920

PARAMS = dict(straddle_920.PARAMS)
CHART_LEVELS = []


def on_minute(ctx):
    if ctx.is_expiry_day:
        straddle_920.on_minute(ctx)
