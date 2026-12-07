"""A simple, visual options simulator for Nifty 50 / Sensex.

    simulate.py    the command: python simulator/simulate.py orb --day 2025-03-05
    data.py        spot, VIX, official daily closes, option chains, forwards and near-month futures
    levels.py      previous day / week / month levels, CPR, pivots, swings, round numbers
    candles.py     5 / 15-minute bars from 1-minute data, candle patterns
    indicators.py  EMA, ATR, RSI, Supertrend, VWAP and VWAP bands
    context.py     what a strategy sees each minute (never the future) and what it can do
    broker.py      paper broker: fills, stops / targets, settlement, capital
    costs.py       fees, slippage and margin, from costs.toml
    runner.py      runs a strategy minute by minute over a date range
    report.py      terminal summary and CSV tables
    charts.py      the interactive HTML report (page layout in report_template.html)

How it works and its rules: README.md, "Simulator".
"""
