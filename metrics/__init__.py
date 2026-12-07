"""Metrics computed from the stored candles: what the simulator and analysis read.

    greeks.py   vectorized Black-76: implied volatility and Greeks
    options.py  option_metrics_1m: forward, IV and Greeks per option per minute
    chain.py    chain_metrics_1m: ATM, straddle, PCR, max pain, OI walls, skew, GEX per expiry per minute
    daily.py    daily_metrics: HV, VIX, ATM IV, IV rank / percentile, VRP per underlying per day

Run it with python metrics/compute.py (README.md, "How metrics are computed").
"""
