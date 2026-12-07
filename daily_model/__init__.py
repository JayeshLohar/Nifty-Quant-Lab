"""The daily NIFTY / SENSEX move model: today's close-to-close move scaled by volatility (z),
predicted before the open (8:45) and after it (9:45, 10:00 or 10:15).

    config.toml    every setting (features, σ window, folds, model parameters, Uncertain)
    data.py        Postgres reads
    features.py    one row per trading day, from values known by the run time
    opening.py     after the open: the moves and swings from 09:15 up to the run time
    targets.py     z, direction (Bearish / Neutral / Bullish), severity
    live.py        today's expiries, PCR and first 30 minutes from Upstox
    predict.py     the command: python daily_model/predict.py --at 0845 | --score
    training/      training and testing: python daily_model/training/train.py --underlying NIFTY
"""
