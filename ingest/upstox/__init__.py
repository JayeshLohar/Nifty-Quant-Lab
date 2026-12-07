"""Upstox historical data into Postgres.

    backfill.py  the command: python ingest/upstox/backfill.py index | options | futures ...
    client.py    REST client, rate limiter, the public instrument file
    store.py     writing instruments and candles
    index.py     index / VIX 1-minute candles and official daily closes
    options.py   expired options
    futures.py   near-month index futures
"""
