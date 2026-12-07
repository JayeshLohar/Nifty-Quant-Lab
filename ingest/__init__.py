"""Getting market data in: one folder per data source.

    upstox/     historical 1-minute index, option and futures candles -> Postgres
                (python ingest/upstox/backfill.py)
    kotak/      Kotak Neo: historical candles and the live tick feed -> CSV
    events.py   the event calendar, events.csv -> the events table (python ingest/events.py)
"""
