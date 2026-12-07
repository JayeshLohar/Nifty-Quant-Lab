"""Kotak Neo: historical candles and the live tick feed, written to CSV.

    client.py      login and symbol -> token lookup
    historical.py  python ingest/kotak/historical.py RELIANCE --interval 5min --from 2026-10-01
    live.py        python ingest/kotak/live.py RELIANCE TCS --out data/ticks.csv
"""
