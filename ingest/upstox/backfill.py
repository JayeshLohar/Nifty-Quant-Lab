"""Backfill historical 1-minute data from Upstox into Postgres.

Safe to stop and re-run: index and futures candles resume from the last stored day, and
option / future contracts already pulled (instruments.candles_fetched_at) are skipped.

Usage:
    python ingest/upstox/backfill.py index   --from 2025-01-01      # Nifty 50, Sensex, India VIX
    python ingest/upstox/backfill.py options --from 2025-01-01      # expired options, both underlyings
    python ingest/upstox/backfill.py options --from 2025-01-01 --underlying NIFTY --days 7 --strikes 20
    python ingest/upstox/backfill.py all     --from 2025-01-01      # index, index-daily, then options
    python ingest/upstox/backfill.py index-daily --from 2024-10-01  # official daily closes (expiry settlement)
    python ingest/upstox/backfill.py futures --from 2024-10-01      # near-month index futures
    python ingest/upstox/backfill.py futures-update                 # only the days since the last stored one
"""

import argparse
from datetime import date, datetime

from ingest.upstox.client import DEFAULT_LIMITS, UNDERLYINGS, Upstox
from ingest.upstox.futures import run_futures
from ingest.upstox.index import backfill_index, backfill_index_daily
from ingest.upstox.options import backfill_options

WHAT = ["index", "options", "all", "index-daily", "futures", "futures-update"]


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    parser.add_argument("what", choices=WHAT)
    parser.add_argument("--from", dest="from_date", type=date.fromisoformat, default=date(2025, 1, 1))
    parser.add_argument("--to", dest="to_date", type=date.fromisoformat, default=date.today())
    parser.add_argument("--underlying", choices=list(UNDERLYINGS), help="Default: both")
    parser.add_argument("--days", type=int, default=7, help="Trading days before each expiry (default 7)")
    parser.add_argument("--strikes", type=int, default=20, help="Strikes either side of the spot range (default 20)")
    parser.add_argument("--per-sec", type=int, default=DEFAULT_LIMITS[1], help="Max requests per second")
    parser.add_argument("--per-min", type=int, default=DEFAULT_LIMITS[60], help="Max requests per minute")
    parser.add_argument("--per-30min", type=int, default=DEFAULT_LIMITS[1800], help="Max requests per 30 minutes")
    args = parser.parse_args()

    api = Upstox(limits={1: args.per_sec, 60: args.per_min, 1800: args.per_30min})
    underlyings = [args.underlying] if args.underlying else list(UNDERLYINGS)
    started = datetime.now()

    if args.what in ("index", "all"):
        backfill_index(api, args.from_date, args.to_date)
    if args.what in ("index-daily", "all"):
        backfill_index_daily(api, args.from_date, args.to_date)
    if args.what in ("options", "all"):
        for underlying in underlyings:
            backfill_options(api, underlying, args.from_date, args.to_date, args.days, args.strikes)
    if args.what == "futures":
        run_futures(api, underlyings, args.from_date, args.to_date)
    if args.what == "futures-update":
        run_futures(api, underlyings, None, args.to_date)

    print(f"Done in {datetime.now() - started}")


if __name__ == "__main__":
    main()
