"""Pull historical OHLCV candles from Kotak Neo.

The backend caps each request's date range per interval, so longer ranges are
split into chunks automatically and stitched back together. Requests are paced (LIMITS), and
a 429 is retried after a back-off. 1-minute history goes back 5 years at most.

Usage:
    python ingest/kotak/historical.py RELIANCE --interval 5min --from 2026-10-01 --to 2026-11-14
    python ingest/kotak/historical.py 2885 --segment nse_cm --interval D --from 2025-01-01 --out reliance_daily.csv
    python ingest/kotak/historical.py "Nifty 50" --index --interval 15min --from 2026-11-01
"""

import argparse
import time
from datetime import date, timedelta
from pathlib import Path

import pandas as pd

from ingest.kotak.client import get_client, resolve_token
from ingest.upstox.client import RateLimiter

# Max days per request, per interval (backend-enforced)
MAX_DAYS = {
    "1min": 30,
    "3min": 30,
    "5min": 30,
    "10min": 60,
    "15min": 60,
    "30min": 90,
    "60min": 90,
    "D": 180,
    "W": 180,
}

COLUMNS = ["timestamp", "open", "high", "low", "close", "volume", "oi"]

# Kotak doesn't publish its limits: two requests 25 ms apart got a 429, one 2 s later didn't.
# At most 1 request a second and 30 a minute, every attempt counted (retries too).
LIMITS = {1: 1, 60: 30}                 # window in seconds -> max calls
LIMITER = RateLimiter(LIMITS)


def _date_chunks(start: date, end: date, max_days: int):
    while start <= end:
        chunk_end = min(start + timedelta(days=max_days - 1), end)
        yield start, chunk_end
        start = chunk_end + timedelta(days=1)


# Call historical_data within LIMITS, backing off on 429 (honours Retry-After when sent).
def _request_with_retry(client, attempts: int = 5, **params) -> dict:
    for attempt in range(attempts):
        LIMITER.wait()
        resp = client.historical_data(**params)
        if resp.get("code") != 429:
            return resp
        wait = float(resp.get("rateLimit", {}).get("Retry-After", 2 ** (attempt + 1)))
        print(f"Rate limited, retrying in {wait:.0f}s...")
        time.sleep(wait)
    return resp


def fetch_historical(
    client, exchange_segment: str, token: str, interval: str,
    from_date: date, to_date: date
) -> pd.DataFrame:
    if interval not in MAX_DAYS:
        raise ValueError(f"interval must be one of {list(MAX_DAYS)}")

    candles = []
    for start, end in _date_chunks(from_date, to_date, MAX_DAYS[interval]):
        resp = _request_with_retry(
            client, neosymbol=f"{exchange_segment}|{token}", interval=interval,
            from_date=start.isoformat(), to_date=end.isoformat()
        )
        # Live API returns "SUCCESS" (docs say "success")
        if str(resp.get("status", "")).lower() != "success":
            raise RuntimeError(f"historical_data failed for {start}..{end}: {str(resp)[:500]}")
        candles.extend(resp["data"]["candles"])

    # Rows are [ts, o, h, l, c, v] today; `oi` is a planned 7th field
    width = max((len(c) for c in candles), default=len(COLUMNS))
    df = pd.DataFrame(candles, columns=COLUMNS[:width])
    df["timestamp"] = pd.to_datetime(df["timestamp"], format="ISO8601")
    return df.drop_duplicates("timestamp").sort_values("timestamp").reset_index(drop=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    parser.add_argument("symbol", help="Symbol (e.g. RELIANCE) or instrument token (e.g. 2885)")
    parser.add_argument("--segment", default="nse_cm", help="nse_cm, bse_cm, nse_fo, bse_fo, cde_fo")
    parser.add_argument("--interval", default="D", choices=list(MAX_DAYS))
    parser.add_argument(
        "--from", dest="from_date", type=date.fromisoformat,
        default=date.today() - timedelta(days=30)
    )
    parser.add_argument("--to", dest="to_date", type=date.fromisoformat, default=date.today())
    parser.add_argument(
        "--index", action="store_true",
        help='Symbol is an index name ("Nifty 50", "Nifty Bank", SENSEX), used as-is'
    )
    parser.add_argument("--out", help="CSV path (default: data/<symbol>_<interval>.csv)")
    args = parser.parse_args()

    client = get_client()
    token = args.symbol if args.index else resolve_token(client, args.segment, args.symbol)
    df = fetch_historical(client, args.segment, token, args.interval, args.from_date, args.to_date)

    out = Path(args.out or f"data/{args.symbol.replace(' ', '_')}_{args.interval}.csv")
    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out, index=False)

    print(df.head(3).to_string(index=False))
    print("...")
    print(df.tail(3).to_string(index=False))
    print(f"\n{len(df)} candles -> {out}")


if __name__ == "__main__":
    main()
