"""Daily open / close of global markets from Yahoo Finance into global_daily.

One request per symbol covers years. Re-running overwrites the days it pulls, so a bar
pulled while its session was still open (its close is the latest price) is fixed by the
next run. Without --from it pulls the last 10 days: run it each trading day around
09:05 IST, when the US close is final and Tokyo / Hong Kong / Shanghai have opened.

Usage:
    python ingest/yahoo/daily.py --from 2024-01-01      # history, all symbols
    python ingest/yahoo/daily.py                        # the last 10 days
    python ingest/yahoo/daily.py --from 2024-01-01 --symbol ^GSPC
"""

import argparse
from datetime import date, timedelta

import pandas as pd
import yfinance as yf

from database import upsert

# Yahoo symbol -> what it is
SYMBOLS = {
    "^GSPC": "S&P 500",
    "^IXIC": "Nasdaq Composite",
    "^N225": "Nikkei 225",
    "^HSI": "Hang Seng",
    "000001.SS": "Shanghai Composite",
    "BZ=F": "Brent crude futures",
    "GC=F": "Gold futures",
    "SI=F": "Silver futures",
    "INR=X": "USD/INR",
    "^TNX": "US 10-year yield (%)",
    "DX-Y.NYB": "US dollar index",
}
RECENT_DAYS = 10


# A symbol's daily bars from from_date to to_date: symbol, date (the market's own trading day), open, close.
def daily_bars(symbol: str, from_date: date, to_date: date) -> pd.DataFrame:
    hist = yf.Ticker(symbol).history(
        start=from_date, end=to_date + timedelta(days=1), interval="1d", auto_adjust=False
    )
    if hist.empty:
        return pd.DataFrame(columns=["symbol", "date", "open", "close"])

    df = pd.DataFrame({
        "symbol": symbol,
        "date": hist.index.date,
        "open": hist["Open"].round(4).to_numpy(),
        "close": hist["Close"].round(4).to_numpy(),
    })
    # Yahoo gives 0 when it has no open
    df["open"] = df["open"].where(df["open"] > 0)
    return df.dropna(subset=["close"]).drop_duplicates("date", keep="last")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    parser.add_argument(
        "--from", dest="from_date", type=date.fromisoformat,
        default=date.today() - timedelta(days=RECENT_DAYS)
    )
    parser.add_argument("--to", dest="to_date", type=date.fromisoformat, default=date.today())
    parser.add_argument("--symbol", choices=list(SYMBOLS), help="Default: all")
    args = parser.parse_args()

    symbols = [args.symbol] if args.symbol else list(SYMBOLS)
    failed = []
    for symbol in symbols:
        try:
            df = daily_bars(symbol, args.from_date, args.to_date)
        except Exception as e:
            print(f"{symbol}: failed ({e})")
            failed.append(symbol)
            continue
        n = upsert("global_daily", df, ["symbol", "date"])
        print(f"{symbol:10} {SYMBOLS[symbol]:22} {n} days")

    if failed:
        raise SystemExit(f"Failed: {', '.join(failed)}. Re-run to retry them.")


if __name__ == "__main__":
    main()
