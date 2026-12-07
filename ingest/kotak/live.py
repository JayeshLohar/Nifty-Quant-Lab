"""Stream live market data from Kotak Neo over the SFeed WebSocket.

Requires a full login (TOTP + MPIN), so NEO_MOBILE_NUMBER and NEO_UCC must be
set in .env. Ticks are printed and, with --out, appended to a CSV.

Usage:
    python ingest/kotak/live.py RELIANCE TCS
    python ingest/kotak/live.py 2885 11536 --index "Nifty 50" "Nifty Bank" --out data/ticks.csv
"""

import argparse
import asyncio
import contextlib
import csv
from datetime import datetime
from pathlib import Path

from neo_api_client.websocket.feed import SFeedIndex, SFeedScrip, WsToken

from ingest.kotak.client import login, resolve_token

TICK_FIELDS = [
    "received_at", "type", "exchange_segment", "instrument_token", "trading_symbol",
    "last_traded_price", "open_price", "high_price", "low_price", "close_price",
    "volume_traded_today", "open_interest", "net_change_percent", "last_trade_time",
]


def _tick_row(msg) -> dict:
    row = {"received_at": datetime.now().isoformat(timespec="milliseconds")}
    row.update(msg.model_dump(include=set(TICK_FIELDS)))
    if isinstance(msg, SFeedIndex):
        row["trading_symbol"] = row.get("trading_symbol") or msg.name
    return row


# Print every tick, and append it to the `out` CSV when given.
async def stream(client, scrips: list[WsToken], indices: list[WsToken], out: Path | None):
    with contextlib.ExitStack() as files:
        writer = None
        if out:
            out.parent.mkdir(parents=True, exist_ok=True)
            new_file = not out.exists()
            fh = files.enter_context(out.open("a", newline=""))
            writer = csv.DictWriter(fh, fieldnames=TICK_FIELDS, extrasaction="ignore")
            if new_file:
                writer.writeheader()

        async with client.create_websocket() as ws:
            if scrips:
                await ws.subscribe_scrips(scrips)
            if indices:
                await ws.subscribe_index(indices)
            print(f"Subscribed: {len(scrips)} scrips, {len(indices)} indices. Ctrl+C to stop.\n")

            async for msg in ws:
                if not isinstance(msg, (SFeedScrip, SFeedIndex)):
                    continue
                name = msg.trading_symbol or getattr(msg, "name", None) or msg.instrument_token
                print(f"{name:<20} LTP {msg.last_traded_price:>12.2f}  ({msg.net_change_percent:+.2f}%)")
                if writer:
                    writer.writerow(_tick_row(msg))
                    fh.flush()


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    parser.add_argument("symbols", nargs="*", help="Symbols (e.g. RELIANCE) or instrument tokens")
    parser.add_argument("--segment", default="nse_cm", help="Exchange segment for the symbols")
    parser.add_argument(
        "--index", nargs="*", default=[],
        help='Index names, e.g. "Nifty 50" "Nifty Bank" (nse_cm) or SENSEX (bse_cm)'
    )
    parser.add_argument("--index-segment", default="nse_cm")
    parser.add_argument("--out", type=Path, help="Append ticks to this CSV")
    args = parser.parse_args()

    if not args.symbols and not args.index:
        parser.error("pass at least one symbol or --index")

    client = login()
    scrips = [WsToken(args.segment, resolve_token(client, args.segment, s)) for s in args.symbols]
    indices = [WsToken(args.index_segment, name) for name in args.index]

    try:
        asyncio.run(stream(client, scrips, indices, args.out))
    except KeyboardInterrupt:
        print("\nStopped.")


if __name__ == "__main__":
    main()
