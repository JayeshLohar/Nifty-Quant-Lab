"""Compute option, chain and daily metrics from candles_1m.

Re-running replaces earlier values (each expiry's rows are cleared first), so it's safe
to run after every backfill.

Usage:
    python metrics/compute.py --from 2025-01-01                    # both underlyings
    python metrics/compute.py --underlying NIFTY --expiry 2025-01-02
"""

import argparse
from datetime import date, datetime

from sqlalchemy import text

from database import UNDERLYINGS, engine, read, upsert
from metrics.chain import chain_metrics
from metrics.daily import daily_metrics
from metrics.options import option_metrics

OPTION_COLUMNS = [
    "instrument_id", "ts", "spot", "forward", "time_to_expiry", "iv", "delta", "gamma",
    "theta", "vega", "rho", "prob_itm"
]


def expiries(underlying: str, from_date: date, to_date: date) -> list[date]:
    return read("""
        select distinct expiry
        from instruments
        where underlying = :u and type in ('CE', 'PE') and expiry between :a and :b
        order by expiry
    """, u=underlying, a=from_date, b=to_date)["expiry"].tolist()


# Delete an expiry's option and chain metrics, so minutes no longer computed don't linger.
def clear_expiry(underlying: str, expiry: date):
    params = {"u": underlying, "e": expiry}
    with engine.begin() as conn:
        conn.execute(text("""
            delete from option_metrics_1m m
            using instruments i
            where m.instrument_id = i.id and i.underlying = :u and i.expiry = :e
        """), params)
        conn.execute(text("delete from chain_metrics_1m where underlying = :u and expiry = :e"), params)


# Recompute one expiry's option and chain metrics; returns what was written.
def compute_expiry(underlying: str, expiry: date) -> str:
    df = option_metrics(underlying, expiry)
    clear_expiry(underlying, expiry)
    if df.empty:
        return "no candles"
    options = df[OPTION_COLUMNS].round({"spot": 2, "forward": 2})
    n_options = upsert("option_metrics_1m", options, ["instrument_id", "ts"])
    n_chain = upsert("chain_metrics_1m", chain_metrics(underlying, expiry, df), ["underlying", "expiry", "ts"])
    return f"{n_options} option rows, {n_chain} chain rows"


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    parser.add_argument("--underlying", choices=UNDERLYINGS, help="Default: both")
    parser.add_argument("--from", dest="from_date", type=date.fromisoformat, default=date(2025, 1, 1))
    parser.add_argument("--to", dest="to_date", type=date.fromisoformat, default=date.today())
    parser.add_argument("--expiry", type=date.fromisoformat, help="Only this expiry")
    args = parser.parse_args()

    started = datetime.now()
    for underlying in [args.underlying] if args.underlying else UNDERLYINGS:
        todo = [args.expiry] if args.expiry else expiries(underlying, args.from_date, args.to_date)
        for n, expiry in enumerate(todo, 1):
            print(f"[{n}/{len(todo)}] {underlying} {expiry}: {compute_expiry(underlying, expiry)}")

        n_daily = upsert("daily_metrics", daily_metrics(underlying), ["underlying", "date"])
        print(f"{underlying}: {n_daily} daily rows")

    print(f"Done in {datetime.now() - started}")


if __name__ == "__main__":
    main()
