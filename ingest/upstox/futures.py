"""Near-month Nifty / Sensex index futures.

Each monthly contract is pulled over the days it is the near-month contract: from the day
after the previous monthly expiry to its own expiry day. Expired contracts come from the
expired-instruments API. The current one comes from the public instrument file and the
regular candle API, and is marked fetched only once it has expired and its last days are in.
"""

from datetime import date, timedelta

from sqlalchemy import text

from database import engine

from .client import UNDERLYINGS, Upstox, live_futures, windows
from .store import ensure_instrument, ist_day, mark_fetched, missing_ranges, save_candles


# The last expiry of each calendar month: the monthly expiry, when the futures expire.
def _monthly(expiries) -> list[date]:
    last_in_month = {}
    for e in sorted(expiries):
        last_in_month[(e.year, e.month)] = e
    return sorted(last_in_month.values())


# Per stored futures expiry: candles_fetched_at and the first / last candle time.
def _stored_futures(underlying: str) -> dict:
    with engine.connect() as conn:
        rows = conn.execute(text("""
            select i.expiry, i.candles_fetched_at, min(c.ts) as first_ts, max(c.ts) as last_ts
            from instruments i
            left join candles_1m c on c.instrument_id = i.id
            where i.underlying = :u and i.type = 'FUT'
            group by i.expiry, i.candles_fetched_at
        """), {"u": underlying})
        return {r.expiry: r for r in rows}


# The FUT instrument of an expiry. Upstox gives a contract a new key once it has expired,
# so it is matched on (underlying, expiry) and its key updated.
def _ensure_future(conn, underlying: str, expiry: date, contract: dict) -> int:
    fields = {
        "lot_size": contract.get("lot_size"),
        "upstox_key": contract["instrument_key"],
        "trading_symbol": contract.get("trading_symbol") or f"{underlying} FUT {expiry:%d %b %y}".upper(),
    }
    row = conn.execute(text(
        "select id from instruments where underlying = :u and type = 'FUT' and expiry = :e"
    ), {"u": underlying, "e": expiry}).one_or_none()
    if row is None:
        return ensure_instrument(conn, underlying=underlying, type="FUT", expiry=expiry, **fields).id
    conn.execute(text("""
        update instruments set lot_size = :lot_size, upstox_key = :upstox_key, trading_symbol = :trading_symbol
        where id = :id
    """), {**fields, "id": row.id})
    return row.id


# What is still to fetch, per near-month contract between the dates: its expiry, whether it
# has expired, the missing date ranges and how many requests they take.
def plan_futures(api: Upstox, underlying: str, from_date: date, to_date: date, live: list[dict]) -> list[dict]:
    expired = {e for e in api.expired_expiries(UNDERLYINGS[underlying]["key"]) if e < date.today()}
    live_by_expiry = {c["expiry"]: c for c in live if c["expiry"] not in expired}
    monthly = _monthly([*expired, *live_by_expiry])
    stored = _stored_futures(underlying)

    plan = []
    for previous, expiry in zip([None, *monthly], monthly):
        start = from_date if previous is None else max(previous + timedelta(days=1), from_date)
        end = min(expiry, to_date, date.today())
        row = stored.get(expiry)
        if row is not None and row.candles_fetched_at is not None:
            continue                                    # complete already
        if row is None:
            ranges = missing_ranges(start, end, None, None)
        else:
            ranges = missing_ranges(start, end, ist_day(row.first_ts), ist_day(row.last_ts))
        if not ranges:
            continue

        is_expired = expiry in expired
        requests = sum(len(windows(a, b)) for a, b in ranges)
        if is_expired:
            requests += 1                               # looking up the expired contract's key
        plan.append({
            "expiry": expiry,
            "expired": is_expired,
            "contract": live_by_expiry.get(expiry),
            "ranges": ranges,
            "complete": is_expired and end == expiry,  # its last day is in: don't fetch it again
            "requests": requests,
        })

    total = sum(p["requests"] for p in plan)
    print(
        f"{underlying}: {len(monthly)} monthly contracts, {len(plan)} to fetch in {from_date}..{to_date}, "
        f"{total} requests"
    )
    return plan


def fetch_futures(api: Upstox, underlying: str, plan: list[dict]):
    underlying_key = UNDERLYINGS[underlying]["key"]
    for n, p in enumerate(plan, 1):
        expiry = p["expiry"]
        if p["expired"]:
            contracts = api.expired_future_contracts(underlying_key, expiry)
            found = [c for c in contracts if c.get("instrument_type") == "FUT"]
            if not found:
                print(f"[{n}/{len(plan)}] {underlying} {expiry}: no expired future contract found, skipped")
                continue
            contract = found[0]
            fetch = api.expired_candles_1m
        else:
            contract = p["contract"]
            fetch = api.candles_1m

        with engine.begin() as conn:
            instrument_id = _ensure_future(conn, underlying, expiry, contract)
        total = 0
        for start, end in p["ranges"]:
            total += save_candles(instrument_id, fetch(contract["instrument_key"], start, end))
        if p["complete"]:
            mark_fetched(instrument_id)

        ranges = ", ".join(f"{a}..{b}" for a, b in p["ranges"])
        status = "expired" if p["expired"] else "live"
        print(f"[{n}/{len(plan)}] {underlying} FUT {expiry} ({status}): {ranges}, {total} candles")


# The last day with a stored futures candle (futures-update starts there).
def last_stored_day(underlying: str) -> date | None:
    with engine.connect() as conn:
        last = conn.execute(text("""
            select max(c.ts)
            from candles_1m c
            join instruments i on i.id = c.instrument_id
            where i.underlying = :u and i.type = 'FUT'
        """), {"u": underlying}).scalar()
    return ist_day(last)


# Plan every underlying, print how many requests it takes, then fetch.
# from_date None (futures-update): start from each underlying's last stored day.
def run_futures(api: Upstox, underlyings: list[str], from_date: date | None, to_date: date):
    live = live_futures()
    plans = {}
    for underlying in underlyings:
        start = from_date or last_stored_day(underlying)
        if start is None:
            print(
                f"{underlying}: no futures stored yet; "
                "run `python ingest/upstox/backfill.py futures --from 2024-10-01` first"
            )
            continue
        plans[underlying] = plan_futures(api, underlying, start, to_date, live[underlying])

    # The slowest of the rate limits sets the time: per second, per minute, per 30 minutes
    total = sum(p["requests"] for plan in plans.values() for p in plan)
    limits = api.limiter.limits
    seconds = max(total / limits[1], total / limits[60] * 60, total // limits[1800] * 1800)
    print(f"Futures: about {total} requests to make (~{seconds / 60:.0f} min at the rate limits, plus the downloads)")

    for underlying, plan in plans.items():
        fetch_futures(api, underlying, plan)
