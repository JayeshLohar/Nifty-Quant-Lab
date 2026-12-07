"""Upstox REST client for the historical endpoints the backfill uses, and the public instrument
file (for the keys of futures that haven't expired yet)."""

import gzip
import json
import time
from collections import deque
from datetime import date, datetime, timedelta
from zoneinfo import ZoneInfo

import httpx
from decouple import config

from database import IST

# Underlying -> Upstox spot key, its name and the strike step
UNDERLYINGS = {
    "NIFTY": {"key": "NSE_INDEX|Nifty 50", "symbol": "Nifty 50", "step": 50},
    "SENSEX": {"key": "BSE_INDEX|SENSEX", "symbol": "SENSEX", "step": 100},
}
VIX = {"underlying": "NIFTY", "key": "NSE_INDEX|India VIX", "symbol": "India VIX"}

CANDLE_COLUMNS = ["ts", "open", "high", "low", "close", "volume", "oi"]
CANDLE_DAYS = 27            # 1-minute candles: at most ~a month per request, so 27-day windows

# Public list of every tradable instrument (no login needed), refreshed daily by Upstox
INSTRUMENTS_URL = "https://assets.upstox.com/market-quote/instruments/exchange/complete.json.gz"
FUT_SEGMENT = {"NIFTY": "NSE_FO", "SENSEX": "BSE_FO"}

# Kept just under Upstox's limits (50/sec, 500/min, 2000/30 min); 429s started
# after ~1,900 calls in 30 minutes when only the per-second rate was paced.
DEFAULT_LIMITS = {1: 5, 60: 250, 1800: 1900}     # window in seconds -> max calls


class UpstoxError(RuntimeError):
    pass


# Sliding-window limits, {window_seconds: max_calls}; wait() blocks until a call is allowed.
class RateLimiter:
    def __init__(self, limits: dict[int, int]):
        self.limits = limits
        self.calls = deque()            # times of the calls in the longest window

    def seconds_to_wait(self, now: float) -> float:
        wait = 0.0
        for window, max_calls in self.limits.items():
            recent = [t for t in self.calls if now - t < window]
            if len(recent) >= max_calls:
                # Free again once the oldest of the last max_calls calls leaves the window
                oldest = recent[-max_calls]
                wait = max(wait, window - (now - oldest))
        return wait

    def wait(self):
        while True:
            now = time.monotonic()
            while self.calls and now - self.calls[0] >= max(self.limits):
                self.calls.popleft()

            wait = self.seconds_to_wait(now)
            if wait <= 0:
                self.calls.append(now)
                return
            if wait > 5:
                resume = datetime.now() + timedelta(seconds=wait)
                print(f"  rate limit: pausing {wait / 60:.1f} min (until {resume:%H:%M})")
            time.sleep(wait)


class Upstox:
    def __init__(self, token: str | None = None, limits: dict[int, int] | None = None):
        token = token or config("UPSTOX_ACCESS_TOKEN")
        self.http = httpx.Client(
            base_url="https://api.upstox.com",
            headers={"Accept": "application/json", "Authorization": f"Bearer {token}"},
            timeout=60,
        )
        self.limiter = RateLimiter(limits or DEFAULT_LIMITS)

    # GET with retries: network errors and 5xx back off up to 2 minutes, 429s up to 10.
    def _get(self, path: str, retries: int = 10, **params) -> dict:
        for attempt in range(retries):
            self.limiter.wait()
            try:
                resp = self.http.get(path, params=params)
            except httpx.TransportError as e:
                backoff = min(2 ** attempt, 120)
                print(f"  network error ({e!r}), retrying in {backoff}s")
                time.sleep(backoff)
                continue

            if resp.status_code == 429:
                # 30s, 60s, 120s ... up to 10 min, so a 30-minute window can clear
                backoff = float(resp.headers.get("Retry-After", min(30 * 2 ** attempt, 600)))
                print(f"  HTTP 429 (rate limited), retrying in {backoff:.0f}s")
                time.sleep(backoff)
                continue
            if resp.status_code >= 500:
                backoff = min(2 ** (attempt + 1), 120)
                print(f"  HTTP {resp.status_code}, retrying in {backoff}s")
                time.sleep(backoff)
                continue

            body = resp.json()
            if resp.status_code != 200 or body.get("status") != "success":
                raise UpstoxError(f"GET {path} -> {resp.status_code}: {str(body)[:300]}")
            return body

        raise UpstoxError(f"GET {path} failed after {retries} attempts")

    # 1-minute candles of an index or a contract that hasn't expired, one request per window.
    def candles_1m(self, key: str, from_date: date, to_date: date) -> list[list]:
        candles = []
        for start, end in windows(from_date, to_date):
            body = self._get(f"/v3/historical-candle/{key}/minutes/1/{end}/{start}")
            candles.extend(body["data"]["candles"])
        return candles

    # 1-minute candles of an expired option or future, one request per window.
    def expired_candles_1m(self, expired_key: str, from_date: date, to_date: date) -> list[list]:
        candles = []
        for start, end in windows(from_date, to_date):
            body = self._get(f"/v2/expired-instruments/historical-candle/{expired_key}/1minute/{end}/{start}")
            candles.extend(body["data"]["candles"])
        return candles

    # Daily candles of an index (official open / high / low / close); one request covers years.
    def index_candles_1d(self, key: str, from_date: date, to_date: date) -> list[list]:
        body = self._get(f"/v3/historical-candle/{key}/days/1/{to_date}/{from_date}")
        return body["data"]["candles"]

    # Today's 1-minute candles so far (newest first), from the intraday candle API.
    def intraday_candles_1m(self, key: str) -> list[list]:
        body = self._get(f"/v3/historical-candle/intraday/{key}/minutes/1")
        return body["data"]["candles"]

    # The option contracts of an underlying that haven't expired (instrument_key, expiry, strike_price ...).
    def option_contracts(self, underlying_key: str) -> list[dict]:
        body = self._get("/v2/option/contract", instrument_key=underlying_key)
        return body["data"] or []

    # One expiry's option chain now: per strike, call_options / put_options with market_data (ltp, oi, prev_oi ...).
    def option_chain(self, underlying_key: str, expiry: date) -> list[dict]:
        body = self._get("/v2/option/chain", instrument_key=underlying_key, expiry_date=expiry.isoformat())
        return body["data"] or []

    def expired_expiries(self, underlying_key: str) -> list[date]:
        body = self._get("/v2/expired-instruments/expiries", instrument_key=underlying_key)
        return sorted(date.fromisoformat(d) for d in body["data"])

    def expired_option_contracts(self, underlying_key: str, expiry: date) -> list[dict]:
        body = self._get(
            "/v2/expired-instruments/option/contract",
            instrument_key=underlying_key, expiry_date=expiry.isoformat()
        )
        return body["data"]

    # The futures of an underlying that expired on `expiry` (instrument_key, lot_size, trading_symbol ...).
    def expired_future_contracts(self, underlying_key: str, expiry: date) -> list[dict]:
        body = self._get(
            "/v2/expired-instruments/future/contract",
            instrument_key=underlying_key, expiry_date=expiry.isoformat()
        )
        return body["data"] or []


# [from_date, to_date] cut into windows of at most `days` + 1 days, one candle request each.
def windows(from_date: date, to_date: date, days: int = CANDLE_DAYS) -> list[tuple[date, date]]:
    out = []
    start = from_date
    while start <= to_date:
        end = min(start + timedelta(days=days), to_date)
        out.append((start, end))
        start = end + timedelta(days=1)
    return out


# Futures not yet expired, per underlying, from the public instrument file:
# {"NIFTY": [{"instrument_key", "expiry" (date), "lot_size", "trading_symbol"}, ...], "SENSEX": [...]}.
def live_futures() -> dict[str, list[dict]]:
    resp = httpx.get(INSTRUMENTS_URL, timeout=120, follow_redirects=True)
    resp.raise_for_status()
    raw = resp.content
    if raw[:2] == b"\x1f\x8b":             # gzip magic bytes
        raw = gzip.decompress(raw)

    out = {u: [] for u in UNDERLYINGS}
    for row in json.loads(raw):
        underlying = row.get("underlying_symbol")
        if underlying not in FUT_SEGMENT:
            continue
        if row.get("instrument_type") == "FUT" and row.get("segment") == FUT_SEGMENT[underlying]:
            out[underlying].append({
                "instrument_key": row["instrument_key"],
                "expiry": _expiry_date(row["expiry"]),
                "lot_size": row.get("lot_size"),
                "trading_symbol": row.get("trading_symbol"),
            })
    return out


# An expiry from the instrument file: epoch milliseconds, or an ISO date string.
def _expiry_date(value) -> date:
    if isinstance(value, (int, float)):
        return datetime.fromtimestamp(value / 1000, tz=ZoneInfo(IST)).date()
    return date.fromisoformat(str(value)[:10])
