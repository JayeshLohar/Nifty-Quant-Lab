"""Kotak Neo client: login, and symbol -> instrument token lookup."""

import pyotp
from decouple import config

from neo_api_client import NeoAPI


# Client with consumer key only -- enough for historical data and scrip search.
def get_client() -> NeoAPI:
    return NeoAPI(consumer_key=config("NEO_CONSUMER_KEY"), environment="prod")


# Client with a full TOTP + MPIN session -- required for the live WebSocket feed.
def login() -> NeoAPI:
    client = get_client()

    totp_secret = config("NEO_TOTP_SECRET", default="")
    if totp_secret:
        totp = pyotp.TOTP(totp_secret).now()
    else:
        totp = input("Enter TOTP: ").strip()

    resp = client.totp_login(mobile_number=config("NEO_MOBILE_NUMBER"), ucc=config("NEO_UCC"), totp=totp)
    if resp.get("data", {}).get("status") != "success":
        raise RuntimeError(f"totp_login failed: {resp}")

    resp = client.totp_validate(mpin=config("NEO_MPIN"))
    if resp.get("data", {}).get("status") != "success":
        raise RuntimeError(f"totp_validate failed: {resp}")

    return client


# Turn a symbol like 'RELIANCE' into its instrument token like '2885'.
#
# Numeric input is returned as-is. For equities the '-EQ' series is preferred.
def resolve_token(client: NeoAPI, exchange_segment: str, symbol: str) -> str:
    if symbol.isdigit():
        return symbol

    rows = client.search_scrip(exchange_segment=exchange_segment, symbol=symbol)
    if not isinstance(rows, list) or not rows:
        raise ValueError(f"No scrip found for {exchange_segment}:{symbol} -> {rows}")

    for row in rows:
        if row.get("pTrdSymbol") == f"{symbol.upper()}-EQ":
            return str(row["pSymbol"])
    return str(rows[0]["pSymbol"])
