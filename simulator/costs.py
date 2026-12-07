"""Trading costs: fees per order, slippage per fill and approximate margin, from costs.toml.

Usage:
    costs = Costs()                       # costs.toml as it is
    costs = Costs(slippage="2x")          # --slippage: "1" (points), "0.5%" (of the price), "2x" (costs.toml x 2)
    costs.fees("NSE", price=120.5, qty=65, buy=True, day=date(2025, 3, 5))   # {"brokerage": 20.0, ...}
    costs.slippage("NIFTY", price=120.5, stop=False)                         # points per unit
"""

import tomllib
from datetime import date
from pathlib import Path

import numpy as np

COSTS_FILE = Path(__file__).with_name("costs.toml")
FEES = ("brokerage", "stt", "exchange", "sebi", "stamp_duty", "gst")   # the parts of an order's costs


# --slippage -> (kind, value): None -> (None, None), "1" -> ("points", 1.0),
# "0.5%" -> ("pct", 0.005), "2x" -> ("x", 2.0).
def parse_slippage(spec: str | None) -> tuple[str | None, float | None]:
    if spec is None or not spec.strip():
        return None, None

    s = spec.strip().lower()
    if s.endswith("%"):
        kind, number = "pct", s[:-1]
    elif s.endswith("x"):
        kind, number = "x", s[:-1]
    else:
        kind, number = "points", s

    try:
        value = float(number)
    except ValueError:
        value = -1.0
    if value < 0:
        raise ValueError(
            f"slippage {spec!r}: use points per fill (1), a % of the price (0.5%) "
            f"or a multiple of costs.toml (2x)"
        )
    if kind == "pct":
        value /= 100
    return kind, value


# The dated fee rates and the slippage of costs.toml; `slippage` overrides its slippage.
class Costs:
    def __init__(self, path: Path = COSTS_FILE, slippage: str | None = None):
        self.rates = tomllib.loads(Path(path).read_text())
        self.slippage_kind, self.slippage_value = parse_slippage(slippage)

    # The rate in force on `day`: the latest entry dated on or before it.
    def rate(self, section: str, key: str, day: date) -> float:
        in_force = [r for r in self.rates[section][key] if r["from"] <= day]
        if not in_force:
            raise ValueError(f"No {section}.{key} rate in costs.toml for {day}")
        return max(in_force, key=lambda r: r["from"])["rate"]

    # Points per unit lost on one fill at this price. Stop fills add costs.toml's stop_pct
    # (times the multiple with "2x").
    def slippage(self, underlying: str, price: float, stop: bool = False) -> float:
        setting = self.rates["slippage"][underlying]
        per_fill = max(setting["points"], price * setting["pct"])
        scale = 1.0
        if self.slippage_kind == "points":
            per_fill = self.slippage_value
        elif self.slippage_kind == "pct":
            per_fill = price * self.slippage_value
        elif self.slippage_kind == "x":
            scale = self.slippage_value
            per_fill *= scale

        if stop:
            per_fill += price * setting["stop_pct"] * scale
        return per_fill

    # The slippage setting in words, for the report header.
    def slippage_label(self, underlying: str) -> str:
        setting, kind, value = self.rates["slippage"][underlying], self.slippage_kind, self.slippage_value
        scale = value if kind == "x" else 1.0
        stops = f"stop fills +{setting['stop_pct'] * scale:.2%} of the price"
        if kind == "points":
            return f"{value:g} points per fill, {stops}"
        if kind == "pct":
            return f"{value:.2%} of the price per fill, {stops}"

        per_fill = f"max({setting['points'] * scale:g} points, {setting['pct'] * scale:.2%} of the price) per fill"
        if kind == "x":
            return f"{value:g}x costs.toml: {per_fill}, {stops}"
        return f"costs.toml: {per_fill}, {stops}"

    # Brokerage, STT, exchange charges, SEBI fee, stamp duty and GST of one order, Rs each.
    def fees(self, exchange: str, price: float, qty: int, buy: bool, day: date) -> dict:
        turnover = price * qty
        out = {
            "brokerage": self.rate("brokerage", "per_order", day),
            "stt": 0.0 if buy else turnover * self.rate("stt", "option_sell", day),
            "exchange": turnover * self.rate("exchange", exchange, day),
            "sebi": turnover * self.rate("sebi", "per_crore", day) / 1e7,
            "stamp_duty": turnover * self.rate("stamp_duty", "option_buy", day) if buy else 0.0,
        }
        out["gst"] = (out["brokerage"] + out["exchange"] + out["sebi"]) * self.rate("gst", "rate", day)
        return out

    # STT on a long option that expires in the money.
    def exercise(self, intrinsic: float, qty: int, day: date) -> float:
        return intrinsic * qty * self.rate("stt", "option_exercise", day)


# Approximate margin of a set of legs (type, strike, side, qty, price).
#
# With uncovered shorts: (naked_pct + extra_pct) x spot x the uncovered quantity. With every
# short covered: the maximum loss at expiry (the premium paid, for plain buys).
def margin(legs: list[dict], spot: float, naked_pct: float, extra_pct: float = 0.0) -> float:
    net_qty = {t: sum(leg["side"] * leg["qty"] for leg in legs if leg["type"] == t) for t in ("CE", "PE")}
    uncovered = max(-net_qty["CE"], -net_qty["PE"], 0)
    if uncovered:
        return (naked_pct + extra_pct) * spot * uncovered

    # No uncovered shorts: the payoff is flat or rising in the tails, so the worst case at
    # expiry is at zero, at one of the strikes, or far above them
    strikes = sorted({leg["strike"] for leg in legs})
    prices = np.array([0.0, *strikes, strikes[-1] * 2])
    value = 0.0
    for leg in legs:
        if leg["type"] == "CE":
            payoff = np.maximum(prices - leg["strike"], 0)
        else:
            payoff = np.maximum(leg["strike"] - prices, 0)
        value = value + leg["side"] * leg["qty"] * payoff
    paid = sum(leg["side"] * leg["qty"] * leg["price"] for leg in legs)
    return float(max(-(value - paid).min(), 0.0))
