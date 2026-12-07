"""Vectorized Black-76: implied volatility and Greeks on the forward price.

Index options are priced off the forward (spot plus carry), not spot, so F is
the put-call-parity forward for the expiry. All inputs are numpy arrays of equal
length; is_call is a boolean array. Theta is per calendar day; vega and rho are
per 1 percentage point.
"""

import numpy as np
from scipy.special import ndtr

SQRT_2PI = np.sqrt(2 * np.pi)


def _pdf(x):
    return np.exp(-0.5 * x * x) / SQRT_2PI


def _d1_d2(F, K, T, sigma):
    vol_t = sigma * np.sqrt(T)
    d1 = (np.log(F / K) + 0.5 * sigma * sigma * T) / vol_t
    return d1, d1 - vol_t


def price(F, K, T, r, sigma, is_call):
    d1, d2 = _d1_d2(F, K, T, sigma)
    disc = np.exp(-r * T)
    call = disc * (F * ndtr(d1) - K * ndtr(d2))
    put = disc * (K * ndtr(-d2) - F * ndtr(-d1))
    return np.where(is_call, call, put)


# Bisection, which is robust on deep ITM/OTM strikes where Newton diverges.
#
# Returns NaN where the price is outside the no-arbitrage bounds (no time value
# left to solve, or above the theoretical maximum).
def implied_vol(px, F, K, T, r, is_call, lo=1e-4, hi=5.0, iterations=60):
    disc = np.exp(-r * T)
    lower = disc * np.where(is_call, np.maximum(F - K, 0), np.maximum(K - F, 0))
    upper = disc * np.where(is_call, F, K)
    solvable = (px > lower) & (px < upper) & (T > 0)

    a = np.full(px.shape, lo)
    b = np.full(px.shape, hi)
    for _ in range(iterations):
        mid = 0.5 * (a + b)
        too_high = price(F, K, T, r, mid, is_call) > px
        b = np.where(too_high, mid, b)
        a = np.where(too_high, a, mid)

    iv = 0.5 * (a + b)
    # Pinned to a bound means no solution inside [lo, hi]
    return np.where(solvable & (iv > lo * 1.01) & (iv < hi * 0.99), iv, np.nan)


def greeks(F, K, T, r, sigma, is_call) -> dict[str, np.ndarray]:
    d1, d2 = _d1_d2(F, K, T, sigma)
    sqrt_t = np.sqrt(T)
    disc = np.exp(-r * T)
    pdf_d1 = _pdf(d1)
    px = price(F, K, T, r, sigma, is_call)

    theta_common = -disc * F * pdf_d1 * sigma / (2 * sqrt_t)
    return {
        "delta": disc * np.where(is_call, ndtr(d1), ndtr(d1) - 1),
        "gamma": disc * pdf_d1 / (F * sigma * sqrt_t),
        "theta": (theta_common + r * px) / 365,
        "vega": disc * F * pdf_d1 * sqrt_t / 100,
        "rho": -T * px / 100,
        "prob_itm": np.where(is_call, ndtr(d2), ndtr(-d2)),
    }
