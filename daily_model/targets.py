"""The target: each day's close-to-close move divided by normal daily volatility (z), and the
direction and severity classes that come from it.

    r_D = close_D / close_D-1 - 1        sigma_D = std of r over the 60 trading days before D
    z_D = r_D / sigma_D                  (sigma never includes day D itself)

While fewer than 60 days came before, sigma is the std over all of them, from sigma_min_days on
(no z before that: a std of a few days isn't a normal day's move).
"""

import numpy as np
import pandas as pd

BEARISH, NEUTRAL, BULLISH = 0, 1, 2
DIRECTIONS = ["Bearish", "Neutral", "Bullish"]
SEVERITIES = ["None", "Low", "Moderate", "High", "Very High"]


# Direction class of each z: Bullish above +band, Bearish below -band, else Neutral (NaN stays NaN).
def direction(z: pd.Series, band: float) -> pd.Series:
    out = pd.Series(np.select([z > band, z < -band], [BULLISH, BEARISH], NEUTRAL), index=z.index, dtype=float)
    return out.where(z.notna())


# Severity bucket (0 = None ... 4 = Very High) of each |z|.
def severity_bucket(abs_z, edges: list[float]) -> np.ndarray:
    return np.digitize(abs_z, edges)


# ret, sigma, z, direction, abs_z and yesterday's direction, per day of the closes.
def targets(close: pd.Series, cfg: dict) -> pd.DataFrame:
    band = cfg["target"]["neutral_band"]
    out = pd.DataFrame(index=close.index)
    out["ret"] = close.pct_change(fill_method=None)
    t = cfg["target"]
    out["sigma"] = out["ret"].rolling(t["sigma_days"], min_periods=t["sigma_min_days"]).std().shift(1)
    out["z"] = out["ret"] / out["sigma"]
    out["direction"] = direction(out["z"], band)
    out["abs_z"] = out["z"].abs()
    out["prev_direction"] = out["direction"].shift(1)
    return out
