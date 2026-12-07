"""Baselines: a model is only useful if it beats these on the same walk-forward folds.

- always_neutral: Neutral every day (does the model find any signal at all?)
- sp500_sign: Bullish if the S&P 500's change is above +0.5 of its own recent std, Bearish if
  below -0.5, else Neutral: the obvious overnight signal (GIFT Nifty, the better one, isn't
  available yet)
- yesterday_continues: today's direction = yesterday's
- class_frequencies: each class at its training-period frequency (do the probabilities carry
  information?)

A rule's probabilities are how often each actual class followed its call on the training
days (+1 smoothing), so its log loss compares fairly with the models'. Every baseline's
severity is the training mean |z|.
"""

import numpy as np
import pandas as pd

from daily_model.training.evaluate import frame
from daily_model.targets import NEUTRAL, direction

SP500_STD_DAYS = 60


# Each rule's call (0 Bearish / 1 Neutral / 2 Bullish) for every day of the table.
def rule_calls(table: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    sp = table["sp500_change"]
    sp_z = sp / sp.rolling(SP500_STD_DAYS, min_periods=20).std().shift(1)
    calls = pd.DataFrame(index=table.index)
    calls["always_neutral"] = NEUTRAL
    calls["sp500_sign"] = direction(sp_z, cfg["target"]["neutral_band"]).fillna(NEUTRAL)
    calls["yesterday_continues"] = table["prev_direction"].fillna(NEUTRAL)
    return calls.astype(int)


# P(actual class | the rule's call) on the training days, +1 smoothing: one row per call.
def _follow_rates(call: np.ndarray, actual: np.ndarray) -> np.ndarray:
    counts = np.ones((3, 3))
    np.add.at(counts, (call, actual), 1)
    return counts / counts.sum(axis=1, keepdims=True)


# Every baseline's prediction frame on `days`, learned from the `train` days.
def baselines(table: pd.DataFrame, calls: pd.DataFrame, train: pd.DatetimeIndex, days: pd.DatetimeIndex) -> dict:
    y_train = table.loc[train, "direction"].astype(int).to_numpy()
    severity = np.full(len(days), table.loc[train, "abs_z"].mean())
    called = np.ones(len(days), dtype=bool)

    out = {}
    for name in calls.columns:
        rates = _follow_rates(calls.loc[train, name].to_numpy(), y_train)
        call = calls.loc[days, name].to_numpy()
        out[name] = frame(days, rates[call], call, called, severity)

    freq = (np.bincount(y_train, minlength=3) + 1) / (len(y_train) + 3)
    probs = np.tile(freq, (len(days), 1))
    out["class_frequencies"] = frame(days, probs, probs.argmax(axis=1), called, severity)
    return out
