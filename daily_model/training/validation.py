"""The splits of the days into fit, validation and test days.

random_split (train.py --split random): test_share of the days at random are the test days,
val_share of the rest the validation days, the rest the fit days. Test days are spread over
every period, but the fit days include days after them: a model learns from "the future" of a
test day, so its test results come out better than it can do live.

folds (--split walk_forward): expanding folds, each training on every day before its test month
and predicting that month, as the model is used live.

- A fold needs min_train_days of training days; gap_days are dropped between training and test.
- The last inner_val_months of a fold's training days are its validation days (early stopping,
  calibration, the Uncertain threshold); the rest are its fit days.
- The last holdout_months are the final test: left out of the normal folds, run once at the end.
"""

from dataclasses import dataclass

import numpy as np
import pandas as pd


@dataclass
class Fold:
    month: str                      # the test month, e.g. "2026-04" (a random split: "random 10%")
    fit: pd.DatetimeIndex           # model training days
    val: pd.DatetimeIndex           # validation days (the end of the training period)
    test: pd.DatetimeIndex          # the test month's days

    @property
    def train(self) -> pd.DatetimeIndex:
        return self.fit.append(self.val)


# A random split of the days (sorted): test_share of them the test days, val_share of the rest the
# validation days, the rest the fit days. The same seed always gives the same days.
def random_split(days: pd.DatetimeIndex, test_share: float, val_share: float, seed: int) -> Fold:
    order = np.random.default_rng(seed).permutation(len(days))
    n_test = round(len(days) * test_share)
    n_val = round((len(days) - n_test) * val_share)
    test = days[np.sort(order[:n_test])]
    val = days[np.sort(order[n_test:n_test + n_val])]
    fit = days[np.sort(order[n_test + n_val:])]
    return Fold(f"random {test_share:.0%}", fit, val, test)


# The walk-forward folds over the days (sorted): the normal ones, or with holdout=True the holdout months'.
def folds(days: pd.DatetimeIndex, cfg: dict, holdout: bool = False) -> list[Fold]:
    v = cfg["validation"]
    months = days.to_period("M")
    unique = months.unique()
    if holdout:
        test_months = unique[-v["holdout_months"]:]
    else:
        test_months = unique[:-v["holdout_months"]]

    out = []
    for month in test_months:
        test = days[months == month]
        train = days[days < test.min()]
        if len(train) < v["min_train_days"]:
            continue
        if v["gap_days"]:
            train = train[:-v["gap_days"]]
        fit, val = split_validation(train, v["inner_val_months"])
        out.append(Fold(str(month), fit, val, test))
    return out


# Training days split into (fit, validation): validation is the last `months` calendar months.
def split_validation(train: pd.DatetimeIndex, months: int) -> tuple[pd.DatetimeIndex, pd.DatetimeIndex]:
    val_start = (train[-1].to_period("M") - (months - 1)).start_time
    return train[train < val_start], train[train >= val_start]
