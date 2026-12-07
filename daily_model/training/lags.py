"""How many days back a model sees (train.py --lags 1 2 3).

- 1 day back: the feature table's features (features.py), all of them: the previous day's
  metrics and the overnight global moves.
- 2 days back: those + the top_features most important of the trading day before (c_day2).
- 3 days back: those + the top_features most important of the day before that (c_day3).

"Most important" is decided on the fit and validation days only, never the test days: a LightGBM
direction classifier is trained on the features so far plus every feature of the new day, and
that day's top_features by mean |SHAP| are kept.
"""

import numpy as np
import pandas as pd
from sklearn.utils.class_weight import compute_sample_weight

from daily_model.features import add_lags, lag_name
from daily_model.targets import BEARISH, BULLISH
from daily_model.training.models import lightgbm_model


# {days back: [features]} for 2 .. lags days back, chosen on the fit and validation days.
def choose_lags(table: pd.DataFrame, cfg: dict, base: list[str], lags: int, fit, val) -> dict[int, list[str]]:
    spec = {}
    for back in range(2, lags + 1):
        print(f"    Choosing the features of {back} days back (LightGBM SHAP on the fit days) ...")
        trial = spec | {back: base}
        features = base + [lag_name(c, k) for k, names in trial.items() for c in names]
        importance = _importance(add_lags(table, trial), cfg, features, fit, val)
        candidates = pd.Series({c: importance[lag_name(c, back)] for c in base})
        top = candidates.sort_values(ascending=False).index[:cfg["lags"]["top_features"]]
        spec[back] = list(top)
        print(f"      {', '.join(spec[back])}")
    return spec


# Mean |SHAP| (push toward Bullish minus toward Bearish) of each feature for a LightGBM direction
# classifier trained on the fit days (its best iteration chosen on the validation days).
def _importance(table: pd.DataFrame, cfg: dict, features: list[str], fit, val) -> pd.Series:
    X, X_val = table.loc[fit, features].astype(float), table.loc[val, features].astype(float)
    y, y_val = table.loc[fit, "direction"].astype(int), table.loc[val, "direction"].astype(int)
    weight = None
    if cfg["models"]["balance_classes"]:
        weight = compute_sample_weight("balanced", y)
    est = lightgbm_model.fit(lightgbm_model.classifier(cfg, 0), X, y, X_val, y_val, weight, cfg, log_every=0)
    values = lightgbm_model.contributions(est, X)
    push = values[:, :, BULLISH] - values[:, :, BEARISH]
    return pd.Series(np.abs(push).mean(axis=0), index=features)
