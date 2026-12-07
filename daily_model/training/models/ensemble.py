"""What every model kind shares: training it with several seeds, calibrating it, combining kinds
into an ensemble, the Uncertain threshold and the explanations.

Each kind (lightgbm_model.py, catboost_model.py, xgboost_model.py, mlp_model.py) is two parts, a direction classifier (3 classes) and a severity regressor (|z|).

- Seeds: the tree models and the MLP are trained with `seeds` seeds and their outputs averaged.
- Iterations (iterations.py): every one runs, the fit and validation loss printed every
  log_every for the first seed; the one with the lowest validation loss predicts. The classes
  are weighted equally.
- Calibration: Platt scaling per class on the validation days (sigmoid; isotonic needs
  1,000+ rows), so "70% confidence" means right about 70% of the time.
- Ensemble: the mean of the kinds' calibrated probabilities and severities.
- Uncertain: the top probability under a threshold chosen on the validation days.
- Explanations: SHAP per feature, as the push toward Bullish minus the push toward Bearish.
"""

from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.utils.class_weight import compute_sample_weight

from daily_model.targets import BEARISH, BULLISH
from daily_model.training.evaluate import directional_hit_rate, frame
from daily_model.training.models import catboost_model, lightgbm_model, mlp_model, xgboost_model
from daily_model.training.models.iterations import LOSSES, print_summary, stopping_rounds

# The model kinds, by the names config.toml's [models] use lists
KINDS = {
    "lightgbm": lightgbm_model,
    "catboost": catboost_model,
    "xgboost": xgboost_model,
    "mlp": mlp_model,
}


# Several fitted seeds of one estimator: their mean prediction.
class Seeds:
    def __init__(self, estimators: list):
        self.estimators = estimators

    def predict_proba(self, X) -> np.ndarray:
        return np.mean([e.predict_proba(X) for e in self.estimators], axis=0)

    def predict(self, X) -> np.ndarray:
        return np.mean([np.ravel(e.predict(X)) for e in self.estimators], axis=0)


def _logit(p: np.ndarray) -> np.ndarray:
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p))


# Platt scaling per class (one-vs-rest), renormalised to sum to 1. The logistic fits keep
# sklearn's default regularisation, which on few days pulls toward the base rates.
class Calibrator:
    def fit(self, probs: np.ndarray, y: np.ndarray):
        self.fits = []
        for k in range(3):
            target = (y == k).astype(int)
            if target.min() == target.max():
                self.fits.append(None)          # class absent from the validation days: left as is
            else:
                self.fits.append(LogisticRegression().fit(_logit(probs[:, [k]]), target))
        return self

    def transform(self, probs: np.ndarray) -> np.ndarray:
        columns = []
        for k, fit in enumerate(self.fits):
            if fit is None:
                columns.append(probs[:, k])
            else:
                columns.append(fit.predict_proba(_logit(probs[:, [k]]))[:, 1])
        out = np.column_stack(columns)
        return out / out.sum(axis=1, keepdims=True)


# One trained model kind: its classifier and regressor seeds, and the classifier's calibrator.
@dataclass
class Member:
    kind: str
    direction: Seeds
    severity: Seeds
    calibrator: Calibrator

    def probs(self, X) -> np.ndarray:
        return self.calibrator.transform(self.direction.predict_proba(X))


# Train one model kind on the fit days (early stopping on the validation days), then calibrate
# its classifier on the validation days.
def train_member(kind: str, cfg: dict, table: pd.DataFrame, features: list[str], fit, val) -> Member:
    X, X_val = table.loc[fit, features].astype(float), table.loc[val, features].astype(float)
    y, y_val = table.loc[fit, "direction"].astype(int), table.loc[val, "direction"].astype(int)
    s, s_val = table.loc[fit, "abs_z"], table.loc[val, "abs_z"]
    weight = None
    if cfg["models"]["balance_classes"]:
        weight = compute_sample_weight("balanced", y)

    direction = _train_seeds(kind, "direction", cfg, X, y, X_val, y_val, weight)
    severity = _train_seeds(kind, "severity", cfg, X, s, X_val, s_val, None)
    calibrator = Calibrator().fit(direction.predict_proba(X_val), y_val.to_numpy())
    return Member(kind, direction, severity, calibrator)


# One estimator per seed, each built and fitted by the kind's own file. The first seed prints its
# progress; every seed a summary line.
def _train_seeds(kind: str, task: str, cfg: dict, X, y, X_val, y_val, weight) -> Seeds:
    module = KINDS[kind]
    seeds = cfg["models"]["seeds"]
    print(f"      {kind} {task} (loss: {LOSSES[task]}), {seeds} seed(s), {len(X)} fit / {len(X_val)} validation days")
    estimators = []
    for seed in range(seeds):
        if task == "direction":
            est = module.classifier(cfg, seed)
        else:
            est = module.regressor(cfg, seed)
        log_every = 0
        if seed == 0:
            log_every = cfg["models"]["log_every"]
        est = module.fit(est, X, y, X_val, y_val, weight, cfg, log_every)
        print_summary(seed, est.losses_, stopping_rounds(cfg) is not None)
        estimators.append(est)
    return Seeds(estimators)


# A prediction model: the mean of its members' calibrated probabilities and severities, and its
# Uncertain threshold. One member is a single model kind; several are an ensemble.
@dataclass
class Model:
    features: list[str]
    members: list[Member]
    threshold: float = 0.0
    info: dict = field(default_factory=dict)

    def probs(self, X) -> np.ndarray:
        return np.mean([m.probs(X) for m in self.members], axis=0)

    def severity(self, X) -> np.ndarray:
        return np.mean([m.severity.predict(X) for m in self.members], axis=0)

    def predict(self, table: pd.DataFrame, days) -> pd.DataFrame:
        X = table.loc[days, self.features].astype(float)
        probs = self.probs(X)
        return frame(days, probs, probs.argmax(axis=1), probs.max(axis=1) >= self.threshold, self.severity(X))


# The Uncertain threshold from validation predictions: the lowest one whose directional hit rate
# beats the baseline's by the margin with at most max_rate of the days Uncertain; the lowest
# threshold if none does.
def uncertain_threshold(probs: np.ndarray, y: np.ndarray, baseline_hit: float, cfg: dict) -> float:
    u = cfg["uncertain"]
    pred, top = probs.argmax(axis=1), probs.max(axis=1)
    for threshold in u["thresholds"]:
        called = top >= threshold
        hit = directional_hit_rate(y, pred, called)
        if 1 - called.mean() <= u["max_rate"] and hit >= baseline_hit + u["margin"]:
            return threshold
    return u["thresholds"][0]


# Each feature's push toward Bullish minus its push toward Bearish, per row (rows x features),
# averaged over the model's members and seeds. Each kind's file gives its SHAP values.
def direction_shap(model: Model, X: pd.DataFrame) -> pd.DataFrame:
    pushes = []
    for member in model.members:
        for estimator in member.direction.estimators:
            values = KINDS[member.kind].contributions(estimator, X)
            pushes.append(values[:, :, BULLISH] - values[:, :, BEARISH])
    return pd.DataFrame(np.mean(pushes, axis=0), index=X.index, columns=X.columns)
