"""Neural network (a multi-layer perceptron): the features through hidden layers of ReLU units
(hidden_layers, e.g. 64 then 32) to the 3 class probabilities, or to |z|. Settings: [mlp] in
config.toml.

Missing values are filled with the fit days' median and every feature standardised first. One
iteration is one epoch: the fit days in mini-batches of batch_size, each batch moving the
weights (Adam) to lower the loss (direction: multi-class log loss, severity: squared error,
plus the L2 penalty alpha). After every epoch the fit and validation days' losses are measured
and the weights of the epoch with the lowest validation loss are kept (keep_best_iteration).
"""

import copy

import numpy as np
import pandas as pd
import shap
from sklearn.impute import SimpleImputer
from sklearn.neural_network import MLPClassifier, MLPRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from daily_model.training.models.iterations import loss, print_progress, stopping_rounds

SHAP_BACKGROUND = 50        # rows a hidden feature's value is drawn from in the SHAP estimate


# The network and its input preparation (median fill, standardising).
class Network:
    def __init__(self, net):
        self.net = net
        self.prepare = make_pipeline(SimpleImputer(strategy="median", keep_empty_features=True), StandardScaler())

    def predict_proba(self, X) -> np.ndarray:
        return self.net.predict_proba(self.prepare.transform(X))

    def predict(self, X) -> np.ndarray:
        return self.net.predict(self.prepare.transform(X))

    def output(self, X) -> np.ndarray:
        if isinstance(self.net, MLPClassifier):
            return self.net.predict_proba(X)
        return self.net.predict(X)


def _settings(cfg: dict, seed: int) -> dict:
    p = cfg["mlp"]
    return dict(
        hidden_layer_sizes=tuple(p["hidden_layers"]), alpha=p["alpha"],
        learning_rate_init=p["learning_rate"], batch_size=p["batch_size"], random_state=seed,
    )


# The direction classifier (3 classes; loss: multi-class log loss).
def classifier(cfg: dict, seed: int):
    return Network(MLPClassifier(**_settings(cfg, seed)))


# The severity regressor (|z|; loss: squared error, reported as RMSE).
def regressor(cfg: dict, seed: int):
    return Network(MLPRegressor(**_settings(cfg, seed)))


# One epoch: every fit day once, in mini-batches.
def _epoch(net, X, y, weight):
    if isinstance(net, MLPClassifier):
        net.partial_fit(X, y, classes=[0, 1, 2], sample_weight=weight)
    else:
        net.partial_fit(X, y, sample_weight=weight)


# Train epoch by epoch for every iteration (or until early_stopping_rounds), printing the fit and
# validation loss every log_every epochs; the best epoch's weights are kept.
def fit(est, X, y, X_val, y_val, weight, cfg: dict, log_every: int):
    X = est.prepare.fit_transform(X)
    X_val = est.prepare.transform(X_val)
    y, y_val = np.asarray(y), np.asarray(y_val)
    rounds = stopping_rounds(cfg)
    fit_losses, val_losses = [], []
    best_epoch, best_weights = 0, None

    for epoch in range(1, cfg["models"]["iterations"] + 1):
        _epoch(est.net, X, y, weight)
        fit_losses.append(loss(y, est.output(X)))
        val_losses.append(loss(y_val, est.output(X_val)))
        if val_losses[-1] <= min(val_losses):
            best_epoch, best_weights = epoch, copy.deepcopy((est.net.coefs_, est.net.intercepts_))
        if log_every and epoch % log_every == 0:
            print_progress(epoch, fit_losses[-1], val_losses[-1])
        if rounds and epoch - best_epoch >= rounds:
            break

    if rounds:
        est.net.coefs_, est.net.intercepts_ = best_weights
    est.losses_ = (np.array(fit_losses), np.array(val_losses))
    return est


# SHAP values in log-probability as (rows, features, classes), estimated by shap's permutation
# method (a network has no exact fast one): each feature hidden in turn, its value drawn from a
# sample of the rows. The Bullish minus Bearish push is then a log-odds, like the trees'.
def contributions(est, X: pd.DataFrame) -> np.ndarray:
    def log_probs(rows):
        rows = pd.DataFrame(rows, columns=X.columns)
        return np.log(np.clip(est.predict_proba(rows), 1e-9, 1))

    background = X.sample(min(len(X), SHAP_BACKGROUND), random_state=0)
    explainer = shap.PermutationExplainer(log_probs, background)
    return explainer(X, max_evals=2 * X.shape[1] + 1, silent=True).values
