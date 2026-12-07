"""CatBoost: gradient-boosted symmetric trees with ordered boosting, which overfit less on
small data. Settings: [catboost] in config.toml."""

import catboost
import numpy as np

from daily_model.training.models.iterations import curves, print_progress, stopping_rounds


# Prints the fit and validation loss every `every` iterations.
class Progress:
    def __init__(self, every: int):
        self.every = every

    def after_iteration(self, info) -> bool:
        if self.every and info.iteration % self.every == 0:
            fit_loss, val_loss = [list(metrics.values())[0][-1] for metrics in info.metrics.values()]
            print_progress(info.iteration, fit_loss, val_loss)
        return True


# The direction classifier (3 classes; loss: multi-class log loss).
def classifier(cfg: dict, seed: int):
    return catboost.CatBoostClassifier(
        loss_function="MultiClass", random_seed=seed, iterations=cfg["models"]["iterations"],
        early_stopping_rounds=stopping_rounds(cfg), **cfg["catboost"]
    )


# The severity regressor (|z|; loss: squared error, reported as RMSE).
def regressor(cfg: dict, seed: int):
    return catboost.CatBoostRegressor(
        loss_function="RMSE", random_seed=seed, iterations=cfg["models"]["iterations"],
        early_stopping_rounds=stopping_rounds(cfg), **cfg["catboost"]
    )


# Fit for every iteration (or until early_stopping_rounds); with keep_best_iteration the model is
# cut back to its best iteration.
def fit(est, X, y, X_val, y_val, weight, cfg: dict, log_every: int):
    est.fit(
        X, y, sample_weight=weight, eval_set=(X_val, y_val),
        use_best_model=stopping_rounds(cfg) is not None, callbacks=[Progress(log_every)],
    )
    est.losses_ = curves(est.get_evals_result())
    return est


# Exact SHAP values in log-odds as (rows, features, classes).
def contributions(est, X) -> np.ndarray:
    values = est.get_feature_importance(catboost.Pool(X), type="ShapValues")
    return values[:, :, :-1].transpose(0, 2, 1)
