"""XGBoost: gradient-boosted trees, grown level by level. Settings: [xgboost] in config.toml."""

import numpy as np
import xgboost

from daily_model.training.models.iterations import curves, print_progress, stopping_rounds


# Prints the fit and validation loss every `every` iterations.
class Progress(xgboost.callback.TrainingCallback):
    def __init__(self, every: int):
        super().__init__()
        self.every = every

    def after_iteration(self, model, epoch, evals_log) -> bool:
        i = epoch + 1
        if self.every and i % self.every == 0:
            fit_loss, val_loss = [list(metrics.values())[0][-1] for metrics in evals_log.values()]
            print_progress(i, fit_loss, val_loss)
        return False


# The direction classifier (3 classes; loss: multi-class log loss).
def classifier(cfg: dict, seed: int):
    return xgboost.XGBClassifier(
        objective="multi:softprob", eval_metric="mlogloss", random_state=seed,
        n_estimators=cfg["models"]["iterations"], early_stopping_rounds=stopping_rounds(cfg), **cfg["xgboost"]
    )


# The severity regressor (|z|; loss: squared error, reported as RMSE).
def regressor(cfg: dict, seed: int):
    return xgboost.XGBRegressor(
        objective="reg:squarederror", eval_metric="rmse", random_state=seed,
        n_estimators=cfg["models"]["iterations"], early_stopping_rounds=stopping_rounds(cfg), **cfg["xgboost"]
    )


# Fit for every iteration (or until early_stopping_rounds), predicting with the best one: the
# last evaluation set (the validation days) is the one early stopping watches.
def fit(est, X, y, X_val, y_val, weight, cfg: dict, log_every: int):
    est.set_params(callbacks=[Progress(log_every)])
    est.fit(X, y, sample_weight=weight, eval_set=[(X, y), (X_val, y_val)], verbose=False)
    est.losses_ = curves(est.evals_result())
    est.set_params(callbacks=None)          # the saved model doesn't need it
    return est


# Exact SHAP values in log-odds as (rows, features, classes), of the iterations that predict.
def contributions(est, X) -> np.ndarray:
    last = getattr(est, "best_iteration", None)
    if last is None:
        last = est.get_booster().num_boosted_rounds() - 1
    data = xgboost.DMatrix(X, missing=np.nan)
    values = est.get_booster().predict(data, pred_contribs=True, iteration_range=(0, last + 1))
    return values[:, :, :-1].transpose(0, 2, 1)
