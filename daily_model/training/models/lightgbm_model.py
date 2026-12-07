"""LightGBM: gradient-boosted trees, grown leaf by leaf. Settings: [lightgbm] in config.toml."""

import lightgbm
import numpy as np

from daily_model.training.models.iterations import print_progress, stopping_rounds


# The direction classifier (3 classes; loss: multi-class log loss).
def classifier(cfg: dict, seed: int):
    return lightgbm.LGBMClassifier(n_estimators=cfg["models"]["iterations"], random_state=seed, **cfg["lightgbm"])


# The severity regressor (|z|; loss: squared error, reported as RMSE).
def regressor(cfg: dict, seed: int):
    return lightgbm.LGBMRegressor(
        n_estimators=cfg["models"]["iterations"], metric="rmse", random_state=seed, **cfg["lightgbm"]
    )


# Records the fit and validation loss after every iteration, printing them every `every`.
class Progress:
    def __init__(self, every: int):
        self.every = every
        self.fit, self.val = [], []

    def __call__(self, env):
        self.fit.append(env.model.eval_train()[0][2])
        self.val.append(env.evaluation_result_list[0][2])
        i = env.iteration + 1
        if self.every and i % self.every == 0:
            print_progress(i, self.fit[-1], self.val[-1])


# Fit for every iteration (or until early_stopping_rounds), predicting with the best one.
def fit(est, X, y, X_val, y_val, weight, cfg: dict, log_every: int):
    progress = Progress(log_every)
    callbacks = [progress]
    rounds = stopping_rounds(cfg)
    if rounds:
        callbacks.append(lightgbm.early_stopping(rounds, verbose=False))
    est.fit(X, y, sample_weight=weight, eval_X=(X_val,), eval_y=(y_val,), callbacks=callbacks)
    est.losses_ = (np.array(progress.fit), np.array(progress.val))
    return est


# Exact SHAP values in log-odds as (rows, features, classes), of the iterations that predict.
def contributions(est, X) -> np.ndarray:
    values = np.asarray(est.predict(X, pred_contrib=True))
    return values.reshape(len(X), 3, X.shape[1] + 1)[:, :, :-1].transpose(0, 2, 1)
