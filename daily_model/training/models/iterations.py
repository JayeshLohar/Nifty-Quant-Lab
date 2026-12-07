"""What the model kinds share about iterations: how many run, when training stops, the losses
and the progress printed while they run.

One iteration is one boosting round of a tree model (one more tree per class) or one epoch of
the MLP (every fit day once, in mini-batches). After each, the loss is measured on the fit days
and on the validation days:
- direction (the classifier): multi-class log loss, -log(probability given to the actual class)
- severity (the regressor): RMSE of |z|

The fit loss keeps falling as the model learns the fit days; the validation loss falls too,
then rises once the model starts to memorise them. The iteration with the lowest validation
loss is the one that predicts (keep_best_iteration).
"""

import numpy as np
from sklearn.metrics import log_loss, root_mean_squared_error

LOSSES = {"direction": "multi-class log loss", "severity": "RMSE of |z|"}


# The early-stopping rounds the libraries get: early_stopping_rounds; with 0 the number of
# iterations (all of them run, the best is kept) when keep_best_iteration, else None (the last kept).
def stopping_rounds(cfg: dict) -> int | None:
    m = cfg["models"]
    if m["early_stopping_rounds"]:
        return m["early_stopping_rounds"]
    if m["keep_best_iteration"]:
        return m["iterations"]
    return None


# The loss of some predictions: log loss for class probabilities (rows x 3), RMSE for |z|.
def loss(y, pred) -> float:
    pred = np.asarray(pred)
    if pred.ndim == 2:
        return log_loss(y, pred, labels=[0, 1, 2])
    return root_mean_squared_error(y, pred)


def print_progress(iteration: int, fit_loss: float, val_loss: float):
    print(f"          iteration {iteration:>6}: fit loss {fit_loss:.4f}, validation loss {val_loss:.4f}")


# The fit and validation loss curves from a library's history ({data: {metric: [one per iteration]}},
# the fit days first).
def curves(history: dict) -> tuple[np.ndarray, np.ndarray]:
    fit, val = [np.asarray(next(iter(metrics.values()))) for metrics in history.values()]
    return fit, val


# One line per trained estimator: its iterations, the best one and the losses there and at the end.
def print_summary(seed: int, losses: tuple[np.ndarray, np.ndarray], kept_best: bool):
    fit, val = losses
    best = int(np.argmin(val))
    kept = "best" if kept_best else "last"
    print(
        f"        seed {seed}: {len(val)} iterations; best {best + 1} (fit loss {fit[best]:.4f}, "
        f"validation loss {val[best]:.4f}), last (fit {fit[-1]:.4f}, validation {val[-1]:.4f}); "
        f"predicts with the {kept}"
    )
