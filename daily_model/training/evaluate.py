"""Metrics of the test predictions, and the report of one experiment.

A prediction frame (one per model or baseline) is indexed by day: p_bear, p_neutral, p_bull
(calibrated class probabilities), pred (0 Bearish / 1 Neutral / 2 Bullish, the top class),
called (False: Uncertain) and severity (predicted |z|).
"""

import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from sklearn.metrics import balanced_accuracy_score, confusion_matrix, log_loss, mean_absolute_error

from daily_model.targets import DIRECTIONS, NEUTRAL, severity_bucket

PROB_COLUMNS = ["p_bear", "p_neutral", "p_bull"]
LABELS = [0, 1, 2]
SIMPLER_BY = 0.005          # a single model within this log loss of the ensemble is preferred
BLUE, ORANGE, GRAY = "#2a78d6", "#eb6834", "#8a8984"


def frame(days, probs, pred, called, severity) -> pd.DataFrame:
    out = pd.DataFrame(np.asarray(probs), columns=PROB_COLUMNS, index=days)
    out["pred"] = np.asarray(pred, dtype=int)
    out["called"] = np.asarray(called, dtype=bool)
    out["severity"] = np.asarray(severity, dtype=float)
    return out


# Share of the Bullish / Bearish calls (not Uncertain) that were right; NaN without any.
def directional_hit_rate(y, pred, called) -> float:
    calls = np.asarray(called) & (np.asarray(pred) != NEUTRAL)
    if not calls.any():
        return np.nan
    return float((np.asarray(pred)[calls] == np.asarray(y)[calls]).mean())


def _actual(pred: pd.DataFrame, table: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    rows = table.loc[pred.index]
    return rows["direction"].astype(int).to_numpy(), rows["abs_z"].to_numpy()


# Every metric of one model's (or baseline's) test predictions.
def metrics(pred: pd.DataFrame, table: pd.DataFrame, cfg: dict) -> dict:
    y, abs_z = _actual(pred, table)
    probs = pred[PROB_COLUMNS].to_numpy()
    onehot = np.eye(3)[y]
    edges = cfg["target"]["severity_edges"]
    bucket_error = np.abs(severity_bucket(pred["severity"], edges) - severity_bucket(abs_z, edges))
    return {
        "days": len(pred),
        "log_loss": log_loss(y, probs, labels=LABELS),
        "balanced_accuracy": balanced_accuracy_score(y, pred["pred"]),
        "directional_hit_rate": directional_hit_rate(y, pred["pred"], pred["called"]),
        "brier": float(((probs - onehot) ** 2).sum(axis=1).mean()),
        "severity_within_1": float((bucket_error <= 1).mean()),
        "severity_mae": mean_absolute_error(abs_z, pred["severity"]),
        "uncertain_rate": float(1 - pred["called"].mean()),
    }


# One row of metrics per model and baseline, best log loss first.
def metrics_table(preds: dict[str, pd.DataFrame], table: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    rows = {name: metrics(pred, table, cfg) for name, pred in preds.items()}
    return pd.DataFrame(rows).T.sort_values("log_loss")


# Balanced accuracy per test month (rows) and model (columns).
def monthly(preds: dict[str, pd.DataFrame], table: pd.DataFrame) -> pd.DataFrame:
    out = {}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")         # a month can lack a class
        for name, pred in preds.items():
            y, _ = _actual(pred, table)
            months = pred.index.to_period("M").astype(str)
            out[name] = pd.Series(y, index=pred.index).groupby(months).apply(
                lambda g: balanced_accuracy_score(g, pred.loc[g.index, "pred"])
            )
    return pd.DataFrame(out)


# The best model: lowest log loss among the models whose balanced accuracy beats the S&P 500
# baseline's (among all models if none does); a single model close to the ensemble wins.
def best_model(table: pd.DataFrame, model_names: list[str]) -> tuple[str, bool]:
    models = table.loc[model_names].sort_values("log_loss")
    beating = models[models["balanced_accuracy"] > table.loc["sp500_sign", "balanced_accuracy"]]
    pool = beating if len(beating) else models
    best = pool.index[0]
    if best == "ensemble":
        singles = pool.drop("ensemble")
        if len(singles) and singles["log_loss"].iloc[0] - pool.loc["ensemble", "log_loss"] <= SIMPLER_BY:
            best = singles.index[0]
    return best, len(beating) > 0


def confusion(pred: pd.DataFrame, table: pd.DataFrame) -> pd.DataFrame:
    y, _ = _actual(pred, table)
    matrix = confusion_matrix(y, pred["pred"], labels=LABELS)
    return pd.DataFrame(
        matrix,
        index=[f"actual {d}" for d in DIRECTIONS],
        columns=[f"predicted {d}" for d in DIRECTIONS],
    )


# Stated confidence (the top probability) against how often the top class was right, in 10% bins.
def calibration_table(pred: pd.DataFrame, table: pd.DataFrame) -> pd.DataFrame:
    y, _ = _actual(pred, table)
    probs = pred[PROB_COLUMNS].to_numpy()
    rows = pd.DataFrame({
        "bin": np.floor(probs.max(axis=1) * 10) / 10,
        "confidence": probs.max(axis=1),
        "hit": probs.argmax(axis=1) == y,
    })
    return rows.groupby("bin").agg(
        days=("hit", "size"), mean_confidence=("confidence", "mean"), hit_rate=("hit", "mean")
    )


def _figure_monthly(month_table: pd.DataFrame, best: str) -> go.Figure:
    fig = go.Figure()
    for name, color in [(best, BLUE), ("sp500_sign", ORANGE)]:
        fig.add_scatter(
            x=month_table.index, y=month_table[name], name=name, mode="lines+markers",
            line=dict(color=color, width=2), marker=dict(size=8),
        )
    fig.add_hline(y=1 / 3, line=dict(color=GRAY, dash="dot", width=1), annotation_text="chance (1/3)")
    fig.update_layout(title="Balanced accuracy per test month", yaxis=dict(range=[0, 1]), height=360)
    return fig


def _figure_calibration(cal: pd.DataFrame, best: str) -> go.Figure:
    fig = go.Figure()
    fig.add_scatter(
        x=[0.3, 1], y=[0.3, 1], name="perfect", mode="lines", line=dict(color=GRAY, dash="dot", width=1)
    )
    fig.add_scatter(
        x=cal["mean_confidence"], y=cal["hit_rate"], name=best, mode="lines+markers",
        line=dict(color=BLUE, width=2), marker=dict(size=8), text=[f"{d} days" for d in cal["days"]],
    )
    fig.update_layout(
        title=f"Calibration: {best}", xaxis_title="stated confidence", yaxis_title="actual hit rate", height=360
    )
    return fig


# report.html: the metrics table, monthly balanced accuracy, calibration, confusion matrix, SHAP
# importance (the saved model's report only).
def write_html(out: Path, title: str, sections: dict):
    figures = [
        _figure_monthly(sections["monthly"], sections["best"]),
        _figure_calibration(sections["calibration"], sections["best"]),
    ]
    parts = [
        f"<h1>{title}</h1>",
        f"<p>{sections['note']}</p>",
        "<h2>Test metrics</h2>", sections["metrics"].round(4).to_html(),
    ]
    for i, fig in enumerate(figures):
        parts.append(fig.to_html(full_html=False, include_plotlyjs=(i == 0)))
    parts += [
        f"<h2>Confusion matrix: {sections['best']}</h2>", sections["confusion"].to_html(),
        "<h2>Calibration table</h2>", sections["calibration"].round(3).to_html(),
    ]
    if sections.get("shap") is not None:
        parts += [
            "<h2>Mean |SHAP| (direction: bullish minus bearish), saved model</h2>",
            sections["shap"].round(4).to_frame("mean_abs_shap").to_html(),
        ]
    if sections.get("holdout") is not None:
        parts += ["<h2>Final test (holdout months)</h2>", sections["holdout"].round(4).to_html()]
    style = (
        "body{font-family:system-ui,sans-serif;margin:24px;color:#0b0b0b;background:#fcfcfb}"
        "table{border-collapse:collapse;font-size:13px}td,th{border:1px solid #ddd;padding:4px 8px;text-align:right}"
    )
    html = f"<!doctype html><html><head><meta charset='utf-8'><title>{title}</title><style>{style}</style></head><body>"
    out.write_text(html + "\n".join(parts) + "</body></html>")
