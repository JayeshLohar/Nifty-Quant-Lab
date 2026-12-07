"""Train and evaluate the daily move model of one underlying, then save the best one.

The goal: today's close-to-close move (z: the move in units of a normal day's move, as Bearish /
Neutral / Bullish and a severity) from what's known before the run time: the previous day's
metrics and, optionally, the 2 and 3 days before.

1. The feature table: one row per trading day, its features (features.py) and targets. The
   first days have no target (σ needs sigma_min_days of history): they only warm up.
2. The split (--split). random (default): a random 10% of the days are the test days, 10% of
   the rest the validation days, the rest the fit days. walk_forward: expanding folds, one test
   month each, trained on every day before it (the last 3 months held out).
3. Per days back (--lags 1 2 3, lags.py): 1 = every feature of the previous day; 2 and 3 add the
   most important features of each earlier day, chosen on the fit and validation days.
4. Per days back: the baselines, every model kind (LightGBM, CatBoost, XGBoost, MLP) and
   their ensemble, trained on the fit days for every iteration (the fit and
   validation loss printed as they go), calibrated and given their Uncertain threshold on the
   validation days, then predicting the test days.
5. Metrics on the test days; the best days back and model: lowest log loss among those whose
   balanced accuracy beats the S&P 500 baseline.
6. That one trained again on every day (validation days split off as in 2) and saved for predict.py.

Usage:
    python daily_model/training/train.py                                   # NIFTY 8:45, 1 / 2 / 3 days back
    python daily_model/training/train.py --lags 2                          # only 2 days back
    python daily_model/training/train.py --split walk_forward              # tested as it's used live
    python daily_model/training/train.py --underlying SENSEX --at 0945      # after the open: 0945, 1000, 1015
    python daily_model/training/train.py --experiment quick --set models.iterations=1000 models.seeds=1
    python daily_model/training/train.py --experiment small_trees --set lightgbm.num_leaves=5 xgboost.max_depth=2
    python daily_model/training/train.py --split walk_forward --final-test # also the holdout months: once, at the end

--set overrides config values (section.key=TOML value; strings in quotes, e.g.
models.use='["catboost"]'); they're recorded in each report's overrides.txt.

Writes results/daily_model/<underlying>_<at>_<experiment>/: comparison.csv (every days back and
model side by side) and per days back a folder <n>_days/ (report.html, metrics.csv, monthly.csv,
predictions.csv, features.csv, config.toml; shap.csv for the saved one). The model goes to
results/daily_model/models/<underlying>_<at>_<experiment>_<date>/model.joblib.
"""

import argparse
import shutil
import tomllib
from collections import defaultdict
from dataclasses import dataclass
from datetime import date
from pathlib import Path

import joblib
import pandas as pd

from daily_model.features import RUN_TIMES, add_lags, build, feature_columns, lag_columns
from daily_model.targets import DIRECTIONS
from daily_model.training.baselines import baselines, rule_calls
from daily_model.training.evaluate import (
    best_model, calibration_table, confusion, directional_hit_rate, metrics_table, monthly, write_html
)
from daily_model.training.lags import choose_lags
from daily_model.training.models.ensemble import Model, direction_shap, train_member, uncertain_threshold
from daily_model.training.validation import folds, random_split, split_validation

CONFIG = Path(__file__).resolve().parents[1] / "config.toml"
RESULTS = Path(__file__).resolve().parents[2] / "results" / "daily_model"
SUMMARY_COLUMNS = ["days", "log_loss", "balanced_accuracy", "directional_hit_rate", "severity_mae", "uncertain_rate"]
RANDOM_NOTE = (
    " A random split trains on days after its test days, so these results are better than the"
    " model can do live: check the chosen setup with --split walk_forward."
)


# One days-back setup: its lag features, table, and every model's test predictions and metrics.
@dataclass
class Variant:
    lags: int
    spec: dict[int, list[str]]
    table: pd.DataFrame
    features: list[str]
    preds: dict[str, pd.DataFrame]
    metrics: pd.DataFrame


def load_config(path: Path) -> dict:
    with open(path, "rb") as f:
        return tomllib.load(f)


# Apply --set overrides ("section.key=value", the value in TOML syntax) to the config.
def apply_overrides(cfg: dict, overrides: list[str]) -> dict:
    for item in overrides:
        key, value = item.split("=", 1)
        section, name = key.split(".", 1)
        if name not in cfg[section]:
            raise SystemExit(f"--set {item}: no {name} in [{section}]")
        cfg[section][name] = tomllib.loads(f"v = {value}")["v"]
    return cfg


# The days a model can learn from and be tested on: those with a target (z needs sigma_min_days
# of σ history), from the max_lags-th trading day on (so each has its days back).
def usable_days(table: pd.DataFrame, max_lags: int) -> pd.DatetimeIndex:
    days = table.index[max_lags - 1:]
    return days[table.loc[days, "z"].notna()]


def class_balance(table: pd.DataFrame, days: pd.DatetimeIndex) -> str:
    shares = table.loc[days, "direction"].value_counts(normalize=True).sort_index()
    return ", ".join(f"{DIRECTIONS[int(k)]} {v:.0%}" for k, v in shares.items())


# How much data there is: the trading days loaded, the warm-up ones and the usable ones.
def print_data(table: pd.DataFrame, days: pd.DatetimeIndex):
    print(f"{len(table)} trading days loaded ({table.index[0]:%Y-%m-%d} .. {table.index[-1]:%Y-%m-%d})")
    print(f"  {len(table) - len(days)} without a target (σ warm-up): not used")
    print(f"  {len(days)} usable days ({days[0]:%Y-%m-%d} .. {days[-1]:%Y-%m-%d}): {class_balance(table, days)}")


# The folds of the split: one random split, or the walk-forward folds (holdout: the holdout months').
def make_folds(days: pd.DatetimeIndex, cfg: dict, split: str, holdout: bool = False) -> list:
    v = cfg["validation"]
    if split == "random":
        return [random_split(days, v["test_share"], v["val_share"], v["split_seed"])]
    return folds(days, cfg, holdout)


# The saved model's fit and validation days: every usable day, the validation ones split off as in
# the split (random: val_share of them at random; walk_forward: the last inner_val_months).
def final_split(days: pd.DatetimeIndex, cfg: dict, split: str):
    v = cfg["validation"]
    if split == "random":
        fold = random_split(days, 0, v["val_share"], v["split_seed"])
        return fold.fit, fold.val
    return split_validation(days, v["inner_val_months"])


# The model kinds trained on the fit days, plus their ensemble, each with its Uncertain
# threshold chosen on the validation days.
def fold_models(table, cfg, features, calls, fit, val, kinds) -> dict[str, Model]:
    members = {kind: train_member(kind, cfg, table, features, fit, val) for kind in kinds}
    candidates = {kind: [member] for kind, member in members.items()}
    if len(members) > 1:
        candidates["ensemble"] = list(members.values())

    X_val = table.loc[val, features].astype(float)
    y_val = table.loc[val, "direction"].astype(int).to_numpy()
    sp = baselines(table, calls, fit, val)["sp500_sign"]
    sp_hit = directional_hit_rate(y_val, sp["pred"], sp["called"])

    models = {}
    for name, group in candidates.items():
        model = Model(features, group)
        model.threshold = uncertain_threshold(model.probs(X_val), y_val, sp_hit, cfg)
        models[name] = model
    return models


# Test predictions of every model and baseline, pooled over the folds.
def walk_forward(table, cfg, features, fold_list) -> dict[str, pd.DataFrame]:
    calls = rule_calls(table, cfg)
    preds = defaultdict(list)
    for fold in fold_list:
        print(f"  {fold.month}: fit {len(fold.fit)} + validation {len(fold.val)} days -> test {len(fold.test)}")
        for name, pred in baselines(table, calls, fold.train, fold.test).items():
            preds[name].append(pred)
        models = fold_models(table, cfg, features, calls, fold.fit, fold.val, cfg["models"]["use"])
        for name, model in models.items():
            preds[name].append(model.predict(table, fold.test))
    return {name: pd.concat(frames) for name, frames in preds.items()}


# One days-back setup: its days back chosen on the first fold's fit and validation days (before
# or apart from every test day), then every model's test predictions and their metrics.
def run_variant(table, cfg, base: list[str], lags: int, fold_list) -> Variant:
    print(f"\n=== {lags} day(s) back ===")
    first = fold_list[0]
    spec = choose_lags(table, cfg, base, lags, first.fit, first.val)
    table = add_lags(table, spec)
    features = base + lag_columns(spec)
    print(f"  {len(features)} features")
    preds = walk_forward(table, cfg, features, fold_list)
    return Variant(lags, spec, table, features, preds, metrics_table(preds, table, cfg))


# The best days back and model: each variant's best (evaluate.best_model), then the lowest log
# loss, those beating the S&P 500 baseline first.
def best_variant(variants: dict[int, Variant], model_names: list[str]) -> tuple[int, str, bool]:
    picks = []
    for v in variants.values():
        best, beats = best_model(v.metrics, model_names)
        picks.append((not beats, v.metrics.loc[best, "log_loss"], v.lags, best))
    misses, _, lags, best = min(picks)
    return lags, best, not misses


# Every days back's models and baselines side by side.
def comparison(variants: dict[int, Variant]) -> pd.DataFrame:
    tables = {v.lags: v.metrics[SUMMARY_COLUMNS] for v in variants.values()}
    return pd.concat(tables, names=["days_back", "model"])


# The chosen days back and model trained on every usable day, the days back chosen again on them.
def final_model(table, cfg, base: list[str], lags: int, best: str, days, split: str):
    print(f"\n=== The saved model: {best}, {lags} day(s) back, trained on all {len(days)} usable days ===")
    fit, val = final_split(days, cfg, split)
    spec = choose_lags(table, cfg, base, lags, fit, val)
    table = add_lags(table, spec)
    features = base + lag_columns(spec)
    kinds = cfg["models"]["use"]
    if best != "ensemble":
        kinds = [best]
    model = fold_models(table, cfg, features, rule_calls(table, cfg), fit, val, kinds)[best]
    return model, table, spec


# The report's summary line of one days-back setup.
def variant_note(v: Variant, best: str, beats: bool, days, fold_list, split: str) -> str:
    back = "; ".join(f"{k} days back: {', '.join(names)}" for k, names in v.spec.items())
    if not back:
        back = "the previous day only"
    test_days = sum(len(f.test) for f in fold_list)
    note = (
        f"{v.lags} day(s) back, {len(v.features)} features ({back}). {len(days)} usable days, "
        f"{split} split: {len(fold_list)} fold(s), {test_days} test days. Classes: {class_balance(v.table, days)}. "
        f"Best model: {best} ({'beats' if beats else 'does NOT beat'} the S&P 500 baseline on balanced accuracy)."
    )
    if split == "random":
        note += RANDOM_NOTE
    return note


# One days-back setup's report folder.
def write_outputs(folder: Path, args, v: Variant, best: str, note: str, holdout=None, shap_importance=None):
    folder.mkdir(parents=True, exist_ok=True)
    v.metrics.to_csv(folder / "metrics.csv")
    month_table = monthly(v.preds, v.table)
    month_table.to_csv(folder / "monthly.csv")
    pd.concat(v.preds, names=["model", "date"]).to_csv(folder / "predictions.csv")
    v.table.to_csv(folder / "features.csv", index_label="date")
    if shap_importance is not None:
        shap_importance.to_csv(folder / "shap.csv", header=["mean_abs_shap"])
    if holdout is not None:
        holdout.to_csv(folder / "holdout_metrics.csv")
    shutil.copy(args.config, folder / "config.toml")
    (folder / "overrides.txt").write_text("\n".join(args.set) + "\n")

    cal = calibration_table(v.preds[best], v.table)
    title = f"Daily model: {args.underlying} {args.at} ({args.experiment}), {v.lags} day(s) back"
    write_html(folder / "report.html", title, {
        "note": note, "metrics": v.metrics, "monthly": month_table, "best": best,
        "calibration": cal, "confusion": confusion(v.preds[best], v.table), "shap": shap_importance,
        "holdout": holdout,
    })


def save_model(model: Model, name: str, metrics: pd.DataFrame) -> Path:
    folder = RESULTS / "models" / f"{name}_{date.today()}"
    folder.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, folder / "model.joblib")
    metrics.to_csv(folder / "metrics.csv")
    return folder


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    parser.add_argument("--underlying", choices=["NIFTY", "SENSEX"], default="NIFTY")
    parser.add_argument("--at", choices=list(RUN_TIMES), default="0845", help="Run time of the model")
    parser.add_argument("--lags", type=int, nargs="+", choices=[1, 2, 3], default=[1, 2, 3], help="Days back to try")
    parser.add_argument("--split", choices=["random", "walk_forward"], default="random")
    parser.add_argument("--experiment", default="core", help="Name of the report folder")
    parser.add_argument("--config", type=Path, default=CONFIG)
    parser.add_argument("--final-test", action="store_true", help="walk_forward: also test the holdout months (once, at the end)")
    parser.add_argument("--set", nargs="*", default=[], metavar="KEY=VALUE", help="Override config values")
    args = parser.parse_args()
    if args.final_test and args.split == "random":
        parser.error("--final-test is for --split walk_forward (the random split's test days are its final test)")
    return args


def main():
    args = parse_args()
    cfg = apply_overrides(load_config(args.config), args.set)
    base = feature_columns(cfg, args.at)
    name = f"{args.underlying}_{args.at}_{args.experiment}"
    out = RESULTS / name

    print(f"Feature table of {args.underlying} ...")
    table = build(args.underlying, cfg, args.at)
    days = usable_days(table, max(args.lags))
    print_data(table, days)
    fold_list = make_folds(days, cfg, args.split)
    if not fold_list:
        raise SystemExit(f"Only {len(days)} days with a target: no fold has {cfg['validation']['min_train_days']} training days")
    print(f"{args.split} split: {len(fold_list)} fold(s); {len(base)} features of the previous day")

    variants = {lags: run_variant(table, cfg, base, lags, fold_list) for lags in args.lags}
    first = next(iter(variants.values()))
    model_names = [n for n in first.preds if n in cfg["models"]["use"] or n == "ensemble"]
    lags, best, beats = best_variant(variants, model_names)
    chosen = variants[lags]

    holdout = None
    if args.final_test:
        print("\nFinal test on the holdout months:")
        holdout_preds = walk_forward(chosen.table, cfg, chosen.features, make_folds(days, cfg, args.split, holdout=True))
        holdout = metrics_table(holdout_preds, chosen.table, cfg)

    model, final_table, spec = final_model(table, cfg, base, lags, best, days, args.split)
    model.info = {
        "underlying": args.underlying, "at": args.at, "experiment": args.experiment, "model": best,
        "lags": spec, "split": args.split, "trained_through": str(days[-1].date()),
        "beats_sp500_baseline": beats, "config": cfg,
    }
    print("SHAP of the saved model ...")
    shap_importance = direction_shap(model, final_table.loc[days, model.features].astype(float)).abs().mean()
    shap_importance = shap_importance.sort_values(ascending=False)

    out.mkdir(parents=True, exist_ok=True)
    compare = comparison(variants)
    compare.to_csv(out / "comparison.csv")
    for v in variants.values():
        v_best, v_beats = best_model(v.metrics, model_names)
        note = variant_note(v, v_best, v_beats, days, fold_list, args.split)
        if v.lags == lags:
            write_outputs(out / f"{v.lags}_days", args, v, v_best, note, holdout, shap_importance)
        else:
            write_outputs(out / f"{v.lags}_days", args, v, v_best, note)
    folder = save_model(model, name, compare)

    print()
    print(compare.round(3).to_string())
    if holdout is not None:
        print("\nHoldout months:")
        print(holdout[SUMMARY_COLUMNS].round(3).to_string())
    verdict = "beats" if beats else "does NOT beat"
    print(f"\nBest: {best}, {lags} day(s) back ({verdict} the S&P 500 baseline on balanced accuracy).")
    if args.split == "random":
        print(RANDOM_NOTE.strip())
    print(f"Reports: {out}/<n>_days/report.html, comparison: {out / 'comparison.csv'}")
    print(f"Model:   {folder / 'model.joblib'}")


if __name__ == "__main__":
    main()
