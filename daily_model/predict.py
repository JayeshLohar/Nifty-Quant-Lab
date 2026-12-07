"""The day's prediction: today's NIFTY / SENSEX close-to-close move before the open (8:45) or
after it (9:45, 10:00 or 10:15: the opening up to then), from the newest saved model, into
daily_predictions.

Before the 8:45 run the database must have the previous trading day (after each close:
`python ingest/upstox/backfill.py index --from <a few days ago>` and `... index-daily ...`).
The global markets are refreshed here (Yahoo, the last 10 days); the expiries, the PCR and the
data after the open come live from Upstox. A past day (--date) uses stored data only.

Usage:
    python daily_model/predict.py --at 0845                      # both underlyings, today
    python daily_model/predict.py --at 0945                      # after 9:45 (also 1000, 1015)
    python daily_model/predict.py --at 0845 --date 2026-11-20    # a past day, stored data only
    python daily_model/predict.py --score                        # actual moves of past predictions
"""

import argparse
import json
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

import joblib
import pandas as pd
from sqlalchemy import text

from daily_model.features import RUN_TIMES, add_lags, add_live, load_inputs, make_table, trading_days
from daily_model.live import live_inputs
from daily_model.targets import DIRECTIONS, SEVERITIES, severity_bucket, targets
from daily_model.training.models.ensemble import Model, direction_shap
from daily_model.training.train import CONFIG, RESULTS, load_config
from database import IST, engine, read, upsert
from ingest.upstox.client import Upstox
from ingest.yahoo.daily import RECENT_DAYS, SYMBOLS, daily_bars

TOP_FACTORS = 5


# The newest saved model of the underlying and run time, or the given model.joblib.
def find_model(underlying: str, at: str, path: Path | None) -> Path:
    if path:
        return path
    found = sorted((RESULTS / "models").glob(f"{underlying}_{at}_*/model.joblib"), key=lambda p: p.stat().st_mtime)
    if not found:
        raise SystemExit(f"No saved model: run python daily_model/training/train.py --underlying {underlying} --at {at}")
    return found[-1]


# The last RECENT_DAYS of every global symbol into global_daily.
def refresh_global(today: pd.Timestamp):
    start = (today - pd.Timedelta(days=RECENT_DAYS)).date()
    for symbol in SYMBOLS:
        upsert("global_daily", daily_bars(symbol, start, today.date()), ["symbol", "date"])


# Warn when weekdays between the previous stored day and `day` have no data: holidays, or a
# backfill that hasn't run.
def check_previous_day(prev: pd.Timestamp, day: pd.Timestamp):
    missing = pd.bdate_range(prev + pd.Timedelta(days=1), day - pd.Timedelta(days=1))
    if len(missing):
        listed = ", ".join(f"{d:%Y-%m-%d}" for d in missing)
        print(f"  note: no stored data for {listed}; if those were trading days, run the Upstox backfill first")


# The feature table with a row for `day`, live inputs added when the database doesn't have it.
def table_for(underlying: str, at: str, day: pd.Timestamp, cfg: dict, api: Upstox | None) -> pd.DataFrame:
    inputs = load_inputs(underlying, cfg, at)
    days = trading_days(inputs["daily"], cfg).index
    if day not in days:
        prev = days[days < day][-1]
        check_previous_day(prev, day)
        if api is not None:
            add_live(inputs, live_inputs(api, underlying, day, prev, at, cfg))
    return make_table(inputs, cfg, today=day)


# The largest SHAP pushes of the day: [{feature, value, push, effect}].
def top_factors(model: Model, X: pd.DataFrame) -> list[dict]:
    push = direction_shap(model, X).iloc[0]
    out = []
    for feature in push.abs().sort_values(ascending=False).index[:TOP_FACTORS]:
        value = X[feature].iloc[0]
        out.append({
            "feature": feature,
            "value": None if pd.isna(value) else round(float(value), 4),
            "push": round(float(push[feature]), 4),
            "effect": "bullish" if push[feature] > 0 else "bearish",
        })
    return out


# One prediction row for daily_predictions.
def prediction_row(model: Model, version: str, table: pd.DataFrame, day: pd.Timestamp) -> dict:
    cfg = model.info["config"]
    pred = model.predict(table, pd.DatetimeIndex([day])).iloc[0]
    z = (pred["p_bull"] - pred["p_bear"]) * pred["severity"]
    direction = DIRECTIONS[int(pred["pred"])]
    if not pred["called"]:
        direction = "Uncertain"
    return {
        "date": day.date(), "underlying": model.info["underlying"], "run_at": model.info["at"],
        "model_version": version, "created_at": datetime.now(ZoneInfo(IST)).isoformat(),
        "predicted_z": z, "predicted_pct": z * table.loc[day, "sigma"] * 100,
        "p_bearish": pred["p_bear"], "p_neutral": pred["p_neutral"], "p_bullish": pred["p_bull"],
        "direction": direction,
        "severity": SEVERITIES[int(severity_bucket(pred["severity"], cfg["target"]["severity_edges"]))],
        "severity_z": pred["severity"],
        "confidence": max(pred["p_bear"], pred["p_neutral"], pred["p_bull"]),
        "top_factors": json.dumps(top_factors(model, table.loc[[day], model.features].astype(float))),
    }


def print_row(row: dict, missing: list[str]):
    print(
        f"{row['underlying']} {row['date']} {row['run_at']}: {row['direction']} "
        f"(confidence {row['confidence']:.0%}), predicted {row['predicted_pct']:+.2f}% "
        f"(z {row['predicted_z']:+.2f}), severity {row['severity']}"
    )
    for f in json.loads(row["top_factors"]):
        print(f"    {f['feature']} {f['value']}: {f['effect']} ({f['push']:+.3f})")
    if missing:
        print(f"    missing features (NaN): {', '.join(missing)}")


# Fill actual_z / actual_direction / actual_severity of predictions whose day has an official close.
def score():
    cfg = load_config(CONFIG)
    pending = read("select date, underlying, run_at from daily_predictions where actual_z is null")
    updates = []
    for underlying, rows in pending.groupby("underlying"):
        inputs = load_inputs(underlying, cfg)
        actual = targets(trading_days(inputs["daily"], cfg)["close"], cfg)
        for r in rows.itertuples():
            day = pd.Timestamp(r.date)
            if day not in actual.index or pd.isna(actual.loc[day, "z"]):
                continue
            z = float(actual.loc[day, "z"])
            updates.append({
                "date": r.date, "u": underlying, "run_at": r.run_at, "z": z,
                "direction": DIRECTIONS[int(actual.loc[day, "direction"])],
                "severity": SEVERITIES[int(severity_bucket(abs(z), cfg["target"]["severity_edges"]))],
            })
    if updates:
        with engine.begin() as conn:
            conn.execute(text("""
                update daily_predictions
                set actual_z = :z, actual_direction = :direction, actual_severity = :severity
                where date = :date and underlying = :u and run_at = :run_at
            """), updates)
    print(f"Scored {len(updates)} of {len(pending)} pending predictions")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    parser.add_argument("--at", choices=list(RUN_TIMES), default="0845")
    parser.add_argument("--underlying", choices=["NIFTY", "SENSEX"], help="Default: both")
    parser.add_argument("--date", type=pd.Timestamp, help="A past day (stored data only); default today")
    parser.add_argument("--model", type=Path, help="A model.joblib (default: the newest for the underlying)")
    parser.add_argument("--score", action="store_true", help="Only fill in the actual moves")
    args = parser.parse_args()

    if args.score:
        score()
        return
    if args.model and not args.underlying:
        raise SystemExit("--model is one underlying's model: give --underlying too")

    today = pd.Timestamp(datetime.now(ZoneInfo(IST)).date())
    day = args.date or today
    if day.dayofweek >= 5:
        raise SystemExit(f"{day:%Y-%m-%d} is a weekend")
    api = None
    if day == today:
        refresh_global(today)
        api = Upstox()

    for underlying in [args.underlying] if args.underlying else ["NIFTY", "SENSEX"]:
        path = find_model(underlying, args.at, args.model)
        model = joblib.load(path)
        if not model.info["beats_sp500_baseline"]:
            print(f"  warning: {path.parent.name} did not beat the S&P 500 baseline in its walk-forward test")
        table = table_for(underlying, args.at, day, model.info["config"], api)
        table = add_lags(table, model.info.get("lags", {}))
        row = prediction_row(model, path.parent.name, table, day)
        upsert("daily_predictions", pd.DataFrame([row]), ["date", "underlying", "run_at"])
        missing = [f for f in model.features if pd.isna(table.loc[day, f])]
        print_row(row, missing)


if __name__ == "__main__":
    main()
