# Trading data

Historical 1-minute data for Nifty 50 / Sensex options and index futures from Upstox into
local Postgres, plus computed option, chain and daily metrics, and a visual simulator for
strategies.

## Layout

```
database/              Postgres: connection, schema.sql
  create_tables.py     python database/create_tables.py
ingest/                getting market data in, one folder per source
  upstox/              historical index / option / futures candles -> Postgres
    backfill.py        python ingest/upstox/backfill.py index | options | futures ...
  kotak/               Kotak Neo historical candles and live ticks -> CSV; index candles -> Postgres
    backfill.py        python ingest/kotak/backfill.py --from 2019-01-01
    historical.py      python ingest/kotak/historical.py RELIANCE ...
    live.py            python ingest/kotak/live.py RELIANCE TCS ...
  yahoo/               global markets' daily open / close (yfinance) -> Postgres
    daily.py           python ingest/yahoo/daily.py --from 2024-01-01
  events.py            events.csv -> the events table: python ingest/events.py
metrics/               IV / Greeks, chain and daily metrics from the candles
  compute.py           python metrics/compute.py --from 2025-01-01
daily_model/           the daily NIFTY / SENSEX move model (8:45, and 9:45 / 10:00 / 10:15 predictions)
  config.toml          every setting: features, learning rate, trees, folds ...
  predict.py           python daily_model/predict.py --at 0845 | --score
  training/            training and testing the model
    train.py           python daily_model/training/train.py --underlying NIFTY --at 0845
    lags.py            which features of 2 / 3 days back are added
    models/            one file per model: lightgbm_model, catboost_model, xgboost_model,
                       mlp_model; iterations.py (iterations, losses, progress);
                       ensemble.py (seeds, calibration, Uncertain, SHAP)
simulator/             the strategy simulator
  simulate.py          python simulator/simulate.py orb --day 2025-03-05
strategies/            one strategy per file
```

Run the commands from the project root. `pip install -r requirements.txt` also installs the
project itself (`-e .`, pyproject.toml), which lets the scripts in the folders import each other.

## Setup (once)

```bash
python3 -m venv .venv && .venv/bin/pip install -r requirements.txt
createdb trading
.venv/bin/python database/create_tables.py
```

`.env` needs `UPSTOX_ACCESS_TOKEN`, `APP_DB_URL` and `RISK_FREE_RATE`.

## Pull historical data

Run in order, all from the same start date:

```bash
cd ~/Jayesh/trading
source .venv/bin/activate

python ingest/upstox/backfill.py index --from 2025-01-01
python ingest/upstox/backfill.py options --from 2025-01-01
python metrics/compute.py --from 2025-01-01
```

1. `index` pulls Nifty 50, Sensex and India VIX 1-minute candles (a few seconds).
2. `options` pulls expired options for both underlyings. It takes about 5-6 hours, mostly
   pauses to stay under Upstox's limit of ~2,000 requests per 30 minutes.
3. `metrics/compute.py` computes IV/Greeks, chain metrics and daily metrics, from real trades
   only: zero-volume option candles are filler rows (previous close copied, OI 0) and are
   skipped.

To use a different start date, change `2025-01-01` in all three commands.

Every command is safe to stop (Ctrl+C) and re-run: candles resume where they stopped and
metrics are overwritten.

Options default to the last 7 trading days before each expiry and every strike within
20 steps of the spot range in that window (`--days`, `--strikes`).

### Index futures (price and volume, for VWAP)

```bash
python ingest/upstox/backfill.py futures --from 2024-10-01      # both underlyings, up to today
python ingest/upstox/backfill.py futures --from 2024-10-01 --to 2025-12-31 --underlying SENSEX
python ingest/upstox/backfill.py futures-update                 # keep it current: only the missing days
```

- `futures` pulls every monthly contract over the days it is the near-month contract: from
  the day after the previous monthly expiry to its own expiry. Expired contracts come from
  `/v2/expired-instruments/future/contract` (one request per contract) and the
  expired-candle endpoint the options use; the contract that hasn't expired yet is found in
  Upstox's public instrument file (`complete.json.gz`, one download of a few tens of MB,
  no login) and pulled with the regular historical-candle API. Candles are fetched in
  28-day windows, so a contract is 2 requests (1 in short months). They're stored in
  `instruments` (type `FUT`, its expiry, strike NULL, lot size, Upstox key) and
  `candles_1m` (with volume and OI).
- Cost: from 2024-10-01 to late 2026 that's about 26 contracts per underlying, ~160
  requests in all (it prints the number before starting): a few minutes, well under the
  rate limits, and about 200,000 rows per underlying.
- Resumes like the options: expired contracts already pulled (`candles_fetched_at`) are
  skipped, and a partly pulled one continues from its last stored day. The current
  contract is marked fetched only once it has expired and its last days are in.
- `futures-update` starts from each underlying's last stored futures day: 2 requests to
  list the expiries, the instrument file, and 1-2 candle requests per underlying.
  Upstox's historical API has completed sessions, so run it after the close.

### Global markets (overnight features)

```bash
python ingest/yahoo/daily.py --from 2024-01-01      # history: 11 requests, a few seconds
python ingest/yahoo/daily.py                        # each trading day ~09:05 IST: the last 10 days
```

Daily open and close of the S&P 500 (`^GSPC`), Nasdaq (`^IXIC`), Nikkei (`^N225`), Hang Seng
(`^HSI`), Shanghai (`000001.SS`), Brent (`BZ=F`), gold (`GC=F`), silver (`SI=F`), USD/INR
(`INR=X`), the US 10-year yield (`^TNX`, in %) and the dollar index (`DX-Y.NYB`) into
`global_daily`. `date` is each market's own trading day. Only raw prices are stored: day %
changes and gaps are computed on read, from the last bar that closed before 09:15 IST. Re-running
overwrites the days pulled, so a bar pulled while its session was open is fixed the next day.

## Daily move model

Predicts today's close-to-close move of NIFTY (and SENSEX, a separate model) as a z-score,
the move divided by σ (the std of daily returns over the 60 trading days before), before the
open (8:45) and again after the first 30 minutes (9:45):

| Output | Values |
|---|---|
| Predicted move | z and the equivalent %: (p_bullish - p_bearish) x predicted \|z\| |
| Direction | Bullish (z > +0.5) / Neutral / Bearish (z < -0.5) / Uncertain (top probability under the threshold) |
| Severity | \|z\| < 0.5 None, < 1 Low, < 1.5 Moderate, < 2.5 High, else Very High |
| Confidence | the calibrated probability of the direction |
| Top factors | the 5 features pushing it most toward Bullish or Bearish (SHAP) |

Every setting is in `daily_model/config.toml` (features, σ window, folds, model parameters,
Uncertain), so an experiment is a config change and a name:

```bash
.venv/bin/pip install -r requirements.txt          # once: scikit-learn, lightgbm, catboost, xgboost, shap
brew install libomp                                # once on macOS: LightGBM / XGBoost need OpenMP
python database/create_tables.py                   # once: adds daily_predictions

python daily_model/training/train.py                                   # NIFTY 8:45: 1, 2 and 3 days back, random split
python daily_model/training/train.py --lags 2                          # only 2 days back
python daily_model/training/train.py --split walk_forward              # tested as it's used live
python daily_model/training/train.py --underlying SENSEX
python daily_model/training/train.py --at 0945                         # after the open: 0945, 1000 or 1015
python daily_model/training/train.py --experiment quick --set models.iterations=1000 models.seeds=1
python daily_model/training/train.py --split walk_forward --final-test # also the last 3 months: once, at the end
```

`train.py` builds the feature table and splits the usable days: `random` (default) puts a
random 10% in the test, 10% of the rest in validation (best iteration, calibration, the
Uncertain threshold) and trains on the rest; `walk_forward` uses expanding folds, one test
month each, trained on every day before it. A random split also trains on days after its test
days, so its results are better than the model can do live; walk_forward is the live-like check.

It tries 1, 2 and 3 days back (`--lags`): 1 is every feature of the previous day; 2 and 3 add
the 10 most important features (`[lags] top_features`) of each earlier day as `<feature>_day2`
/ `_day3`, chosen by a LightGBM's SHAP on the training days only. For each it trains LightGBM,
CatBoost, XGBoost, an MLP neural network (hidden layers `[mlp] hidden_layers`; 5 seeds each,
averaged), their ensemble and the baselines (always Neutral, the S&P 500's
sign, yesterday continues, class frequencies) on the same days.

Every tree model and the MLP run `[models] iterations` (10,000) iterations, a boosting round or
an epoch each; the first seed prints the loss on the fit and validation days every `log_every`
(1,000), every seed a summary line. Losses: direction is multi-class log loss, severity the
RMSE of |z|. The fit loss keeps falling; the validation loss falls, then rises once the model
memorises the fit days, so the iteration with the lowest validation loss is the one that
predicts (`keep_best_iteration`). No feature is left out of any tree (`colsample_bytree`,
`rsm` = 1).

It picks the best days back and model (lowest log loss among those beating the S&P 500
baseline's balanced accuracy), trains it on every usable day and saves it. The reports go to
`results/daily_model/<underlying>_<at>_<experiment>/`: `comparison.csv` (every days back and
model) and per days back `<n>_days/` with `report.html` (metrics, monthly balanced accuracy,
calibration, confusion matrix; SHAP importance for the saved one), `metrics.csv`,
`monthly.csv`, `predictions.csv`, `features.csv` (the whole feature table, to check for
lookahead) and the config used. The model goes to
`results/daily_model/models/<underlying>_<at>_<experiment>_<date>/`.

The target needs σ: the first 21 trading days (`[target] sigma_min_days` = 20 returns) have
none and only warm up; from then on σ is the std of the returns so far, up to the last 60.

Features (one row per trading day D, only values known at the run time; % changes in %):

- Global, from `global_daily` (weekend rows ignored): S&P 500, Nasdaq, Brent, gold, silver,
  USD/INR, US 10-year (bps), Nikkei and Hang Seng previous-day changes: the last close before
  D against the last close before the previous Indian trading day (NaN if that market had no
  session in between). Nikkei and Hang Seng gaps: today's open against the last close.
- India, previous trading day: the index's change, close position in its range, last hour
  (14:30 -> 15:30), India VIX and its change, PCR of the nearest expiry at the close.
- Calendar: days since the last session, expiry day.
- After the open (`--at 0945`, `1000`, `1015`; `daily_model/opening.py`), from the 1-minute
  bars from 09:15 up to the run time (stored from 2022): today's gap, previous close / open
  -> now, the range so far, India VIX change and PCR now; the swings (up / down legs, ignoring
  moves back under `swing_threshold` = 0.15 σ): how many turns, the first and the current leg,
  the largest, the last leg against the one before (retracement), net move / distance
  travelled (1 = straight, ~0 = choppy); whether the gap was filled, and whether it broke the
  previous day's high or low.
- Days back (`--lags 2` / `3`): the chosen features' values 1 and 2 trading days earlier
  (`<feature>_day2`, `<feature>_day3`).

Not in v0: GIFT Nifty (not on Upstox), FII/DII flows and the event flags. With the data from
2024-01-01 there are about 5 test months before the holdout, so results are noisy; more
history (`index-daily` and `ingest/yahoo/daily.py` from an earlier `--from`) gives more folds.

Daily run, on trading days:

```bash
python daily_model/predict.py --at 0845      # ~8:45: refreshes Yahoo, PCR and expiries live from Upstox
python daily_model/predict.py --at 0945      # after 9:45: adds the opening so far (Upstox intraday); also 1000, 1015
python daily_model/predict.py --score        # after the evening backfill: fills in the actual moves
python daily_model/predict.py --at 0845 --date 2026-11-20    # a past day, from stored data only
```

The 8:45 run needs the previous day in the database (after each close: `backfill.py index`
and `backfill.py index-daily` with a recent `--from`). Retrain weekly with `train.py`;
`predict.py` uses the newest saved model and warns if it didn't beat the S&P 500 baseline.

## Tables

| Table | One row per | Contents |
|---|---|---|
| `instruments` | index / VIX / future / option contract | type, expiry, strike (options only), lot size, Upstox key |
| `candles_1m` | instrument x minute | OHLC, volume, OI |
| `option_metrics_1m` | option x minute | spot, forward, IV, delta, gamma, theta, vega, rho, prob ITM |
| `chain_metrics_1m` | expiry x minute | ATM strike/IV, straddle, expected move, PCR, max pain, OI walls, 25-delta skew, GEX |
| `daily_metrics` | underlying x day | close, HV 10/20, India VIX, ATM IV, IV rank/percentile, VRP |
| `global_daily` | global symbol x day | open, close (Yahoo Finance) |
| `daily_predictions` | day x underlying x run (0845 / 0945 / 1000 / 1015) | the daily model's prediction, top factors, then the actual move |

Other intervals are built from 1-minute data on read:

```sql
select * from candles_agg(1, '5 minutes', '2025-01-01', '2025-02-01');  -- instrument 1 = Nifty 50
select * from candles_agg(1, '1 day',     '2025-01-01', '2026-01-01');
```

`option_chain_1m` joins options, candles and metrics:

```sql
select strike, option_type, close, oi, iv, delta
  from option_chain_1m
 where underlying = 'NIFTY' and expiry = '2025-01-02' and ts = '2025-01-01 09:20+05:30'
 order by strike, option_type;
```

## How metrics are computed

- **Forward**: per minute from put-call parity on the 3 strikes nearest spot, `F = K + e^(rT)(C - P)`.
- **IV / Greeks**: Black-76 on that forward, time to expiry to 15:30 IST on expiry day
  (calendar time), rate from `RISK_FREE_RATE`. Theta per day; vega and rho per 1%.
- **Chain metrics**: OI carried forward between minutes, PCR volume on cumulative day volume,
  ATM = strike nearest the forward, GEX = sum(gamma x OI x spot^2 x 1%), calls +, puts -.
- **Daily metrics**: close = last 1-minute bar; ATM IV = nearest non-expiring expiry at 15:25;
  IV rank/percentile over the trailing 252 days (needs 20+ days).

## Simulator

A simple, visual simulator: run a strategy over past data minute by minute, see every buy /
sell on a chart and the capital grow or shrink. The code is in `simulator/` (short modules, each
with a docstring), the strategies in `strategies/` (one readable file each), the command is
`python simulator/simulate.py`.

```bash
.venv/bin/pip install -r requirements.txt          # once: adds plotly

python simulator/simulate.py --list
python simulator/simulate.py orb --underlying NIFTY --from 2025-01-01 --to 2025-12-31 --capital 100000
python simulator/simulate.py orb --underlying NIFTY --day 2025-03-05     # one day, opens its chart
python simulator/simulate.py orb --from 2025-01-01 --to 2025-03-31 --set range_minutes=30 stop_pct=0.4
python simulator/simulate.py orb --from 2025-01-01 --to 2025-03-31 --sizing fixed --lots 2
python simulator/simulate.py orb --from 2025-01-01 --to 2025-03-31 --sizing capital
python simulator/simulate.py orb --from 2025-01-01 --to 2025-03-31 --slippage 2x      # costs.toml's slippage doubled
python simulator/simulate.py orb --from 2025-01-01 --to 2025-03-31 --slippage 1       # 1 point per fill
python simulator/simulate.py orb --from 2025-01-01 --to 2025-03-31 --slippage 0.5%    # 0.5% of the price per fill
```

`--slippage` sets the adverse slippage of every fill: points (`1`), a percentage of the
price (`0.5%`) or a multiple of the `costs.toml` setting (`2x`); without it `costs.toml`
applies (NIFTY max(0.10 points, 0.4%), SENSEX max(0.20 points, 0.5%)). Stop fills keep
their extra stop slippage (0.4% / 0.5% of the price), scaled the same way with `2x`.
The setting used is shown in the header of the summary and the report.

Each run prints a summary (start -> end capital, net P&L, return, trades, win rate, average
win / loss, profit factor, max drawdown in Rs and %, costs paid, slippage paid, trades closed
for a partial fill, skipped orders), the tables by month and by week (start capital, P&L,
end capital, trades) and the cost breakdown, overall and per month (by the month each trade
closed): brokerage, STT, exchange charges, SEBI, stamp duty, GST, slippage in Rs, and
slippage + costs as a % of the gross P&L (the P&L at the traded prices before slippage and
costs; "-" when that isn't positive). It writes
`results/simulator/<strategy>_<underlying>_<from>_<to>/` (with `_slippage-<setting>` added when
`--slippage` is given, so runs don't overwrite each other):

- `report.html`, opened in the browser (one file, works offline):
  - **overview**: the capital curve with a marker per trade (click one to open its day),
    the drawdown, P&L bars by month and by week, the month / week tables, the cost
    breakdown and the trade list (each row links to its day chart);
  - **day charts** for every day with a trade (pick one, or step with previous / next): spot
    candles (1- or 5-minute) with the levels the strategy uses, the opening range band and
    any support / resistance it marked, the futures VWAP (moved onto the spot) and its bands
    when the strategy's `CHART_LEVELS` names `"vwap"` / `"vwap_bands"`; BUY (green, up) and
    SELL (red, down) markers at each fill, hover showing the option (e.g. NIFTY 24000 CE),
    price, qty, reason and P&L; under the candles the near-month futures volume per bar
    (titled with the day's futures coverage); then the traded options' premium with the same
    markers and each leg's stop and target; and the capital through the day.
- CSVs: `trades` (with each trade's slippage in Rs), `orders` (every order: filled,
  cancelled or skipped, with its costs split into brokerage, STT, exchange, SEBI, stamp duty,
  GST, and its slippage in Rs), `skipped`, `months`, `weeks`, `costs` (the breakdown),
  `capital` (per minute) and `summary`.

### How a strategy file works

A strategy is a module in `strategies/` with a plain-English docstring (the idea, the exact
entry and exit rules, the levels / indicators used), `PARAMS` at the top (changed with
`--set key=value`), optional `CHART_LEVELS` (level names to draw on its day charts, plus
`"vwap"` / `"vwap_bands"` / `"vwap_bands:1.5"` for the futures VWAP and its bands) and
`on_minute(ctx)`, called after every minute's close from 09:15 to 15:29. `strategies/orb.py`:

```python
PARAMS = {
    "range_minutes": 15,    # opening range: the first 15 minutes, 09:15-09:29
    "stop_pct": 0.30,       # option stop: 30% below the entry price
    "target_r": 2.0,        # target: 2 x the risk, i.e. +60% on the option
    "exit": "15:15",        # time exit
    "lots": 1,              # lots per trade with --sizing fixed
}
CHART_LEVELS = []           # the opening range is drawn as a band (ctx.mark_box)


def on_minute(ctx):
    p, today = ctx.params, ctx.today
    rng = ctx.opening_range(p["range_minutes"])
    if rng is None:
        return                                  # the range isn't complete yet
    high, low = rng
    ctx.mark_box("Opening range", low, high)

    if ctx.next_minute >= p["exit"]:
        ctx.exit_all(f"{p['exit']} exit")
        return

    # Spot stop: back inside the range
    for leg in ctx.positions:
        if leg.type == "CE" and ctx.spot < high:
            ctx.exit(leg, f"spot {ctx.spot:,.0f} back below the range high {high:,.0f}")
        elif leg.type == "PE" and ctx.spot > low:
            ctx.exit(leg, f"spot {ctx.spot:,.0f} back above the range low {low:,.0f}")

    if today.get("traded"):
        return
    stop, target = p["stop_pct"], p["stop_pct"] * p["target_r"]
    if ctx.spot > high:
        ctx.buy("CE", "ATM", reason=f"close {ctx.spot:,.0f} above the range high {high:,.0f}",
                stop_pct=stop, target_pct=target)
        today["traded"] = True
    elif ctx.spot < low:
        ...                                     # the mirror: buy the ATM PE
```

What `ctx` offers (full list in `simulator/context.py`):

| | |
|---|---|
| Time | `ctx.time`, `ctx.day`, `ctx.minute` ("HH:MM" just closed), `ctx.next_minute` (when an order placed now fills) |
| Market | `ctx.spot`, `ctx.vix`, `ctx.bars1` (today's 1-minute bars so far), `ctx.bars(5)` / `ctx.bars(15)` (completed bars), `ctx.bar_closed(5)`, `ctx.history(5)` (previous 5 days + today) |
| Futures | `ctx.fut` (last near-month futures close), `ctx.fut_bars(5)` (today's completed futures bars with volume and OI), `ctx.basis` (futures - spot), `ctx.vwap` and `ctx.vwap_bands(2)` -> (upper, lower) (session VWAP from 09:15 +/- 2 volume-weighted standard deviations, futures price), `ctx.vwap_spot` (the VWAP minus the current basis, to compare with the spot), `ctx.volume_spike(20, 2, 5)` (the last 5-minute bar's volume >= 2 x the average of the 20 before it), `ctx.futures_ok` |
| Levels | `ctx.levels["pdh"]` (pdh pdl pdc, h2 l2 h3 l3, pwh pwl pwc, pmh pml pmc, pivot bc tc cpr_width cpr_width_pct, r1-r3 s1-s3), `ctx.opening_range(15)`, `ctx.first_candle(5)`, `ctx.swings(5, k=2)`, `ctx.round_numbers()` |
| Indicators | `ctx.ema(20, 5)`, `ctx.atr(14, 5)`, `ctx.rsi(14, 5)`, `ctx.supertrend(10, 3, 5)` on `history(5)`; patterns in `simulator/candles.py` (hammer, shooting star, engulfing, inside bar, doji, NR7) |
| Options | `ctx.expiry`, `ctx.days_to_expiry`, `ctx.is_expiry_day`, `ctx.forward` (the expiry's forward now) and `ctx.forward_source` ("forward" / "spot"), `ctx.atm` (the strike nearest the forward), `ctx.spot_atm` (spot rounded), `ctx.strike("CE", "ATM+2")` (ATM+n = n strikes out of the money, ATM-n in the money, from `ctx.atm`), `ctx.strike_by_delta("PE", 0.20)`, `ctx.option("CE", "ATM")` (last trade: price, IV, delta, OI) |
| Positions | `ctx.positions`, `ctx.pending`, `ctx.flat`, `ctx.open_pnl`, `ctx.capital`, `ctx.trades_today`, `ctx.today` / `ctx.state` (the strategy's own notes: reset daily / kept) |
| Actions | `ctx.buy(type, strike="ATM", reason=, stop_pct=, target_pct=)` or `delta=0.2`, `ctx.sell(...)`, `ctx.set_stop(leg, price)`, `ctx.set_target(leg, price)`, `ctx.exit(leg, reason)`, `ctx.exit_all(reason)`, `ctx.mark(label, price)`, `ctx.mark_box(label, low, high)` |

Futures need `python ingest/upstox/backfill.py futures`. Without them (or before the first
futures trade of the day) `ctx.fut`, `ctx.basis`, `ctx.vwap`, `ctx.vwap_bands()` and `ctx.vwap_spot` are None.
`ctx.futures_ok` says whether there is enough futures data so far today to trust them: a
trade in at least 80% of the minutes and on average at least 1 lot a minute. SENSEX futures
are thin, so check it before using volume or VWAP. An example, "buy the CE when the price
pulls back to VWAP in an uptrend":

```python
PARAMS = {"bar_minutes": 5, "ema": 20, "touch_points": 5, "stop_pct": 0.3, "exit": "15:15", "lots": 1}
CHART_LEVELS = ["vwap_bands"]                   # the VWAP line and its 1 / 2 sd bands on the chart


def on_minute(ctx):
    p = ctx.params
    if ctx.next_minute >= p["exit"]:
        ctx.exit_all(f"{p['exit']} exit")
        return
    if not ctx.futures_ok or ctx.vwap is None or not ctx.bar_closed(p["bar_minutes"]) or not ctx.flat:
        return
    bar = ctx.bars(p["bar_minutes"]).iloc[-1]
    vwap = ctx.vwap_spot                        # VWAP on the spot's scale
    ema = ctx.ema(p["ema"], p["bar_minutes"]).iloc[-1]
    uptrend = ctx.spot > vwap and ema > vwap
    pulled_back = bar["low"] <= vwap + p["touch_points"] and bar["close"] > vwap
    if uptrend and pulled_back and ctx.volume_spike(20, 1.5, p["bar_minutes"]):
        ctx.buy("CE", "ATM", reason=f"pullback to VWAP {vwap:,.0f} in an uptrend, close {bar['close']:,.0f}",
                stop_pct=p["stop_pct"])
```

**No look-ahead**: everything `ctx` shows ends at the current minute: 5 / 15-minute bars
appear once their last minute has closed, indicators are computed on the bars up to now,
levels come from completed days / weeks / months only, option quotes are each
contract's last trade at or before now, the forward is the latest at or before now, and the
futures, VWAP (cumulative from 09:15), volume and `ctx.futures_ok` use the futures minutes
up to now.

The strategies (`python simulator/simulate.py --list`): `straddle_920`, `expiry_straddle`,
`weekly_iron_condor`, `orb`, `level_breakout_retest`, `sr_bounce`, `cpr_trend`,
`supertrend_ema`. To write a new one, copy `orb.py` and change the docstring, `PARAMS` and
`on_minute`.

### Rules the simulator applies

- **Data**: 1-minute spot and India VIX, official closes from `index_daily`, the nearest
  expiry's option chain (OHLC and OI from `candles_1m`, IV and delta from
  `option_metrics_1m`), its forward (`chain_metrics_1m`) and the near-month futures: the
  contract with the nearest expiry on or after the day, so the expiring contract is still
  used on its expiry day and the next month's takes over the day after (1-minute OHLC,
  volume and OI; zero-volume minutes dropped). Zero-volume option candles are filler rows and are ignored.
  Special sessions (under 120 regular minutes, e.g. muhurat) are not trading days. Lot
  sizes are fixed: NIFTY 65, SENSEX 20.
- **Fills**: an order placed at minute t fills at the option's next real trade's open (t+1
  or later) plus slippage against us; an entry with no trade within 5 minutes is cancelled.
  Stops and targets fill at the trigger price if a minute trades through it, at the open
  if it gaps past it; a minute reaching both counts as the stop; stop fills pay extra
  slippage.
- **All-or-none trades**: the legs opened in one minute are one trade (an iron condor is
  four legs). If one entry leg is cancelled because it didn't fill (no trade within 5
  minutes, or before the close), the trade's other pending legs are cancelled and the legs
  that already filled are closed at their next trade (normal fill rules, slippage and
  costs), exit reason "partial fill: NIFTY 24500 CE did not fill, trade closed". The
  trade's notes say so, the summary counts these trades ("trades closed for a partial
  fill"), and from that minute the strategy no longer sees the legs (`ctx.positions`,
  `ctx.flat`). Earlier, the trade carried on with the legs that filled, which could leave
  an unintended naked short. A pending leg the strategy cancels itself (`ctx.exit`) is
  its own choice and doesn't close the rest.
- **ATM**: index options are priced off the forward (spot + carry), so `ctx.atm` is the
  strike nearest the selected expiry's forward (`chain_metrics_1m.forward`, put-call
  parity; the latest value at or before now, at most 5 minutes old), among that expiry's
  strikes traded today up to now. Without a forward it falls back to the spot
  (`ctx.forward_source == "spot"`). Earlier, `ctx.atm` was the spot rounded, which near
  expiry could be one strike off the market's ATM; that value is still `ctx.spot_atm`.
  Every entry's reason (and its hover text) ends with the ATM and its source, e.g.
  `[ATM 24050 from forward 24,031.40]`. Run `python metrics/compute.py` for the forwards.
- **Costs**: brokerage, STT (0.10% -> 0.15% of premium on sells from 2026-04-01), exchange
  charges (NSE / BSE), SEBI fee, stamp duty and GST on every order, from the dated rates in
  `simulator/costs.toml`, with the slippage settings (or `--slippage`). Verify them against the current broker rate
  card before trusting results.
- **Expiry**: legs still open after the close on their expiry day settle at intrinsic value
  against the official close in `index_daily` (no exit costs; long in-the-money legs pay
  STT on the intrinsic value). Fill that table with `python ingest/upstox/backfill.py index-daily --from
  2024-10-01`; without an official close the mean of the last 30 one-minute closes is used
  and the exit reason says "proxy".
- **Capital**: starts at `--capital` and changes by each trade's net P&L when it closes (a
  trade is the legs opened in the same minute). `--sizing fixed` trades the strategy's
  `lots` (or `--lots`); `--sizing capital` sizes lots = (capital x 80% - margin in use) /
  margin per lot, at most 50. Margin: ~12% of spot x qty for naked short options (+2% on
  their expiry day), the maximum loss for defined-risk trades, the premium for plain buys.
  A trade the capital can't afford is skipped and listed.

### Event calendar

`ingest/events.csv` (date, kind, description) is the source of truth for the `events` table; fill
it from official sources, then load it (replaces the table's rows in one transaction; quote a
description with a comma):

```bash
python ingest/events.py
```

## Live data (Kotak Neo)

`ingest/kotak/` has the Kotak Neo scripts (CSV output); the live collector into Postgres
comes next.

`backfill.py` fills the 1-minute candles of Nifty 50, Sensex and India VIX that aren't stored
yet (Upstox's 1-minute history starts in January 2022) into `candles_1m`, on the same
instruments as Upstox's. Only trading days (from `index_daily`) without candles are fetched; a
stored day is never touched. Before writing it compares Kotak with the last stored day, lines
the timestamps up and stops if the closes don't match.

```bash
python ingest/upstox/backfill.py index-daily --from 2019-01-01     # first: the trading days
python ingest/kotak/backfill.py --from 2019-01-01                   # all three
python ingest/kotak/backfill.py --from 2019-01-01 --only "India VIX"
```

```bash
python ingest/kotak/historical.py RELIANCE --interval 5min --from 2026-10-01
python ingest/kotak/live.py RELIANCE TCS --index "Nifty 50" --out data/ticks.csv
```
