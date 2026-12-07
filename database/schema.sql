-- Trading database (Postgres). Applied by `python database/create_tables.py`; safe to re-run.
--
-- Everything is stored at 1-minute resolution. 3/5/15-minute and daily candles
-- are aggregated on read with candles_agg(), never stored.


-- ---------------------------------------------------------------------------
-- instruments: every tradable thing -- index, VIX, future, option
-- ---------------------------------------------------------------------------
create table if not exists instruments (
    id                  serial primary key,
    underlying          text not null check (underlying in ('NIFTY', 'SENSEX')),
    type                text not null check (type in ('INDEX', 'VIX', 'FUT', 'CE', 'PE')),
    expiry              date,                -- null for INDEX / VIX
    strike              int,                 -- null unless CE / PE
    lot_size            int,
    trading_symbol      text not null,
    upstox_key          text not null unique,
    candles_fetched_at  timestamptz,         -- set once the backfill has pulled this contract

    unique nulls not distinct (underlying, type, expiry, strike)
);

create index if not exists ix_instruments_chain on instruments (underlying, expiry, type, strike);


-- ---------------------------------------------------------------------------
-- candles_1m: 1-minute OHLCV + OI for every instrument. ts is the bar open (IST).
-- ---------------------------------------------------------------------------
create table if not exists candles_1m (
    instrument_id  int           not null references instruments (id),
    ts             timestamptz   not null,
    open           numeric(10,2) not null,
    high           numeric(10,2) not null,
    low            numeric(10,2) not null,
    close          numeric(10,2) not null,
    volume         bigint        not null default 0,
    oi             bigint        not null default 0,

    primary key (instrument_id, ts)
);


-- ---------------------------------------------------------------------------
-- option_metrics_1m: per option per minute, computed from candles_1m
-- Black-76 on the put-call-parity forward; theta per calendar day, vega/rho per 1 point (1%).
-- ---------------------------------------------------------------------------
create table if not exists option_metrics_1m (
    instrument_id   int           not null references instruments (id),
    ts              timestamptz   not null,
    spot            numeric(10,2) not null,
    forward         numeric(10,2) not null,  -- implied from put-call parity near ATM
    time_to_expiry  real          not null,  -- years
    iv              real,                    -- null when the price has no time value to solve
    delta           real,
    gamma           real,
    theta           real,
    vega            real,
    rho             real,
    prob_itm        real,

    primary key (instrument_id, ts)
);


-- ---------------------------------------------------------------------------
-- chain_metrics_1m: per (underlying, expiry) per minute
-- ---------------------------------------------------------------------------
create table if not exists chain_metrics_1m (
    underlying     text          not null,
    expiry         date          not null,
    ts             timestamptz   not null,
    spot           numeric(10,2) not null,
    forward        numeric(10,2),
    atm_strike     int,                      -- strike nearest the forward
    atm_iv         real,
    straddle       numeric(10,2),            -- ATM CE + ATM PE
    expected_move  numeric(10,2),            -- spot * atm_iv * sqrt(T), 1 standard deviation to expiry
    pcr_oi         real,
    pcr_volume     real,                     -- on cumulative day volume
    max_pain       int,
    call_wall      int,                      -- CE strike with the highest OI
    put_wall       int,                      -- PE strike with the highest OI
    skew_25d       real,                     -- IV(25-delta put) - IV(25-delta call)
    net_gex        double precision,         -- sum(gamma * OI * spot^2 * 1%), calls +, puts -

    primary key (underlying, expiry, ts)
);


-- ---------------------------------------------------------------------------
-- daily_metrics: per underlying per trading day
-- ---------------------------------------------------------------------------
create table if not exists daily_metrics (
    underlying     text          not null,
    date           date          not null,
    close          numeric(10,2) not null,
    hv_10          real,
    hv_20          real,
    vix_close      numeric(10,2),            -- India VIX, used for both underlyings
    atm_iv         real,                     -- nearest expiry's ATM IV at 15:25
    iv_rank        real,                     -- 0..1 over the trailing 252 days
    iv_percentile  real,                     -- share of trailing 252 days with a lower ATM IV
    vrp            real,                     -- atm_iv - hv_20

    primary key (underlying, date)
);


-- ---------------------------------------------------------------------------
-- candles_agg: N-minute or daily candles built from candles_1m on read
--   select * from candles_agg(5, '5 minutes', '2025-01-01', '2025-02-01');
--   select * from candles_agg(1, '1 day',     '2025-01-01', '2026-01-01');
-- Buckets are aligned to the 09:15 IST session open.
-- ---------------------------------------------------------------------------
create or replace function candles_agg(
    p_instrument_id int, p_bucket interval, p_from timestamptz, p_to timestamptz
)
returns table (ts timestamptz, open numeric, high numeric, low numeric, close numeric, volume bigint, oi bigint)
language sql stable as $$
    select date_bin(p_bucket, c.ts, timestamptz '2000-01-03 09:15+05:30'),
        (array_agg(c.open  order by c.ts))[1],
        max(c.high),
        min(c.low),
        (array_agg(c.close order by c.ts desc))[1],
        sum(c.volume)::bigint,
        (array_agg(c.oi    order by c.ts desc))[1]
    from candles_1m c
    where c.instrument_id = p_instrument_id
        and c.ts >= p_from
        and c.ts <  p_to
    group by 1
    order by 1
$$;


-- ---------------------------------------------------------------------------
-- option_chain_1m: options with their candles and metrics side by side
-- ---------------------------------------------------------------------------
create or replace view option_chain_1m as
select i.underlying, i.expiry, i.strike, i.type as option_type, i.lot_size, i.trading_symbol,
    c.instrument_id, c.ts, c.open, c.high, c.low, c.close, c.volume, c.oi,
    m.spot, m.forward, m.time_to_expiry, m.iv, m.delta, m.gamma, m.theta, m.vega, m.rho, m.prob_itm
from instruments i
join candles_1m c on c.instrument_id = i.id
left join option_metrics_1m m on m.instrument_id = c.instrument_id and m.ts = c.ts
where i.type in ('CE', 'PE');


-- ---------------------------------------------------------------------------
-- index_daily: official daily OHLC of the indices (Upstox daily candles), used for
-- expiry settlement. Filled by `python ingest/upstox/backfill.py index-daily`.
-- ---------------------------------------------------------------------------
create table if not exists index_daily (
    underlying  text          not null,
    date        date          not null,
    open        numeric(10,2) not null,
    high        numeric(10,2) not null,
    low         numeric(10,2) not null,
    close       numeric(10,2) not null,    -- official close: the expiry settlement price

    primary key (underlying, date)
);


-- ---------------------------------------------------------------------------
-- events: scheduled market events (budget, RBI policy, results ...). Source of truth is
-- ingest/events.csv; load with `python ingest/events.py` (replaces the table's rows).
-- ---------------------------------------------------------------------------
create table if not exists events (
    date         date not null,
    kind         text not null,              -- e.g. budget, rbi_policy, election_result, fomc
    description  text,

    primary key (date, kind)
);


-- ---------------------------------------------------------------------------
-- global_daily: daily open / close of global markets from Yahoo Finance, for the overnight
-- features (day % changes and gaps are computed on read). Filled by
-- `python ingest/yahoo/daily.py`. date is the market's own trading day; a session still in
-- progress has its latest price as close until a later run overwrites it.
-- ---------------------------------------------------------------------------
create table if not exists global_daily (
    symbol  text          not null,      -- Yahoo symbol: ^GSPC, ^N225, BZ=F, INR=X ...
    date    date          not null,
    open    numeric(12,4),               -- null when Yahoo has no open
    close   numeric(12,4) not null,

    primary key (symbol, date)
);


-- ---------------------------------------------------------------------------
-- daily_predictions: the daily model's prediction per day x underlying x run (08:45 / 09:45),
-- written by `python daily_model/predict.py`; the actual_* columns are filled by `--score`.
-- ---------------------------------------------------------------------------
create table if not exists daily_predictions (
    date              date          not null,
    underlying        text          not null,
    run_at            text          not null,    -- '0845', '0945', '1000' or '1015'
    model_version     text          not null,    -- the saved model's folder name
    created_at        timestamptz   not null,
    predicted_z       real,                      -- (p_bullish - p_bearish) x predicted |z|
    predicted_pct     real,                      -- predicted_z x σ, in %
    p_bearish         real,
    p_neutral         real,
    p_bullish         real,
    direction         text,                      -- Bullish / Neutral / Bearish / Uncertain
    severity          text,                      -- None / Low / Moderate / High / Very High
    severity_z        real,                      -- predicted |z|
    confidence        real,                      -- the top calibrated probability
    top_factors       jsonb,                     -- [{feature, value, push, effect}], largest push first
    actual_z          real,
    actual_direction  text,
    actual_severity   text,

    primary key (date, underlying, run_at)
);


-- ---------------------------------------------------------------------------
-- Tables of the removed v1 backtester. Nothing reads or writes them any more; they are
-- kept so existing data isn't lost.
-- ---------------------------------------------------------------------------

-- backtest_runs: one row per backtest run
create table if not exists backtest_runs (
    id            serial primary key,
    strategy_id   text        not null,
    params        jsonb       not null,      -- the strategy config: entry, expiry, structure, strikes, exits, filters, lots
    underlying    text        not null,
    date_from     date        not null,
    date_to       date        not null,
    costs         jsonb       not null,      -- cost, slippage and margin settings used
    code_version  text        not null,      -- hash of the backtest sources
    n_trades      int,
    skipped       jsonb,                     -- [{date, signal_ts, reason}] trades skipped (missing / stale data, capital)
    created_at    timestamptz not null default now()
);

-- backtest_trades: one row per trade of a run
create table if not exists backtest_trades (
    run_id       int           not null references backtest_runs (id) on delete cascade,
    trade_no     int           not null,
    expiry       date          not null,
    entry_ts     timestamptz   not null,     -- entry fill minute
    exit_ts      timestamptz   not null,     -- last leg's exit (15:29 bar for expiry settlement)
    dte          int,                        -- trading days to expiry at entry
    direction    text,                       -- entry signal direction: 'long' / 'short' / null
    entry_spot   numeric(10,2),
    exit_spot    numeric(10,2),
    entry_vix    numeric(6,2),
    legs         jsonb         not null,     -- per leg: type, side, strike, qty, lot size, fills, exit reason, P&L, costs
    gross_pnl    numeric(12,2) not null,     -- Rs at fill prices (slippage included)
    slippage     numeric(12,2) not null,     -- Rs of slippage inside gross_pnl
    costs        numeric(12,2) not null,     -- brokerage, STT, exchange, SEBI, stamp duty, GST
    net_pnl      numeric(12,2) not null,
    margin       numeric(12,2),              -- approximate
    mae          numeric(12,2),              -- worst gross P&L on minute closes (Rs, <= 0)
    mfe          numeric(12,2),              -- best gross P&L on minute closes (Rs, >= 0)
    exit_reason  text          not null,     -- leg exit reasons joined by '+', e.g. 'sl+time'
    daily_pnl    jsonb,                      -- {date: net Rs} marked to each day's close
    signal       jsonb,                      -- signal bar ts and what it was based on (e.g. the level)
    notes        jsonb,                      -- re-entries / rolls that couldn't fill
    lots         int,                        -- lots traded
    capital_before numeric(14,2),            -- the run's realised capital when the trade was entered

    primary key (run_id, trade_no)
);

-- Columns added after the first runs, for databases created before them
alter table backtest_trades add column if not exists mae numeric(12,2);
alter table backtest_trades add column if not exists mfe numeric(12,2);
alter table backtest_trades add column if not exists direction text;
alter table backtest_trades add column if not exists signal jsonb;
alter table backtest_trades add column if not exists notes jsonb;
alter table backtest_trades add column if not exists lots int;
alter table backtest_trades add column if not exists capital_before numeric(14,2);

-- protocol_state: one row per strategy, the v1 testing protocol's state
create table if not exists protocol_state (
    strategy_id     text        primary key,
    kind            text        not null,          -- time / structure / signal / combination
    step            text        not null,          -- declared / stage0 / insample / robust / frozen / oos / recorded / stopped
    stage0          jsonb,                         -- {passed, cell, overrides, numbers} (signals)
    insample        jsonb,                         -- {grid, run_ids, screen cells}
    robust          jsonb,                         -- {params, variants, slippage_x2_positive}
    frozen_params   jsonb,                         -- the --set overrides frozen before the out-of-sample run
    frozen_reason   text,
    frozen_at       timestamptz,
    oos_runs        int         not null default 0, -- out-of-sample runs made (the lock: at most 1)
    oos_run_ids     jsonb,                         -- [{label: 10L / 1L / 10L slip x2, underlying, run}]
    second_look     boolean     not null default false,
    oos_summary     jsonb,                         -- per underlying: the criteria inputs and values
    verdict         text,                          -- pass / pass (provisional) / maybe (...) / fail / fail (stage 0) ...
    verdict_reasons jsonb,                         -- [text]: every criterion, PASS / FAIL with value and threshold
    source          text        not null default 'protocol',   -- 'protocol' or 'RESULTS.md (prefill)'
    updated_at      timestamptz not null default now()
);
